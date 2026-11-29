"""
Check independent-drop intervals and measurement-rounding propagation against analytical and perturbed counterexamples.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from attrs import evolve
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.network import NetworkSpec, PathClassifier
from bouncemarket.learning.uncertainty import rounding_probability_bounds
from bouncemarket.studies.brier.alignment import time_decomposition
from bouncemarket.studies.brier.decomposition import decompose_brier
from bouncemarket.studies.brier.records import ForecastSeries, ScoredForecast
from bouncemarket.studies.brier.uncertainty import component_intervals
from bouncemarket.studies.distributions.metrics import RoundSummary
from bouncemarket.studies.distributions.rendering import render_distribution_metrics
from bouncemarket.studies.models.records import ProbabilityPoint
from bouncemarket.studies.uncertainty import (
    CalibrationObservation,
    SamplingInterval,
    binomial_interval,
    bounded_score_interval,
    calibration_band,
    mean_interval,
)
from bouncemarket.trajectories.kinematics import ephemerides
from bouncemarket.trajectories.uncertainty import motion_rounding_radius
from bouncemarket.visualization.mesh_dashboard import motion_frames
from bouncemarket.visualization.organization import refresh_study_indexes
from bouncemarket.visualization.uncertainty_replay import hydrate_brier_study
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.support import analytic_round


def test_sampling_intervals_keep_empty_and_boundary_evidence_explicit() -> None:
    """
    Preserve uncertainty for all-success samples and refuse to invent a bootstrap interval from one drop.

    Returns:
        None: Exact binomial boundary cases and deterministic mean resampling are checked.
    """
    assert binomial_interval(0, 0).lower is None
    all_right = binomial_interval(5, 5)
    assert all_right.lower is not None and 0 < all_right.lower < 1 and all_right.upper == 1
    all_left = binomial_interval(0, 5)
    assert all_left.lower == 0 and all_left.upper is not None and 0 < all_left.upper < 1
    assert mean_interval(()).lower is None and mean_interval((1.0,)).upper is None
    assert mean_interval((1.0, 2.0, 4.0)) == mean_interval((1.0, 2.0, 4.0))
    assert mean_interval((2.0, 2.0)).lower == mean_interval((2.0, 2.0)).upper == 2
    for successes, count in ((-1, 2), (3, 2)):
        with pytest.raises(ValueError):
            binomial_interval(successes, count)
    for values in ((float("nan"),), tuple(float(index) for index in range(10001))):
        with pytest.raises(ValueError):
            mean_interval(values)
    with pytest.raises(ValueError):
        mean_interval((1.0, 2.0), samples=99)
    with pytest.raises(ValueError):
        mean_interval((1.0, 2.0), seed=-1)
    with pytest.raises(ValueError):
        SamplingInterval(1.0, 0.0, 2, "invalid")
    with pytest.raises(ValueError):
        SamplingInterval(None, 1.0, 2, "invalid")


def test_calibration_counts_each_drop_once_and_excludes_the_plotted_outcome() -> None:
    """
    Keep repeated prefixes and the plotted result from inflating retrospective calibration evidence.

    Returns:
        None: First depth-band visits, missing strata and inconsistent labels remain explicit.
    """
    reference = (
        CalibrationObservation("target", 3, 0.22, 0.65, True),
        CalibrationObservation("first", 3, 0.22, 0.65, True),
        CalibrationObservation("first", 8, 0.24, 0.66, True),
        CalibrationObservation("first", 12, 0.23, 0.95, True),
        CalibrationObservation("second", 3, 0.22, 0.65, False),
    )
    points = (ProbabilityPoint(5, 5 / 60, 0.24, 0.66), ProbabilityPoint(10, 10 / 60, 0.91, 0.95))
    band = calibration_band(reference, points, exclude_round="target")
    assert band[0].interval.samples == 2 and band[0].fraction_right == 0.5
    assert band[1].interval.samples == 0 and band[1].interval.lower is None
    assert calibration_band(tuple(reversed(reference)), points, exclude_round="target") == band
    conflicting = (*reference, CalibrationObservation("first", 15, 0.4, 0.5, False))
    with pytest.raises(ValueError, match="conflicting"):
        calibration_band(conflicting, points, exclude_round="target")
    with pytest.raises(ValueError):
        CalibrationObservation("", 3, 0.5, 0.5, True)
    with pytest.raises(ValueError):
        calibration_band(reference, (ProbabilityPoint(3, 0.05, float("nan"), 0.5),), exclude_round="target")
    with pytest.raises(ValueError):
        calibration_band(reference, (ProbabilityPoint(3, 0.05, 0.5, 1.1),), exclude_round="target")


@pytest.mark.parametrize("kind", ("position", "velocity", "acceleration"))
@pytest.mark.parametrize("activation", ("tanh", "relu", "gelu"))
def test_frozen_network_bounds_contain_rounded_prefix_perturbations(
    kind: Literal["position", "velocity", "acceleration"], activation: Literal["tanh", "relu", "gelu"]
) -> None:
    """
    Check all supported feature and nonlinear contracts without borrowing future positions or changing weights.

    Args:
        kind (Literal["position", "velocity", "acceleration"]): Tested causal feature order.
        activation (Literal["tanh", "relu", "gelu"]): Tested hidden-layer nonlinearity.

    Returns:
        None: Sampled perturbations fit the conditional box and causal invariance is preserved.
    """
    trajectory = analytic_round()
    frame = 12
    model = PathClassifier(19, FeatureSpec(kind, 9), NetworkSpec((3, 2), activation, "adam", 0.01))
    original = {name: value.detach().clone() for name, value in model.state_dict().items()}
    bound = rounding_probability_bounds(model, trajectory, frame)
    assert bound.lower <= bound.probability_right <= bound.upper
    random = np.random.default_rng(7)
    for _ in range(12):
        offsets = random.uniform(-0.05, 0.05, size=(len(trajectory.samples), 2))
        changed = evolve(
            trajectory,
            samples=tuple(
                evolve(sample, x=sample.x + float(dx), y=sample.y + float(dy))
                for sample, (dx, dy) in zip(trajectory.samples, offsets, strict=True)
            ),
        )
        assert bound.lower <= predict_probability(model, changed, frame) <= bound.upper
    future = evolve(
        trajectory, samples=tuple(sample if sample.frame <= frame else evolve(sample, x=100.0) for sample in trajectory.samples)
    )
    assert rounding_probability_bounds(model, future, frame) == bound
    assert all(bool((value == model.state_dict()[name]).all()) for name, value in original.items())
    with pytest.raises(ValueError):
        rounding_probability_bounds(model, trajectory, frame, quantization=0)
    with pytest.raises(ValueError):
        rounding_probability_bounds(model, trajectory, -1)


@settings(max_examples=15, deadline=None)
@given(st.floats(min_value=0.001, max_value=1, allow_nan=False, allow_infinity=False))
def test_sparse_motion_bounds_enclose_perturbed_finite_differences(quantization: float) -> None:
    """
    Compare sparse-stencil bounds with actual first and second derivatives under bounded coordinate errors.

    Args:
        quantization (float): Tested full measurement-rounding step.

    Returns:
        None: Every finite-difference component stays inside its analytical measurement-error interval.
    """
    trajectory = analytic_round()
    radius = motion_rounding_radius(trajectory, quantization=quantization)
    original = ephemerides(trajectory)
    offsets = np.random.default_rng(11).uniform(-quantization / 2, quantization / 2, size=(len(trajectory.samples), 2))
    changed = evolve(
        trajectory,
        samples=tuple(
            evolve(sample, x=sample.x + float(dx), y=sample.y + float(dy))
            for sample, (dx, dy) in zip(trajectory.samples, offsets, strict=True)
        ),
    )
    assert np.all(np.abs(ephemerides(changed) - original) <= radius + 1e-7)
    assert np.all(radius[:, 0] == 0)
    assert np.all(radius[:, 1:3] == quantization / 2)
    with pytest.raises(ValueError):
        motion_rounding_radius(trajectory, quantization=float("nan"))


def test_joint_brier_bootstrap_matches_scalar_decompositions_and_digest_hydration() -> None:
    """
    Compare vectorized joint resampling with independently recomputed empirical identities and reject unmatched history.

    Returns:
        None: Marginal intervals match the scalar oracle and only exact full forecast digests hydrate legacy points.
    """
    forecasts = tuple(
        ScoredForecast(str(index), 3, 0.05, probability, outcome)
        for index, (probability, outcome) in enumerate(((0.21, 0), (0.24, 1), (0.8, 1), (0.8, 0)))
    )
    series = ForecastSeries("fixed", forecasts, "online_committed")
    study = time_decomposition((series,), probability_decimals=1)
    point = study.curves[0].points[0]
    intervals = component_intervals(point, probability_decimals=1, samples=100)
    draws = np.random.default_rng(7).integers(0, 4, size=(100, 4))
    attributes = ("reliability", "resolution", "uncertainty", "brier_score")
    oracle = []
    for indices in draws:
        repeated = tuple(evolve(forecasts[int(value)], round_id=str(index)) for index, value in enumerate(indices))
        values = decompose_brier(repeated, probability_decimals=1)
        assert values.reliability - values.resolution + values.uncertainty == pytest.approx(values.brier_score)
        oracle.append([getattr(values, name) for name in attributes])
    for name, bounds in zip(attributes, np.quantile(oracle, (0.025, 0.975), axis=0).T, strict=True):
        interval = getattr(intervals, name)
        assert (interval.lower, interval.upper) == pytest.approx(tuple(bounds))
    legacy = evolve(study, curves=(evolve(study.curves[0], points=(evolve(point, forecasts=()),)),))
    assert hydrate_brier_study(legacy, (series,)) == study
    changed = evolve(series, forecasts=(evolve(forecasts[0], probability_right=0.22), *forecasts[1:]))
    assert hydrate_brier_study(legacy, (changed,)) == legacy
    broken = evolve(legacy, curves=(evolve(legacy.curves[0], points=(evolve(point, selected_frames=(4, 3, 3, 3), forecasts=()),)),))
    with pytest.raises(ValueError, match="selected frame"):
        hydrate_brier_study(broken, (series,))


def test_adaptive_score_bounds_and_causal_vector_radii() -> None:
    """
    Check the sequential-look budget independently and exclude future coordinates from displayed motion.

    Returns:
        None: Cumulative/window radii match the stated concentration rule and causal vectors enclose rounded perturbations.
    """
    scores = (0.5,) * 100
    radius = math.sqrt(math.log(40 * 100 * 101) / 200)
    interval = bounded_score_interval(scores)
    assert (interval.lower, interval.upper) == pytest.approx((0.5 - radius, 0.5 + radius))
    window = bounded_score_interval(scores, look_index=200)
    assert window.lower is not None and interval.lower is not None and window.lower < interval.lower
    with pytest.raises(ValueError):
        bounded_score_interval(scores, look_index=99)
    trajectory = analytic_round()
    cutoffs = (2, 5, 12)
    motion = motion_frames(trajectory, cutoffs)
    future = evolve(
        trajectory, samples=tuple(sample if sample.frame <= 12 else evolve(sample, x=100.0, y=100.0) for sample in trajectory.samples)
    )
    assert motion_frames(future, cutoffs) == motion
    assert all(item.velocity_radius == 12 and item.acceleration_radius == 720 for item in motion)
    random = np.random.default_rng(7)
    perturbed = evolve(
        trajectory,
        samples=tuple(
            evolve(sample, x=sample.x + float(dx), y=sample.y + float(dy))
            for sample, (dx, dy) in zip(trajectory.samples, random.uniform(-0.05, 0.05, (len(trajectory.samples), 2)), strict=True)
        ),
    )
    for original, changed in zip(motion, motion_frames(perturbed, cutoffs), strict=True):
        assert abs(original.vx - changed.vx) <= original.velocity_radius
        assert abs(original.vy - changed.vy) <= original.velocity_radius
        assert abs(original.ax - changed.ax) <= original.acceleration_radius
        assert abs(original.ay - changed.ay) <= original.acceleration_radius


def test_retained_distribution_rows_need_no_reconstructed_raw_motion(tmp_path: Path) -> None:
    """
    Reuse complete saved per-drop measurements when older raw trajectories are not retained.

    Args:
        tmp_path (Path): Isolated distribution presentation destination.

    Returns:
        None: Exact rows and original means survive while independent-drop sampling intervals are added.
    """
    rows = (
        RoundSummary("a", "synthetic", 2, 1, 1, 0.2, "left", 10, 20, 30),
        RoundSummary("b", "synthetic", 4, 2, 2, 0.8, "right", 12, 24, 40),
    )
    report = render_distribution_metrics((("Retained control", rows),), tmp_path / "plots")
    comparisons = report["comparisons"]
    assert isinstance(comparisons, list)
    selection = comparisons[0]
    assert isinstance(selection, dict)
    runs = selection["runs"]
    assert isinstance(runs, list)
    run = runs[0]
    assert isinstance(run, dict)
    assert run["means"] == {"bounces": 3, "landing_fraction": 0.5, "minimum_speed": 11, "maximum_speed": 22}
    intervals = run["mean_intervals"]
    assert isinstance(intervals, dict)
    interval = intervals["bounces"]
    assert isinstance(interval, dict) and interval["samples"] == 2
    with pytest.raises(ValueError, match="unique retained"):
        render_distribution_metrics((("Repeated", (rows[0], rows[0])),), tmp_path / "invalid")


def test_index_refresh_preserves_authored_study_guides(tmp_path: Path) -> None:
    """
    Refresh owned figure navigation while retaining detailed manually authored study results.

    Args:
        tmp_path (Path): Isolated study root with one manual and one generated index.

    Returns:
        None: Preservation mode leaves manual bytes intact and the stricter organization default still rejects them.
    """
    manual = tmp_path / "a-manual"
    generated = tmp_path / "b-generated"
    manual.mkdir()
    generated.mkdir()
    guide = b"# Detailed results\n\nPreserve this reviewed explanation.\n"
    (manual / "README.md").write_bytes(guide)
    (generated / "README.md").write_text("<!-- Generated study index. -->\n")
    (generated / "new-figure.png").write_bytes(b"inventory only")
    with pytest.raises(ValueError, match="manually authored"):
        refresh_study_indexes(tmp_path)
    assert refresh_study_indexes(tmp_path, preserve_manual=True) == 1
    assert (manual / "README.md").read_bytes() == guide
    assert "[new-figure.png](new-figure.png)" in (generated / "README.md").read_text()
