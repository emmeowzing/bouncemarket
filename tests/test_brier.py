"""
Verify independent-drop Murphy identities, causal time alignment, and stored-report boundaries.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from attrs import evolve
from bouncemarket.cli.app import main
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.training import train_model
from bouncemarket.studies.brier.alignment import time_decomposition
from bouncemarket.studies.brier.decomposition import decompose_brier
from bouncemarket.studies.brier.inputs import load_online_forecasts
from bouncemarket.studies.brier.records import ForecastSeries, ScoredForecast
from bouncemarket.studies.brier.rendering import render_brier_study
from bouncemarket.trajectories.serialization import save_trajectory
from hypothesis import given
from hypothesis import strategies as st

from tests.support import analytic_round


def test_murphy_components_match_independent_hand_calculation() -> None:
    """
    Recover known calibration, resolution, and uncertainty from repeated forecast categories.

    Returns:
        None: All three terms and the separately calculated squared-error score agree.
    """
    probabilities = (0.25,) * 4 + (0.75,) * 4
    outcomes = (0, 0, 0, 1, 0, 1, 1, 1)
    records = tuple(
        ScoredForecast(f"drop-{index}", 0, 0.0, probability, outcome)
        for index, (probability, outcome) in enumerate(zip(probabilities, outcomes, strict=True))
    )
    result = decompose_brier(records)
    assert result.reliability == 0
    assert result.resolution == 0.0625
    assert result.uncertainty == 0.25
    assert result.brier_score == 0.1875
    assert result.probability_groups == 2
    assert result.singleton_groups == 0
    with pytest.raises(ValueError, match="one forecast"):
        decompose_brier(records + (records[0],))


@given(st.lists(st.tuples(st.integers(min_value=0, max_value=100), st.integers(min_value=0, max_value=1)), min_size=1, max_size=100))
def test_decomposition_identity_across_binary_samples(values: list[tuple[int, int]]) -> None:
    """
    Exercise the exact finite-sample identity across independent generated categorical forecasts.

    Args:
        values (list[tuple[int, int]]): Probability percentages and binary outcomes.

    Returns:
        None: Reconstruction, component bounds, ordering independence, and input preservation hold.
    """
    records = tuple(ScoredForecast(str(index), 0, 0.0, probability / 100, outcome) for index, (probability, outcome) in enumerate(values))
    result = decompose_brier(records)
    assert result.brier_score == pytest.approx(result.reliability - result.resolution + result.uncertainty, abs=1e-12)
    assert 0 <= result.reliability <= 1
    assert 0 <= result.resolution <= result.uncertainty + 1e-12
    assert result.uncertainty <= 0.25
    assert decompose_brier(records[::-1]) == result
    assert tuple((item.probability_right, item.outcome) for item in records) == tuple(
        (probability / 100, outcome) for probability, outcome in values
    )


def test_rounding_changes_the_decomposed_score_explicitly() -> None:
    """
    Keep rounded-category decomposition separate from the original continuous forecast score.

    Returns:
        None: Within-category forecast differences cannot silently change the three-term identity.
    """
    records = (ScoredForecast("a", 0, 0.0, 0.11, 0), ScoredForecast("b", 0, 0.0, 0.14, 1))
    raw = decompose_brier(records)
    rounded = decompose_brier(records, probability_decimals=1)
    assert raw.brier_score == pytest.approx(0.37585)
    assert rounded.brier_score == pytest.approx(0.41)
    assert rounded.raw_brier_score == raw.brier_score
    assert rounded.reliability == pytest.approx(0.16)
    assert rounded.resolution == 0
    assert rounded.uncertainty == 0.25
    assert rounded.brier_score == pytest.approx(rounded.reliability - rounded.resolution + rounded.uncertainty)


def test_time_alignment_keeps_fixed_drops_and_excludes_future_predictions() -> None:
    """
    Select the latest actual forecast at shared times without changing cohorts or crossing a reset.

    Returns:
        None: Frame selections, constant uncertainty, independent counts, and prefix invariance are checked.
    """
    records = (
        ScoredForecast("a", 0, 0.0, 0.1, 0),
        ScoredForecast("a", 60, 1.0, 0.9, 0),
        ScoredForecast("a", 120, 2.0, 0.8, 0),
        ScoredForecast("b", 30, 0.5, 0.7, 1),
        ScoredForecast("b", 90, 1.5, 0.2, 1),
        ScoredForecast("b", 150, 2.5, 0.5, 1),
    )
    method = ForecastSeries("First", records, "online_committed")
    study = time_decomposition((method,), time_step=0.5)
    assert study.round_ids == ("a", "b")
    assert [point.seconds for point in study.curves[0].points] == [0.5, 1.0, 1.5, 2.0]
    assert [point.selected_frames for point in study.curves[0].points] == [(0, 30), (60, 30), (60, 90), (120, 90)]
    assert all(point.components.rounds == 2 and point.components.uncertainty == 0.25 for point in study.curves[0].points)
    assert study.curves[0].points[0].components.brier_score == pytest.approx(0.05)
    changed = evolve(method, forecasts=tuple(evolve(item, probability_right=0.99) if item.seconds > 0.5 else item for item in records))
    assert time_decomposition((changed,), time_step=0.5).curves[0].points[0] == study.curves[0].points[0]
    matched = time_decomposition((method, ForecastSeries("Second", records[3:], "retrospective_unseen_replay")), time_step=0.5)
    assert matched.round_ids == ("b",)
    assert all(point.components.rounds == 1 and point.components.uncertainty == 0 for curve in matched.curves for point in curve.points)


def test_missing_intervals_and_inconsistent_records_are_explicit() -> None:
    """
    Preserve missing evidence and reject conflicting outcomes, coordinates, and unsupported grids.

    Returns:
        None: Empty overlap is not reported as zero error and malformed inputs are rejected.
    """
    first = ScoredForecast("a", 0, 0.0, 0.2, 0)
    later = ScoredForecast("b", 60, 1.0, 0.8, 1)
    empty = time_decomposition((ForecastSeries("Test", (first, later), "online_committed"),))
    assert empty.missing_reason is not None
    assert not empty.curves
    with pytest.raises(ValueError, match="strictly increasing"):
        time_decomposition((ForecastSeries("Test", (first, first), "online_committed"),))
    with pytest.raises(ValueError, match="identical outcomes"):
        time_decomposition(
            (ForecastSeries("One", (first,), "online_committed"), ForecastSeries("Two", (evolve(first, outcome=1),), "online_committed"))
        )
    with pytest.raises(ValueError, match="larger time step"):
        time_decomposition((ForecastSeries("Test", (first, evolve(first, frame=60, seconds=1.0)), "online_committed"),), time_step=1e-10)
    for value in (True, float("nan"), -0.1, 1.1):
        with pytest.raises(ValueError, match="actual binary"):
            evolve(first, probability_right=value)


def test_stored_online_report_and_rendered_receipt(tmp_path: Path) -> None:
    """
    Read original committed probabilities and retain complete decomposed time values and provenance.

    Args:
        tmp_path (Path): Isolated report input and new output directory.

    Returns:
        None: The CLI renders a source-bound report without a network request or additional forecasts.
    """
    path = tmp_path / "online.json"
    payload = {
        "predictions": [
            {"round_id": key, "point": {"frame": frame, "seconds": frame / 60, "depth": 0.2, "probability_right": probability}}
            for key, probability in (("a", 0.2), ("b", 0.8))
            for frame in (0, 30, 60)
        ],
        "settlements": {"a": "left", "b": "right"},
        "training_overlap_excluded": 0,
    }
    path.write_text(json.dumps(payload))
    assert main(["brier-study", "--input", str(path), "--output", str(tmp_path / "study")]) == 0
    report = json.loads((tmp_path / "study/brier-study.json").read_text())
    assert len(report["source_sha256"]) == 1
    assert set(report["renderer_inputs"]) == {
        "studies/brier/records.py",
        "studies/brier/decomposition.py",
        "studies/brier/alignment.py",
        "studies/brier/rendering.py",
        "studies/brier/uncertainty.py",
        "studies/uncertainty.py",
        "visualization/style.py",
        "visualization/provenance.py",
        "palette",
    }
    assert report["study"]["round_ids"] == ["a", "b"]
    assert report["study"]["curves"][0]["mode"] == "online_committed"
    assert report["study"]["curves"][0]["points"][0]["components"]["brier_score"] == pytest.approx(0.04)
    assert "brier-time.png" in report["artifacts"]
    loaded, _ = load_online_forecasts(path, max_bytes=10000)
    with pytest.raises(ValueError, match="new Brier"):
        render_brier_study(time_decomposition((loaded,)), tmp_path / "study")
    payload["training_overlap_excluded"] = 1
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="eligible IDs"):
        load_online_forecasts(path, max_bytes=10000)
    payload["eligible_round_ids"] = ["b"]
    path.write_text(json.dumps(payload))
    selected, _ = load_online_forecasts(path, max_bytes=10000)
    assert {item.round_id for item in selected.forecasts} == {"b"}
    with pytest.raises(ValueError, match="budget"):
        load_online_forecasts(path, max_bytes=5)


def test_fixed_models_reuse_captured_rounds_and_exclude_training_motion(tmp_path: Path) -> None:
    """
    Replay different feature methods on identical unseen captures without retraining on them.

    Args:
        tmp_path (Path): Isolated development models, external capture, and study output.

    Returns:
        None: Method cutoffs, independent labels, and renamed training exclusions remain matched.
    """
    development = tuple(analytic_round(f"development-{index}", x=25 + index * 20) for index in range(8))
    model_paths = (tmp_path / "velocity.json", tmp_path / "acceleration.json")
    for path, specification in zip(model_paths, (FeatureSpec("velocity", 3), FeatureSpec("acceleration", 9)), strict=True):
        train_model(development, path, epochs=1, specification=specification)
    _, training_ids = load_model(model_paths[0])
    trained = next(item for item in development if item.round_id in training_ids)
    dataset = tmp_path / "captured"
    dataset.mkdir()
    for index, x in enumerate((30, 90, 150)):
        save_trajectory(evolve(analytic_round(f"live-{index}", x=x), source="live"), dataset / f"round-{index}.json")
    save_trajectory(evolve(trained, round_id="renamed-training-copy", source="live"), dataset / "round-copy.json")
    output = tmp_path / "matched"
    assert (
        main(
            [
                "brier-study",
                "--model",
                str(model_paths[0]),
                "--model",
                str(model_paths[1]),
                "--dataset",
                str(dataset),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    study = json.loads((output / "brier-study.json").read_text())["study"]
    assert study["round_ids"] == ["live-0", "live-1", "live-2"]
    assert len(study["curves"]) == 2
    assert all(curve["mode"] == "retrospective_unseen_replay" for curve in study["curves"])
    schedules = [[(point["seconds"], point["selected_frames"]) for point in curve["points"]] for curve in study["curves"]]
    assert schedules[0] == schedules[1]
    assert all(point["components"]["rounds"] == 3 for curve in study["curves"] for point in curve["points"])


@pytest.mark.parametrize("probability", [True, "0.5", None, 1.5])
def test_report_rejects_coercible_or_invalid_probabilities(tmp_path: Path, probability: object) -> None:
    """
    Reject nonnumeric or out-of-domain forecast probabilities at the stored-report boundary.

    Args:
        tmp_path (Path): Isolated malformed source.
        probability (object): Invalid decoded JSON probability.

    Returns:
        None: A bounded diagnostic replaces nested converter details.
    """
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "predictions": [{"round_id": "a", "point": {"frame": 0, "seconds": 0, "probability_right": probability}}],
                "settlements": {"a": "left"},
            }
        )
    )
    with pytest.raises(ValueError, match="Invalid online forecast report"):
        load_online_forecasts(path, max_bytes=10000)
