"""
Verify causal derivative features against independent analytic motion and noisy measurements.
"""

from __future__ import annotations

import numpy as np
import pytest
from attrs import evolve
from bouncemarket.learning.features import FeatureSpec, prefix_features
from bouncemarket.trajectories.records import Sample

from tests.support import analytic_round


@pytest.mark.parametrize("window", [3, 9])
def test_causal_acceleration_matches_analytic_truth(window: int) -> None:
    """
    Recover constant acceleration without reading beyond the permitted prefix.

    Args:
        window (int): Raw or smoothed trailing polynomial window.

    Returns:
        None: Position, velocity, acceleration, and future-coordinate invariance are asserted.
    """
    trajectory = analytic_round()
    specification = FeatureSpec("acceleration", window)
    values = prefix_features(trajectory, 30, specification)
    np.testing.assert_allclose(values, [45 / 200, 25 / 102, 10 / 200, 100 / 102, 0, 200 / 102], atol=1e-6)
    future = evolve(
        trajectory,
        samples=tuple(sample if sample.frame <= 30 else Sample(sample.frame, sample.x + 12, sample.y) for sample in trajectory.samples),
    )
    np.testing.assert_array_equal(values, prefix_features(future, 30, specification))
    assert specification.dimensions == 6


def test_trailing_smoothing_reduces_derivative_noise() -> None:
    """
    Compare raw and longer trailing acceleration estimates under known coordinate noise.

    Returns:
        None: The fixed noisy analytic fixture has lower acceleration error with a nine-frame fit.
    """
    trajectory = analytic_round(noise=0.05)
    raw = np.asarray([prefix_features(trajectory, frame, FeatureSpec("acceleration", 3))[5] for frame in range(12, 50)])
    smooth = np.asarray([prefix_features(trajectory, frame, FeatureSpec("acceleration", 9))[5] for frame in range(12, 50)])
    truth = 200 / trajectory.board.height
    assert np.mean((smooth - truth) ** 2) < np.mean((raw - truth) ** 2)


def test_features_preserve_position_and_reject_missing_prefix() -> None:
    """
    Keep derivative requirements distinct from the position-only input contract.

    Returns:
        None: Position width, unavailable cutoffs, and cross-gap rejection are asserted.
    """
    trajectory = analytic_round()
    assert prefix_features(trajectory, 0, FeatureSpec("position")).shape == (2,)
    with pytest.raises(ValueError, match="three"):
        prefix_features(trajectory, 1, FeatureSpec("acceleration"))
    with pytest.raises(ValueError, match="measured"):
        prefix_features(trajectory, 1000, FeatureSpec())
    partial = evolve(
        trajectory,
        samples=trajectory.samples[:5] + trajectory.samples[6:],
        complete=False,
        outcome=None,
        result_added=False,
        incomplete_reason="Synthetic missing frame",
    )
    with pytest.raises(ValueError, match="contiguous"):
        prefix_features(partial, 7, FeatureSpec("acceleration"))
