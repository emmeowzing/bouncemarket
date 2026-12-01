"""
Check conditional Bayes metrics, finite-ensemble bias and independent-parent uncertainty against analytic identities.
"""

from __future__ import annotations

import math

import pytest
from bouncemarket.studies.stochastic.records import Snapshot, SnapshotReplay
from bouncemarket.studies.stochastic.statistics import conditional_mc_envelope, crossfit_accuracy, estimate, ratio_estimate, unbiased_floor
from bouncemarket_collector.replay import PhysicsState


@pytest.mark.parametrize("probability", [0.0, 0.1, 0.5, 0.7, 1.0])
@pytest.mark.parametrize("replays", [4, 8])
def test_finite_ensemble_floor_is_unbiased_under_the_independent_binomial_law(probability: float, replays: int) -> None:
    """
    Integrate the complete finite binomial distribution rather than testing the estimator against itself.

    Args:
        probability (float): Known conditional right-side probability.
        replays (int): Small ensemble size permitting complete independent enumeration.

    Returns:
        None: Expected corrected variance equals p(1-p), while the uncorrected plug-in is downward biased.
    """
    corrected = 0.0
    plugin = 0.0
    for successes in range(replays + 1):
        weight = math.comb(replays, successes) * probability**successes * (1 - probability) ** (replays - successes)
        outcomes = (True,) * successes + (False,) * (replays - successes)
        corrected += weight * unbiased_floor(outcomes)
        fraction = successes / replays
        plugin += weight * fraction * (1 - fraction)
    assert corrected == pytest.approx(probability * (1 - probability))
    assert plugin == pytest.approx((replays - 1) / replays * probability * (1 - probability))


def test_crossfit_and_parent_ratio_keep_different_uncertainty_units_explicit() -> None:
    """
    Expose plug-in classification optimism and preserve unequal eligible-pair denominators inside parent clusters.

    Returns:
        None: Split-half scoring is held out, ratio weighting is correct and absent targets remain unavailable.
    """
    assert crossfit_accuracy((True, True, False, False)) == 0
    assert crossfit_accuracy((True,) * 8) == 1
    with pytest.raises(ValueError, match="even"):
        crossfit_accuracy((True, False, True))
    with pytest.raises(ValueError, match="binary"):
        unbiased_floor((True,))
    result = ratio_estimate((1, 0), (1, 100), seed=7, samples=100)
    assert result.value == pytest.approx(1 / 101) and result.parent_drops == 2
    assert ratio_estimate((0, 0), (0, 0), seed=7, samples=100).value is None
    same = estimate((0.25, 0.75), seed=19, samples=100)
    assert same.value == 0.5 and same.parent_drops == 2
    assert same == estimate((0.25, 0.75), seed=19, samples=100)


def test_conditional_mc_envelope_distinguishes_draw_free_states_from_unseen_flips() -> None:
    """
    Keep an all-success stochastic sample uncertain while recognizing a source-proven absence of any future random draw.

    Returns:
        None: All-success binomial endpoints match an independent formula; controls collapse only by source structure.
    """
    snapshot = Snapshot("synthetic-parent", 0.5, 10, PhysicsState(200, 300, 0, 100, 40), 1, True)
    stochastic = SnapshotReplay(snapshot, (True,) * 128, (1,) * 128, (), (True, True), True)
    accuracy, floor = conditional_mc_envelope((stochastic,))
    expected_lower = 0.025 ** (1 / 128)
    assert accuracy[0] == pytest.approx(expected_lower) and accuracy[1] == 1
    assert floor[0] == 0 and floor[1] == pytest.approx(expected_lower * (1 - expected_lower))
    draw_free = SnapshotReplay(snapshot, (True,) * 128, (0,) * 128, (), (True, True), True)
    assert conditional_mc_envelope((draw_free,)) == ((1, 1), (0, 0))
    invalid = SnapshotReplay(snapshot, (True, False), (0, 0), (), (True, True), True)
    with pytest.raises(ValueError, match="draw-free"):
        conditional_mc_envelope((invalid,))
