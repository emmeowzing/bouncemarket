"""
Check pure live scoring independently of mutable capture state and plotting.
"""

from __future__ import annotations

import pytest
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.studies.live.records import OnlinePrediction
from bouncemarket.studies.live.scoring import score_predictions
from bouncemarket.studies.models.records import ProbabilityPoint

from tests.support import analytic_round


@pytest.mark.parametrize("exclude_by_motion", [False, True])
def test_live_scoring_excludes_training_and_preserves_inputs(exclude_by_motion: bool) -> None:
    """
    Exclude either known identity or motion while scoring only received unseen cutoffs.

    Args:
        exclude_by_motion (bool): Whether exclusion uses a canonical motion binding instead of its identity.

    Returns:
        None: Independent-drop depth selection, raw metrics, and caller-owned inputs are preserved.
    """
    trained = analytic_round("trained", x=40)
    unseen = analytic_round("unseen", x=140)
    completed = {trained.round_id: trained, unseen.round_id: unseen}
    predictions = (
        OnlinePrediction(trained.round_id, ProbabilityPoint(2, 2 / 60, 0.2, 0.1), 0.1),
        OnlinePrediction(unseen.round_id, ProbabilityPoint(2, 2 / 60, 0.2, 0.8), 0.2),
        OnlinePrediction(unseen.round_id, ProbabilityPoint(30, 0.5, 0.8, 0.9), 0.6),
        OnlinePrediction("pending", ProbabilityPoint(2, 2 / 60, 0.2, 0.5), 0.7),
    )
    original_items = tuple(completed.items())
    evaluation = score_predictions(
        predictions,
        completed,
        training_ids=() if exclude_by_motion else (trained.round_id,),
        training_fingerprints=(motion_fingerprint(trained),) if exclude_by_motion else (),
    )
    assert tuple(completed.items()) == original_items
    assert evaluation.eligible is not completed
    assert list(evaluation.eligible) == [unseen.round_id]
    assert evaluation.predictions == predictions[1:3]
    assert evaluation.accuracy == 1.0
    assert evaluation.brier_score == pytest.approx(0.025)
    assert evaluation.by_depth[0].rounds == 1
    assert evaluation.by_depth[0].brier_score == pytest.approx(0.04)
    assert evaluation.by_depth[2].brier_score == pytest.approx(0.01)
    assert evaluation.by_depth[-1].rounds == 0
    assert evaluation.by_depth[-1].accuracy is None
    assert len(predictions) == 4


def test_empty_live_scoring_retains_missing_evidence() -> None:
    """
    Return explicit empty metrics without requiring a model or renderer.

    Returns:
        None: No synthetic score is invented when no independent result has settled.
    """
    evaluation = score_predictions((), {}, training_ids=(), training_fingerprints=())
    assert not evaluation.eligible
    assert not evaluation.predictions
    assert evaluation.accuracy is None
    assert evaluation.brier_score is None
    assert len(evaluation.by_depth) == 9
    assert all(point.rounds == 0 and point.accuracy is None and point.brier_score is None for point in evaluation.by_depth)
