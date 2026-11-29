"""
Score committed live observations without changing a model or creating artifacts.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.studies.live.records import LiveEvaluation, OnlinePrediction
from bouncemarket.studies.models.records import DepthScore
from bouncemarket.trajectories.records import Trajectory

__all__ = ["score_predictions"]


def score_predictions(
    predictions: tuple[OnlinePrediction, ...],
    completed: Mapping[str, Trajectory],
    *,
    training_ids: tuple[str, ...],
    training_fingerprints: tuple[str, ...],
) -> LiveEvaluation:
    """
    Exclude known training motion and evaluate actual received cutoffs only.

    Args:
        predictions (tuple[OnlinePrediction, ...]): Ordered pre-settlement observations.
        completed (Mapping[str, Trajectory]): Collector-validated independent settlements.
        training_ids (tuple[str, ...]): Original model training identities.
        training_fingerprints (tuple[str, ...]): Known canonical training-motion digests.

    Returns:
        LiveEvaluation: Newly owned selections and metrics, preserving caller-owned inputs.
    """
    unseen = {
        key: value for key, value in completed.items() if key not in training_ids and motion_fingerprint(value) not in training_fingerprints
    }
    selected = tuple(item for item in predictions if item.round_id in unseen)
    truth = np.asarray([float(unseen[item.round_id].outcome == "right") for item in selected])
    probability = np.asarray([item.point.probability_right for item in selected])
    scores = []

    # Choose one actually committed forecast per drop and threshold, including missing crossings.
    for depth in (index / 10 for index in range(1, 10)):
        first = [next((item for item in selected if item.round_id == key and item.point.depth >= depth), None) for key in unseen]
        points = [item for item in first if item is not None]
        p = np.asarray([item.point.probability_right for item in points])
        y = np.asarray([float(unseen[item.round_id].outcome == "right") for item in points])
        scores.append(
            DepthScore(
                depth,
                len(points),
                float(np.mean((p >= 0.5) == (y >= 0.5))) if len(points) else None,
                float(np.mean((p - y) ** 2)) if len(points) else None,
            )
        )
    return LiveEvaluation(
        unseen,
        selected,
        tuple(scores),
        float(np.mean((probability >= 0.5) == (truth >= 0.5))) if len(selected) else None,
        float(np.mean((probability - truth) ** 2)) if len(selected) else None,
    )
