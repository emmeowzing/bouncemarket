"""
Measure fixed-model probability traces and independent-drop depth accuracy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.learning.inference import predict_probability

if TYPE_CHECKING:
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory
from bouncemarket.studies.models.records import DepthScore, ProbabilityPoint

__all__ = ["probability_trace", "depth_scores"]


_DEPTHS = tuple(index / 10 for index in range(1, 10))


def probability_trace(model: PathClassifier, trajectory: Trajectory, *, every: int = 1) -> tuple[ProbabilityPoint, ...]:
    """
    Replay a classifier throughout a round while respecting each frame's observation cutoff.

    Args:
        model (PathClassifier): CPU model with its recorded derivative specification.
        trajectory (Trajectory): Stored complete or in-progress independent round.
        every (int): Positive frame stride; the last measured frame is always retained.

    Returns:
        tuple[ProbabilityPoint, ...]: Ordered prefix probabilities and measured depth/time.

    Raises:
        ValueError: If the stride is nonpositive or selected prefixes are not contiguous.
    """
    if every < 1:
        raise ValueError("Use a positive probability-trace stride")
    samples = trajectory.samples
    indices = sorted(set(range(2, len(samples), every)) | ({len(samples) - 1} if len(samples) >= 3 else set()))
    return tuple(
        ProbabilityPoint(
            samples[index].frame,
            samples[index].frame / trajectory.fps,
            samples[index].y / (trajectory.board.height - trajectory.board.ball_r),
            predict_probability(model, trajectory, samples[index].frame),
        )
        for index in indices
    )


def depth_scores(model: PathClassifier, rounds: tuple[Trajectory, ...]) -> tuple[DepthScore, ...]:
    """
    Compare outcome accuracy at matched physical depths without pooling repeated bounces as independent drops.

    Args:
        model (PathClassifier): CPU classifier evaluated without fitting or changing its weights.
        rounds (tuple[Trajectory, ...]): Explicit complete evaluation partition.

    Returns:
        tuple[DepthScore, ...]: Threshold scores with the actual independent-drop count beside each result.
    """
    results = []
    for depth in _DEPTHS:
        probabilities = []
        outcomes = []
        for trajectory in rounds:
            floor = trajectory.board.height - trajectory.board.ball_r
            sample = next((sample for sample in trajectory.samples[2:] if sample.y >= depth * floor), None)
            if sample is not None and trajectory.complete and trajectory.outcome is not None:
                probabilities.append(predict_probability(model, trajectory, sample.frame))
                outcomes.append(float(trajectory.outcome == "right"))
        probability = np.asarray(probabilities)
        truth = np.asarray(outcomes)
        results.append(
            DepthScore(
                depth,
                len(probability),
                float(np.mean((probability >= 0.5) == (truth >= 0.5))) if len(probability) else None,
                float(np.mean((probability - truth) ** 2)) if len(probability) else None,
            )
        )
    return tuple(results)
