"""
Bind online probabilities to their actual receipt cutoffs.
"""

from __future__ import annotations

from collections.abc import Mapping

from attrs import frozen

from bouncemarket.studies.models.records import DepthScore, ProbabilityPoint
from bouncemarket.trajectories.records import Trajectory

__all__ = ["LiveEvaluation", "OnlinePrediction"]


@frozen
class OnlinePrediction:
    """
    Bind a causal probability to the actual receipt cutoff that produced it.

    Attributes:
        round_id (str): Independent collector-generated round identity.
        point (ProbabilityPoint): Current server frame, measured depth, and fixed-method output.
        received_seconds (float): Local monotonic receipt offset within this session.
    """

    round_id: str
    point: ProbabilityPoint
    received_seconds: float


@frozen
class LiveEvaluation:
    """
    Carry scored observations to reporting without passing a mutable recorder.

    Attributes:
        eligible (Mapping[str, Trajectory]): Newly owned mapping of unseen settled rounds in receipt order.
        predictions (tuple[OnlinePrediction, ...]): Committed observations belonging to those rounds.
        by_depth (tuple[DepthScore, ...]): One forecast per independent drop at each available threshold.
        accuracy (float | None): Classification accuracy, or None without scored observations.
        brier_score (float | None): Mean probability error, or None without scored observations.
    """

    eligible: Mapping[str, Trajectory]
    predictions: tuple[OnlinePrediction, ...]
    by_depth: tuple[DepthScore, ...]
    accuracy: float | None
    brier_score: float | None
