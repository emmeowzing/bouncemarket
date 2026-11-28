"""
Retain causal probabilities and one-per-drop depth scores.
"""

from __future__ import annotations

from attrs import frozen

__all__ = ["ProbabilityPoint", "DepthScore", "DepthPrediction"]


@frozen
class ProbabilityPoint:
    """
    Retain one causal prediction without rounding the underlying numerical evidence.

    Attributes:
        frame (int): Last observed frame admitted to the classifier.
        seconds (float): Time since this independent round's launch.
        depth (float): Current y divided by the ball-center floor coordinate.
        probability_right (float): NN output in the closed interval zero to one.
    """

    frame: int
    seconds: float
    depth: float
    probability_right: float


@frozen
class DepthScore:
    """
    Score one forecast per round at its first downward crossing of a depth threshold.

    Attributes:
        depth (float): Fraction of ball-center floor depth.
        rounds (int): Independent rounds contributing an observed crossing.
        accuracy (float | None): Correct classification fraction, or None for no evidence.
        brier_score (float | None): Mean squared probability error, or None for no evidence.
    """

    depth: float
    rounds: int
    accuracy: float | None
    brier_score: float | None


@frozen
class DepthPrediction:
    """
    Retain one independent drop's forecast at a predeclared depth crossing.

    Attributes:
        round_id (str): Independent source drop.
        depth (float): Selected first-crossing depth threshold.
        probability_right (float): Unchanged fixed-model probability at that crossing.
        outcome_right (bool): Later independently published outcome.
    """

    round_id: str
    depth: float
    probability_right: float
    outcome_right: bool
