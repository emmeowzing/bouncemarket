"""
Score minimal standalone forecasts and local contact residuals using independent drops and separate uncertainty sources.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from bouncemarket.learning.uncertainty import rounding_probability_bounds
from bouncemarket.studies.minimal.records import ClassificationMetric, ClassificationObservation, ContactMetric
from bouncemarket.studies.uncertainty import binomial_interval, mean_interval

if TYPE_CHECKING:
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.studies.minimal.records import MinimalSettings
    from bouncemarket.studies.necessity.records import ContactLoss, MethodDefinition
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["classify_rounds", "classification_metrics", "contact_metrics"]


def classify_rounds(
    model: PathClassifier | None,
    rounds: tuple[Trajectory, ...],
    settings: MinimalSettings,
    *,
    method: str,
    prior: float,
) -> tuple[ClassificationObservation, ...]:
    """
    Replay one frozen classifier at explicit causal cutoffs without changing its weights or observing future features.

    Args:
        model (PathClassifier | None): Frozen standalone classifier; None selects the frozen development-prior control.
        rounds (tuple[Trajectory, ...]): Explicit complete validation or outer-test drops.
        settings (MinimalSettings): Predeclared times and coordinate-rounding assumption.
        method (str): Stable method identity.
        prior (float): Development-only right-outcome fraction, used only by the non-neural control.

    Returns:
        tuple[ClassificationObservation, ...]: One record per drop/cutoff, retaining closed and unavailable observations.

    Raises:
        ValueError: If labels, cadence or the frozen prior are invalid.
    """
    if not math.isfinite(prior) or not 0 <= prior <= 1:
        raise ValueError("Use a frozen zero-to-one development prior")
    result = []
    for trajectory in rounds:
        if not trajectory.complete or trajectory.outcome is None or trajectory.fps != 60:
            raise ValueError("Minimal-neural evaluation requires complete independent 60 Hz drops")
        close = next((max(0, sample.frame - 12) for sample in trajectory.samples if round(sample.y, 1) > trajectory.board.last_row_y), None)
        for seconds in settings.times:
            frame = int(seconds * trajectory.fps)
            present = 2 <= frame < len(trajectory.samples)
            probability = lower = upper = None
            if present:
                if model is None:
                    probability = lower = upper = prior
                else:
                    bounds = rounding_probability_bounds(model, trajectory, frame, quantization=settings.quantization)
                    probability, lower, upper = bounds.probability_right, bounds.lower, bounds.upper
            result.append(
                ClassificationObservation(
                    method,
                    trajectory.round_id,
                    seconds,
                    frame,
                    present and close is not None and frame < close,
                    probability,
                    lower,
                    upper,
                    trajectory.outcome == "right",
                )
            )
    return tuple(result)


def classification_metrics(
    observations: tuple[ClassificationObservation, ...], methods: tuple[tuple[str, int], ...], settings: MinimalSettings
) -> tuple[ClassificationMetric, ...]:
    """
    Compare matched pre-close forecasts with exact accuracy and independent-drop Brier intervals.

    Args:
        observations (tuple[ClassificationObservation, ...]): Frozen same-drop/same-time forecast inventory.
        methods (tuple[tuple[str, int], ...]): Stable method keys and actual fitted parameter counts.
        settings (MinimalSettings): Predeclared cutoffs, seed and resampling count.

    Returns:
        tuple[ClassificationMetric, ...]: Pointwise score intervals plus distinct conditional rounding-score ranges.

    Raises:
        ValueError: If a method repeats a drop/cutoff or a probability bound is inconsistent.
    """
    identities = {(item.method, item.round_id, item.seconds) for item in observations}
    if len(identities) != len(observations):
        raise ValueError("Standalone scores require one prediction per method/drop/cutoff")
    result = []
    for method_index, (method, parameters) in enumerate(methods):
        for time_index, seconds in enumerate(settings.times):
            selected = tuple(item for item in observations if item.method == method and item.seconds == seconds and item.modeled_open)
            correct = []
            brier = []
            lower_accuracy = []
            upper_accuracy = []
            lower_brier = []
            upper_brier = []
            for item in selected:
                probability, lower, upper = item.probability_right, item.rounding_lower, item.rounding_upper
                if probability is None or lower is None or upper is None or not 0 <= lower <= probability <= upper <= 1:
                    raise ValueError("Eligible standalone observations require ordered finite zero-to-one probability bounds")
                truth = float(item.outcome_right)
                correct.append((probability >= 0.5) == item.outcome_right)
                brier.append((probability - truth) ** 2)
                lower_accuracy.append(lower >= 0.5 if item.outcome_right else upper < 0.5)
                upper_accuracy.append(upper >= 0.5 if item.outcome_right else lower < 0.5)
                endpoints = ((lower - truth) ** 2, (upper - truth) ** 2)
                lower_brier.append(min(endpoints))
                upper_brier.append(max(endpoints))
            count = len(selected)
            result.append(
                ClassificationMetric(
                    method,
                    parameters,
                    seconds,
                    count,
                    sum(correct) / count if count else None,
                    math.fsum(brier) / count if count else None,
                    binomial_interval(sum(correct), count),
                    mean_interval(
                        tuple(brier), seed=(settings.seed + 31 * method_index + time_index) % 2**32, samples=settings.bootstrap_samples
                    ),
                    sum(lower_accuracy) / count if count else None,
                    sum(upper_accuracy) / count if count else None,
                    math.fsum(lower_brier) / count if count else None,
                    math.fsum(upper_brier) / count if count else None,
                )
            )
    return tuple(result)


def contact_metrics(
    losses: tuple[ContactLoss, ...], methods: tuple[MethodDefinition, ...], settings: MinimalSettings
) -> tuple[ContactMetric, ...]:
    """
    Average local normal-speed errors equally by independent drop rather than by the number of contacts.

    Args:
        losses (tuple[ContactLoss, ...]): Fixed-contact point errors and conditional rounding ranges per outer-test drop.
        methods (tuple[MethodDefinition, ...]): Frozen zero/scalar/five-parameter local controls.
        settings (MinimalSettings): Explicit independent-drop bootstrap settings.

    Returns:
        tuple[ContactMetric, ...]: Local-contact sampling intervals and separately retained measurement sensitivity.
    """
    result = []
    for index, method in enumerate(methods):
        selected = tuple(item for item in losses if item.method == method.key)
        values = tuple(item.normal_velocity_mse for item in selected)
        lower = tuple(item.rounding_lower for item in selected if item.rounding_lower is not None)
        upper = tuple(item.rounding_upper for item in selected if item.rounding_upper is not None)
        count = len(selected)
        result.append(
            ContactMetric(
                method.key,
                method.learned_parameters,
                count,
                sum(item.contacts for item in selected),
                math.fsum(values) / count if count else None,
                mean_interval(values, seed=(settings.seed + index) % 2**32, samples=settings.bootstrap_samples),
                math.fsum(lower) / count if count and len(lower) == count else None,
                math.fsum(upper) / count if count and len(upper) == count else None,
            )
        )
    return tuple(result)
