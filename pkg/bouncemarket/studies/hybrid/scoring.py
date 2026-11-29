"""
Score causal hybrid forecasts on independent drops with explicit abstention fallback and paired uncertainty.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from attrs import evolve

from bouncemarket.studies.hybrid.records import HybridMetric
from bouncemarket.studies.necessity.statistics import paired_interval

if TYPE_CHECKING:
    from bouncemarket.studies.hybrid.records import HybridObservation, HybridSettings

__all__ = ["score_hybrid", "calibrated_observations", "calibration_scale", "paired_gains"]


def score_hybrid(observations: tuple[HybridObservation, ...]) -> tuple[HybridMetric, ...]:
    """
    Compare methods at fixed cutoffs while retaining every eligible abstention as the same explicit neutral fallback.

    Args:
        observations (tuple[HybridObservation, ...]): Frozen causal predictions, not repeated measurements from a training fit.

    Returns:
        tuple[HybridMetric, ...]: Deterministic whole-drop Brier, descriptive calibration, coverage and latency summaries.

    Raises:
        ValueError: If a method/phase/cutoff contains duplicate independent-drop observations.
    """
    keys = sorted({(item.phase, item.method, item.seconds) for item in observations})
    metrics = []
    for phase, method, seconds in keys:
        group = tuple(item for item in observations if (item.phase, item.method, item.seconds) == (phase, method, seconds))
        if len({item.round_id for item in group}) != len(group):
            raise ValueError("A hybrid metric must contain at most one forecast per independent drop and cutoff")
        eligible = tuple(item for item in group if item.modeled_open)
        available = tuple(item for item in eligible if item.probability_right is not None and item.deadline_met)
        probabilities = np.asarray(
            [item.probability_right if item.probability_right is not None and item.deadline_met else 0.5 for item in eligible]
        )
        outcomes = np.asarray([item.outcome_right for item in eligible], dtype=np.float64)
        losses = (probabilities - outcomes) ** 2
        gaps = []
        for index in range(4):
            selected = (probabilities >= index / 4) & (probabilities < (index + 1) / 4 if index < 3 else probabilities <= 1)
            if np.any(selected):
                gaps.append(float(np.sum(selected)) * abs(float(np.mean(probabilities[selected] - outcomes[selected]))))
        metrics.append(
            HybridMetric(
                phase,
                method,
                seconds,
                len(eligible),
                len(available),
                float(np.mean(losses)) if eligible else None,
                math.fsum(
                    (float(item.probability_right) - item.outcome_right) ** 2 for item in available if item.probability_right is not None
                )
                / len(available)
                if available
                else None,
                float(np.mean((probabilities >= 0.5) == outcomes)) if eligible else None,
                math.fsum(gaps) / len(eligible) if eligible else None,
                float(np.quantile([item.elapsed_seconds for item in eligible], 0.95)) if eligible else None,
                math.fsum(item.unresolved_mass for item in eligible) / len(eligible) if eligible else None,
                sum(not item.deadline_met for item in eligible),
            )
        )
    return tuple(metrics)


def calibrated_observations(observations: tuple[HybridObservation, ...], *, scale: float, method: str) -> tuple[HybridObservation, ...]:
    """
    Apply frozen calibration while preserving unfinished physical support in the operational range.

    Args:
        observations (tuple[HybridObservation, ...]): One fixed selected method's raw observations.
        scale (float): Fixed zero-through-one shrinkage strength; zero issues neutral probabilities where raw support exists.
        method (str): Distinct calibrated-output identity.

    Returns:
        tuple[HybridObservation, ...]: New observations preserving timing, abstentions and an operational envelope containing
            both the original finite-state range and calibrated probability; calibration cannot narrow physical unknown mass.

    Raises:
        ValueError: If calibration strength is invalid.
    """
    if not math.isfinite(scale) or not 0 <= scale <= 1:
        raise ValueError("Calibration shrinkage must be finite and in zero through one")
    return tuple(
        evolve(
            item,
            method=method,
            probability_right=0.5 + scale * (item.probability_right - 0.5) if item.probability_right is not None else None,
            lower=min(item.lower, 0.5 + scale * (item.probability_right - 0.5))
            if item.lower is not None and item.probability_right is not None
            else item.lower,
            upper=max(item.upper, 0.5 + scale * (item.probability_right - 0.5))
            if item.upper is not None and item.probability_right is not None
            else item.upper,
        )
        for item in observations
    )


def calibration_scale(observations: tuple[HybridObservation, ...], *, primary_seconds: float) -> float:
    """
    Choose a bounded one-parameter shrinkage using only the reserved independent calibration drops.

    Args:
        observations (tuple[HybridObservation, ...]): Selected frozen law's calibration-only causal forecasts.
        primary_seconds (float): Predeclared outcome cutoff.

    Returns:
        float: Deterministic grid strength minimizing calibration Brier, preferring more shrinkage on ties; zero without support.
    """
    group = tuple(item for item in observations if item.seconds == primary_seconds and item.modeled_open)
    if not group:
        return 0.0
    return min(
        (index / 10 for index in range(11)),
        key=lambda scale: (
            math.fsum(
                (0.5 + scale * (item.probability_right - 0.5) - item.outcome_right) ** 2
                if item.probability_right is not None and item.deadline_met
                else 0.25
                for item in group
            ),
            scale,
        ),
    )


def paired_gains(
    observations: tuple[HybridObservation, ...], selected: str, settings: HybridSettings
) -> dict[str, tuple[float, float, float, int]]:
    """
    Compare frozen selected output against controls using the same primary-cutoff independent drops.

    Args:
        observations (tuple[HybridObservation, ...]): Outer-test predictions, with identical abstention fallback rules.
        selected (str): Fixed selected output identity.
        settings (HybridSettings): Predeclared primary cutoff and independent-drop bootstrap budget.

    Returns:
        dict[str, tuple[float, float, float, int]]: Reference-minus-selected mean Brier, paired 95% interval and actual drop count.
    """
    chosen = {
        item.round_id: (item.probability_right if item.probability_right is not None and item.deadline_met else 0.5, item.outcome_right)
        for item in observations
        if item.phase == "test" and item.method == selected and item.seconds == settings.primary_seconds and item.modeled_open
    }
    result = {}
    for reference in ("neutral-half", "direct-default", "published-physics", "native-scalar", "raw-shallow", "launch-mesh"):
        differences = []
        for item in observations:
            if item.phase != "test" or item.method != reference or item.seconds != settings.primary_seconds or not item.modeled_open:
                continue
            if item.round_id not in chosen:
                continue
            probability = item.probability_right if item.probability_right is not None and item.deadline_met else 0.5
            candidate, outcome = chosen[item.round_id]
            differences.append((probability - outcome) ** 2 - (candidate - outcome) ** 2)
        interval = paired_interval(tuple(differences), seed=settings.seeds[0], samples=settings.bootstrap_samples)
        if interval is not None:
            result[reference] = (math.fsum(differences) / len(differences), interval[0], interval[1], len(differences))
    return result
