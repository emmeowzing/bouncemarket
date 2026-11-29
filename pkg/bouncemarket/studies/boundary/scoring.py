"""
Compare all factorial arms on common eligible independent drops, retaining missing forecast costs.
"""

from __future__ import annotations

import math
from typing import Literal

from bouncemarket.studies.boundary.records import BoundaryGain, BoundaryMetric, BoundaryObservation, BoundarySettings
from bouncemarket.studies.necessity.statistics import paired_interval

__all__ = ["issued_probability", "score_observations", "paired_gains", "conclusion"]


def issued_probability(observation: BoundaryObservation, readout: Literal["single", "mass"]) -> float | None:
    """
    Admit a sampled readout only when the full measured update met both declared deadlines.

    Args:
        observation (BoundaryObservation): Saved shared-posterior measurement.
        readout (Literal["single", "mass"]): Requested factorial readout.

    Returns:
        float | None: Issued probability, or unavailable for missing, ineligible or late evidence.
    """
    if not observation.eligible or not observation.on_time or observation.readout is None:
        return None
    return observation.readout.single_right if readout == "single" else observation.readout.mass_right


def _mean(values: tuple[float, ...]) -> float | None:
    """
    Preserve empty denominators distinctly from zero measurements.

    Args:
        values (tuple[float, ...]): Finite saved measurements.

    Returns:
        float | None: Arithmetic mean, absent for an empty cohort.
    """
    return math.fsum(values) / len(values) if values else None


def score_observations(observations: tuple[BoundaryObservation, ...], settings: BoundarySettings) -> tuple[BoundaryMetric, ...]:
    """
    Score approximate forecasts and neutral fallbacks without selecting available subsets for the primary comparison.

    Args:
        observations (tuple[BoundaryObservation, ...]): Complete retained replay grid.
        settings (BoundarySettings): Predeclared cutoff and runtime grid.

    Returns:
        tuple[BoundaryMetric, ...]: Every factorial arm at every declared cutoff and allowance.
    """
    rows = []
    for budget in settings.budgets:
        for seconds in settings.times:
            for policy in ("uniform", "boundary"):
                selected = tuple(
                    item
                    for item in observations
                    if item.budget == budget and item.seconds == seconds and item.policy == policy and item.eligible
                )
                for mode in ("single", "mass"):
                    probabilities = tuple((issued_probability(item, mode), float(item.outcome == "right")) for item in selected)
                    rows.append(
                        BoundaryMetric(
                            f"{policy}-{mode}",
                            seconds,
                            budget,
                            len(selected),
                            sum(value is not None for value, _ in probabilities),
                            _mean(tuple(((value if value is not None else 0.5) - truth) ** 2 for value, truth in probabilities)),
                            _mean(tuple((value - truth) ** 2 for value, truth in probabilities if value is not None)),
                            _mean(tuple(item.elapsed for item in selected)),
                            _mean(tuple(item.forecast.unresolved_mass for item in selected if item.forecast is not None)),
                            _mean(tuple(item.readout.unresolved_mass for item in selected if item.readout is not None)),
                            _mean(tuple(float(item.forecast.simulated_starts) for item in selected if item.forecast is not None)),
                        )
                    )
    return tuple(rows)


def paired_gains(observations: tuple[BoundaryObservation, ...], settings: BoundarySettings) -> tuple[BoundaryGain, ...]:
    """
    Bootstrap matched Brier differences using whole drops and identical fallback rules.

    Args:
        observations (tuple[BoundaryObservation, ...]): Complete same-drop policy measurements.
        settings (BoundarySettings): Explicit cutoff, compute and bootstrap choices.

    Returns:
        tuple[BoundaryGain, ...]: Refinement and readout effects, positive when the candidate improves Brier.
    """
    rows = []
    comparisons = (("boundary-mass", "uniform-mass"), ("boundary-mass", "boundary-single"), ("uniform-mass", "uniform-single"))
    for budget in settings.budgets:
        for seconds in settings.times:
            selected: dict[tuple[str, str], BoundaryObservation] = {
                (item.round_id, item.policy): item
                for item in observations
                if item.budget == budget and item.seconds == seconds and item.eligible
            }
            ids = sorted({round_id for round_id, _ in selected})
            for candidate, reference in comparisons:
                values = []
                candidate_policy, candidate_mode = candidate.split("-")
                reference_policy, reference_mode = reference.split("-")
                for round_id in ids:
                    a, b = selected[round_id, candidate_policy], selected[round_id, reference_policy]
                    pa = issued_probability(a, "mass" if candidate_mode == "mass" else "single")
                    pb = issued_probability(b, "mass" if reference_mode == "mass" else "single")
                    truth = float(a.outcome == "right")
                    values.append(((pb if pb is not None else 0.5) - truth) ** 2 - ((pa if pa is not None else 0.5) - truth) ** 2)
                differences = tuple(values)
                rows.append(
                    BoundaryGain(
                        candidate,
                        reference,
                        seconds,
                        budget,
                        len(values),
                        _mean(differences),
                        paired_interval(differences, seed=settings.seed, samples=1000),
                    )
                )
    return tuple(rows)


def conclusion(gains: tuple[BoundaryGain, ...], settings: BoundarySettings) -> str:
    """
    Limit the conclusion to the predeclared refinement comparison on the reused test cohort.

    Args:
        gains (tuple[BoundaryGain, ...]): Retained paired independent-drop measurements.
        settings (BoundarySettings): Sole primary cutoff and runtime choice.

    Returns:
        str: Evidence statement without a chaos proof, fresh confirmation or profitability claim.
    """
    primary = next(
        item
        for item in gains
        if item.candidate == "boundary-mass"
        and item.reference == "uniform-mass"
        and item.seconds == settings.primary_seconds
        and item.budget == settings.primary_budget
    )
    if primary.gain is None:
        return "No primary-cutoff drop was eligible before the modeled close; refinement value remains unmeasured."
    evidence = (
        "A positive paired Brier gain was observed"
        if primary.interval is not None and primary.interval[0] > 0
        else "A positive paired Brier gain was not established"
    )
    return (
        f"{evidence} for boundary-focused mass forecasts at {settings.primary_seconds:g}s and {settings.primary_budget * 1000:g} ms "
        f"per update: gain {primary.gain:.4f} across {primary.drops} reused test drops. "
        "This retrospective cohort was previously analyzed; a fresh untouched confirmation is still required."
    )
