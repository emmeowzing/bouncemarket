"""
Compare held-out probabilities and hypothetical decisions on common independent drops.
"""

from __future__ import annotations

import math
from statistics import mean

import numpy as np

from bouncemarket.studies.necessity.records import CallObservation, MethodDefinition, MethodMetric, NecessitySettings, PairedGain
from bouncemarket.studies.necessity.replay import hypothetical_call
from bouncemarket.studies.necessity.statistics import paired_interval

__all__ = ["score_observations", "paired_gains", "study_conclusion"]


def _usable(item: CallObservation) -> bool:
    """
    Admit a consistent on-time forecast without converting absent evidence into a correct or incorrect call.

    Args:
        item (CallObservation): Retained shared-cutoff observation.

    Returns:
        bool: Whether bounds, timing and retrospective admission permit scoring its point forecast.
    """
    return item.modeled_open and item.deadline_met and item.probability_right is not None


def score_observations(
    observations: tuple[CallObservation, ...], methods: tuple[MethodDefinition, ...], settings: NecessitySettings
) -> tuple[MethodMetric, ...]:
    """
    Score every ablation and fixed cutoff with explicit coverage, unresolved mass and deadline misses.

    Args:
        observations (tuple[CallObservation, ...]): Complete retained replay decisions.
        methods (tuple[MethodDefinition, ...]): Frozen ablation order.
        settings (NecessitySettings): Predeclared shared cutoffs and decision choices.

    Returns:
        tuple[MethodMetric, ...]: Independent-drop metrics, preserving unavailable values as None.

    Raises:
        ValueError: If repeated rows, nonfinite data or inconsistent probability bounds corrupt the comparison.
    """
    keys = {method.key for method in methods}
    round_ids = {item.round_id for item in observations}
    expected = {(key, round_id, seconds) for key in keys for round_id in round_ids for seconds in settings.times}
    if len(expected) != len(observations) or {(item.method, item.round_id, item.seconds) for item in observations} != expected:
        raise ValueError("Necessity scoring needs exactly one observation for every declared method, drop and cutoff")
    for item in observations:
        if (
            item.method not in keys
            or item.seconds not in settings.times
            or not math.isfinite(item.elapsed_seconds)
            or item.elapsed_seconds < 0
            or item.deadline_met != (item.elapsed_seconds <= settings.forecast_seconds + settings.deadline_slack_seconds)
            or not math.isfinite(item.utility)
            or not math.isfinite(item.unresolved_mass)
            or not 0 <= item.unresolved_mass <= 1
            or (item.lower is None) != (item.upper is None)
            or (item.lower is None) != (item.probability_right is None)
            or item.lower is not None
            and item.upper is not None
            and item.probability_right is not None
            and (
                not 0 <= item.lower <= item.probability_right <= item.upper <= 1
                or not math.isclose(item.probability_right, (item.lower + item.upper) / 2, abs_tol=1e-12)
            )
        ):
            raise ValueError("Necessity observations require finite timing and consistent conditional probability bounds")
        expected_pick = (
            hypothetical_call(item.lower, item.upper, cost=settings.call_cost, minimum_edge=settings.minimum_edge)
            if item.modeled_open and item.deadline_met
            else None
        )
        expected_utility = float(expected_pick == item.outcome) - settings.call_cost if expected_pick is not None else 0.0
        if item.pick != expected_pick or item.utility != expected_utility:
            raise ValueError("Stored hypothetical decisions must follow the predeclared probability-bound rule and payout")
    for round_id in round_ids:
        if len({item.outcome for item in observations if item.round_id == round_id}) != 1:
            raise ValueError("Every method must use the same held-out settlement for an independent drop")
        for seconds in settings.times:
            cases = tuple(item for item in observations if item.round_id == round_id and item.seconds == seconds)
            if len({(item.frame, item.modeled_open) for item in cases}) != 1:
                raise ValueError("Every method must use the same causal cutoff and retrospective market admission")
    results = []
    for method in methods:
        for seconds in settings.times:
            eligible = tuple(item for item in observations if item.method == method.key and item.seconds == seconds and item.modeled_open)
            usable = tuple(item for item in eligible if _usable(item))
            probabilities = tuple(
                (float(item.probability_right), item.outcome == "right") for item in usable if item.probability_right is not None
            )
            calls = tuple(item for item in eligible if item.pick is not None)
            widths = tuple(item.upper - item.lower for item in usable if item.lower is not None and item.upper is not None)
            results.append(
                MethodMetric(
                    method.key,
                    seconds,
                    len(eligible),
                    len(usable),
                    mean((value >= 0.5) == truth for value, truth in probabilities) if probabilities else None,
                    mean((value - truth) ** 2 for value, truth in probabilities) if probabilities else None,
                    mean(widths) if widths else None,
                    mean(item.unresolved_mass for item in usable) if usable else None,
                    len(calls),
                    mean(item.pick == item.outcome for item in calls) if calls else None,
                    mean(item.utility for item in eligible) if eligible else None,
                    float(np.quantile([item.elapsed_seconds for item in eligible], 0.95)) if eligible else None,
                    sum(not item.deadline_met for item in eligible),
                )
            )
    return tuple(results)


def paired_gains(observations: tuple[CallObservation, ...], settings: NecessitySettings) -> tuple[PairedGain, ...]:
    """
    Compare the shared NN with each non-neural control on the same independent drops.

    Args:
        observations (tuple[CallObservation, ...]): Same-cutoff held-out evidence.
        settings (NecessitySettings): Fixed cutoff and bootstrap choices.

    Returns:
        tuple[PairedGain, ...]: Exploratory per-cutoff paired intervals; contacts and repeated cutoffs do not increase sample count.
    """
    gains = []
    for reference in ("published-physics", "calibrated-contact"):
        for seconds in settings.times:
            selected = {(item.method, item.round_id): item for item in observations if item.seconds == seconds}
            pairs = tuple(
                (item, selected[(reference, item.round_id)])
                for item in observations
                if item.seconds == seconds
                and item.method == "contact-nn"
                and item.modeled_open
                and (reference, item.round_id) in selected
                and selected[(reference, item.round_id)].modeled_open
            )
            brier = tuple(
                (float(base.probability_right) - (base.outcome == "right")) ** 2
                - (float(candidate.probability_right) - (candidate.outcome == "right")) ** 2
                for candidate, base in pairs
                if _usable(candidate) and _usable(base) and candidate.probability_right is not None and base.probability_right is not None
            )
            utility = tuple(candidate.utility - base.utility for candidate, base in pairs)
            gains.append(
                PairedGain(
                    "contact-nn",
                    reference,
                    seconds,
                    len(brier),
                    len(utility),
                    mean(brier) if brier else None,
                    paired_interval(brier, seed=settings.seed, samples=settings.bootstrap_samples),
                    mean(utility) if utility else None,
                    paired_interval(utility, seed=settings.seed, samples=settings.bootstrap_samples),
                )
            )
    return tuple(gains)


def study_conclusion(
    gains: tuple[PairedGain, ...], metrics: tuple[MethodMetric, ...], methods: tuple[MethodDefinition, ...], settings: NecessitySettings
) -> str:
    """
    Apply the predeclared primary comparison without selecting a favorable cutoff after testing.

    Args:
        gains (tuple[PairedGain, ...]): Same-drop comparisons against zero-weight and scalar controls.
        metrics (tuple[MethodMetric, ...]): Coverage, uncertainty and hypothetical calls at all cutoffs.
        methods (tuple[MethodDefinition, ...]): Fitted or explicitly unavailable ablations.
        settings (NecessitySettings): Primary time and minimum independent-drop support fixed before fitting.

    Returns:
        str: Evidence of improvement under these conditions, or an explicit reason neural necessity remains unestablished.
    """
    if any(not method.available for method in methods):
        return "Neural necessity is not established: development contacts did not support every predeclared learned comparison."
    primary = tuple(item for item in gains if item.seconds == settings.primary_seconds)
    if len(primary) != 2 or any(item.forecast_pairs < settings.minimum_test_drops for item in primary):
        count = min((item.forecast_pairs for item in primary), default=0)
        return (
            f"Neural necessity is not established: only {count} matched independent primary-cutoff forecasts; "
            f"{settings.minimum_test_drops} were required."
        )
    if any(item.forecast_pairs != item.decision_pairs for item in primary):
        return "Neural necessity is not established: missing, inconsistent or late forecasts prevent full common-drop primary coverage."
    if all(
        item.brier_interval is not None
        and item.brier_interval[0] > 0
        and item.utility_interval is not None
        and item.utility_interval[0] > 0
        for item in primary
    ):
        return (
            "The shared contact NN improved held-out Brier score and hypothetical decision utility over both non-neural controls "
            "at the predeclared primary cutoff. This is evidence of benefit in this replay, "
            "not proof of universal necessity or live profit."
        )
    selected = tuple(item for item in metrics if item.seconds == settings.primary_seconds)
    if selected and all(item.calls == 0 for item in selected):
        return (
            "Neural necessity is not established: all methods abstained at the primary cutoff "
            "under the conditional bounds and fixed compute budget. "
            "Retained unresolved mass is a compute/uncertainty finding, not evidence that more neural weights are needed."
        )
    return (
        "Neural necessity is not established: the shared contact NN did not improve both held-out Brier score and hypothetical "
        "decision utility over both the published zero-weight solver and the one-parameter contact control."
    )
