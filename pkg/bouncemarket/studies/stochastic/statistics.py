"""
Separate whole-parent sampling variation, conditional future Monte Carlo uncertainty and model-input errors.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Literal

import numpy as np
from scipy.stats import binomtest

from bouncemarket.studies.stochastic.records import (
    CeilingScore,
    ContactScore,
    ConvergenceScore,
    Estimate,
    ExpectedScore,
    Forecast,
    InputGain,
    ParentReplay,
    PartitionScore,
    SnapshotReplay,
    StudyPlan,
)
from bouncemarket.studies.uncertainty import mean_interval

__all__ = [
    "unbiased_floor",
    "crossfit_accuracy",
    "estimate",
    "ratio_estimate",
    "conditional_mc_envelope",
    "partition_scores",
    "paired_input_gains",
    "ceiling_scores",
    "expected_scores",
    "contact_scores",
    "convergence_scores",
]


def _probability(outcomes: tuple[bool, ...]) -> float:
    """
    Validate an independent conditional-future sample before estimating its Bernoulli probability.

    Args:
        outcomes (tuple[bool, ...]): At least two independent right-side indicators from one fixed mechanical state.

    Returns:
        float: Empirical right-side probability.

    Raises:
        ValueError: If the ensemble is too small or not binary.
    """
    if len(outcomes) < 2 or any(type(value) is not bool for value in outcomes):
        raise ValueError("Use at least two independent binary futures for one fixed state")
    return sum(outcomes) / len(outcomes)


def unbiased_floor(outcomes: tuple[bool, ...]) -> float:
    """
    Estimate conditional Bernoulli variance without the finite-ensemble downward bias.

    Args:
        outcomes (tuple[bool, ...]): Independent fresh-future sides from one fixed state.

    Returns:
        float: R/(R-1) times p_hat times (1-p_hat), unclipped even when a finite estimate exceeds one quarter.
    """
    probability = _probability(outcomes)
    return len(outcomes) / (len(outcomes) - 1) * probability * (1 - probability)


def crossfit_accuracy(outcomes: tuple[bool, ...]) -> float:
    """
    Select the majority on one ensemble half and score it on the other, then exchange halves.

    Args:
        outcomes (tuple[bool, ...]): Even-length independent future ensemble.

    Returns:
        float: Symmetric held-out majority-decision score, a finite-replay diagnostic rather than an exact oracle bound.

    Raises:
        ValueError: If the ensemble cannot be split into nonempty matched halves.
    """
    _probability(outcomes)
    if len(outcomes) % 2:
        raise ValueError("Cross-fitted majority decisions require an even future count")
    middle = len(outcomes) // 2
    left, right = outcomes[:middle], outcomes[middle:]
    left_decision = sum(left) >= len(left) / 2
    right_decision = sum(right) >= len(right) / 2
    return (sum(value == left_decision for value in right) + sum(value == right_decision for value in left)) / len(outcomes)


def estimate(values: tuple[float, ...], *, seed: int, samples: int) -> Estimate:
    """
    Resample one finite score per independent parent, preserving any within-parent seed averaging.

    Args:
        values (tuple[float, ...]): One finite mean score per whole parent drop.
        seed (int): Explicit local bootstrap seed.
        samples (int): Declared bootstrap replicate count.

    Returns:
        Estimate: Point mean and pointwise whole-parent percentile interval, or unavailable without support.
    """
    interval = mean_interval(values, seed=seed, samples=samples)
    return Estimate(
        float(np.mean(values)) if values else None,
        interval.lower,
        interval.upper,
        len(values),
        "whole-parent-drop-percentile-bootstrap-95; conditional on fixed fits/retained future samples",
    )


def ratio_estimate(numerators: tuple[int, ...], denominators: tuple[int, ...], *, seed: int, samples: int) -> Estimate:
    """
    Bootstrap an eligible-pair ratio by resampling complete original parents, including zero-eligibility parents.

    Args:
        numerators (tuple[int, ...]): Flipped eligible pairs per independent parent.
        denominators (tuple[int, ...]): Eligible pairs per same parent, possibly zero.
        seed (int): Explicit local bootstrap seed.
        samples (int): Declared pointwise bootstrap replicate count.

    Returns:
        Estimate: Pooled ratio and parent-cluster interval; unsupported targets retain None rather than zero.

    Raises:
        ValueError: If counts, seed or bootstrap budget is invalid.
    """
    if (
        len(numerators) != len(denominators)
        or len(numerators) > 10000
        or any(
            type(left) is not int or type(right) is not int or not 0 <= left <= right
            for left, right in zip(numerators, denominators, strict=True)
        )
        or not 0 <= seed < 2**32
        or not 100 <= samples <= 10000
    ):
        raise ValueError("Use bounded matched parent-level success/eligibility counts and explicit bootstrap settings")
    total = sum(denominators)
    point = sum(numerators) / total if total else None
    if sum(value > 0 for value in denominators) < 2:
        return Estimate(point, None, None, len(numerators), "unavailable interval: fewer than two eligible parent drops")
    generator = np.random.default_rng(seed)
    numerator = np.asarray(numerators, dtype=np.float64)
    denominator = np.asarray(denominators, dtype=np.float64)
    ratios = []
    for start in range(0, samples, 64):
        indices = generator.integers(0, len(numerator), size=(min(64, samples - start), len(numerator)))
        selected = denominator[indices].sum(axis=1)
        available = selected > 0
        ratios.extend((numerator[indices].sum(axis=1)[available] / selected[available]).tolist())
    lower, upper = np.quantile(ratios, (0.025, 0.975))
    return Estimate(point, float(lower), float(upper), len(numerators), "whole-parent-drop-ratio-percentile-bootstrap-95")


def conditional_mc_envelope(snapshots: tuple[SnapshotReplay, ...]) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Bound the finite retained-state mean oracle metrics using simultaneous exact conditional-binomial intervals.

    Args:
        snapshots (tuple[SnapshotReplay, ...]): One independent future ensemble per fixed parent at one checkpoint.

    Returns:
        tuple[tuple[float, float], tuple[float, float]]: Accuracy-ceiling and Brier-floor MC envelopes, separate from population sampling.

    Raises:
        ValueError: If a retained ensemble contradicts the no-first-random-contact invariant or no states are supplied.
    """
    if not snapshots:
        raise ValueError("Conditional Monte Carlo envelopes require retained mechanical states")
    stochastic = sum(min(item.future_pin_contacts) > 0 for item in snapshots)
    accuracy = []
    floors = []
    for item in snapshots:
        probability = _probability(item.future_outcomes)
        if min(item.future_pin_contacts) == 0:
            # With no first random reflection, the pinned mechanical path cannot depend on any unconsumed future uniform.
            if max(item.future_pin_contacts) != 0 or probability not in {0, 1}:
                raise ValueError("A mechanically draw-free state has inconsistent future evidence")
            lower = upper = probability
        else:
            interval = binomtest(sum(item.future_outcomes), len(item.future_outcomes)).proportion_ci(
                confidence_level=1 - 0.05 / stochastic, method="exact"
            )
            lower, upper = float(interval.low), float(interval.high)
        accuracy.append((0.5 if lower <= 0.5 <= upper else max(lower, 1 - upper), max(upper, 1 - lower)))
        edges = (lower * (1 - lower), upper * (1 - upper))
        floors.append((min(edges), 0.25 if lower <= 0.5 <= upper else max(edges)))
    return (
        (float(np.mean([value[0] for value in accuracy])), float(np.mean([value[1] for value in accuracy]))),
        (float(np.mean([value[0] for value in floors])), float(np.mean([value[1] for value in floors]))),
    )


def _forecast_groups(
    forecasts: tuple[Forecast, ...], plan: StudyPlan, partition: Literal["validation", "test"]
) -> dict[tuple[str, float, str], tuple[Forecast, ...]]:
    """
    Enforce complete common whole-drop/seed ownership before any model-score aggregation.

    Args:
        forecasts (tuple[Forecast, ...]): Fixed model probabilities for one original-outcome partition.
        plan (StudyPlan): Exact declared parent, method, checkpoint and seed membership.
        partition (Literal["validation", "test"]): Explicit source cohort.

    Returns:
        dict[tuple[str, float, str], tuple[Forecast, ...]]: Method/depth/parent groups with every declared initialization exactly once.

    Raises:
        ValueError: If a probability, identity, label, cutoff or seed group is missing or duplicated.
    """
    parents = plan.validation_ids if partition == "validation" else plan.test_ids
    expected = {(method.name, depth, parent) for method in plan.methods for depth in plan.settings.checkpoints for parent in parents}
    groups: dict[tuple[str, float, str], list[Forecast]] = defaultdict(list)
    owners: dict[tuple[str, float], tuple[int, bool]] = {}
    for item in forecasts:
        if not math.isfinite(item.probability_right) or not 0 <= item.probability_right <= 1:
            raise ValueError("Fixed model forecasts must retain finite sigmoid probabilities")
        groups[item.method, item.depth, item.parent_id].append(item)
        owner = (item.parent_id, item.depth)
        observed = (item.frame, item.outcome_right)
        if owner in owners and owners[owner] != observed:
            raise ValueError("Fixed model methods do not share the same original cutoff and outcome")
        owners[owner] = observed
    if set(groups) != expected or any(
        tuple(sorted(item.seed for item in group)) != tuple(sorted(plan.settings.seeds))
        or len({item.outcome_right for item in group}) != 1
        or len({item.frame for item in group}) != 1
        for group in groups.values()
    ):
        raise ValueError("Fixed forecasts do not share the complete declared whole-drop/checkpoint/seed cohort")
    return {key: tuple(value) for key, value in groups.items()}


def partition_scores(
    forecasts: tuple[Forecast, ...], plan: StudyPlan, partition: Literal["validation", "test"]
) -> tuple[PartitionScore, ...]:
    """
    Average fixed initialization scores within each drop before estimating sampling intervals.

    Args:
        forecasts (tuple[Forecast, ...]): Complete original-outcome probabilities for one shared partition.
        plan (StudyPlan): Predeclared methods, depths, parent ownership and bootstrap controls.
        partition (Literal["validation", "test"]): Explicit evaluation cohort.

    Returns:
        tuple[PartitionScore, ...]: Model/depth scores whose independent sample count is the parent count, never seeds times frames.
    """
    groups = _forecast_groups(forecasts, plan, partition)
    parents = plan.validation_ids if partition == "validation" else plan.test_ids
    result = []
    for method in plan.methods:
        for depth in plan.settings.checkpoints:
            selected = [groups[method.name, depth, parent] for parent in parents]
            accuracy = tuple(
                float(np.mean([(item.probability_right >= 0.5) == item.outcome_right for item in group])) for group in selected
            )
            brier = tuple(float(np.mean([(item.probability_right - item.outcome_right) ** 2 for item in group])) for group in selected)
            result.append(
                PartitionScore(
                    method.name,
                    partition,
                    depth,
                    len(plan.settings.seeds),
                    estimate(accuracy, seed=plan.settings.seed, samples=plan.settings.bootstrap_samples),
                    estimate(brier, seed=plan.settings.seed, samples=plan.settings.bootstrap_samples),
                )
            )
    return tuple(result)


def paired_input_gains(forecasts: tuple[Forecast, ...], plan: StudyPlan) -> tuple[InputGain, ...]:
    """
    Compare each richer input with position on identical original test drops and fixed initialization seeds.

    Args:
        forecasts (tuple[Forecast, ...]): Complete frozen outer-test probabilities.
        plan (StudyPlan): Shared parent, seed and checkpoint declarations.

    Returns:
        tuple[InputGain, ...]: Paired parent-bootstrap accuracy and Brier gains; positive values favor the candidate.
    """
    groups = _forecast_groups(forecasts, plan, "test")
    result = []
    for method in plan.methods:
        if method.name == "position":
            continue
        for depth in plan.settings.checkpoints:
            accuracy = []
            brier = []
            for parent in plan.test_ids:
                baseline = groups["position", depth, parent]
                candidate = groups[method.name, depth, parent]
                accuracy.append(
                    float(np.mean([(item.probability_right >= 0.5) == item.outcome_right for item in candidate]))
                    - float(np.mean([(item.probability_right >= 0.5) == item.outcome_right for item in baseline]))
                )
                brier.append(
                    float(np.mean([(item.probability_right - item.outcome_right) ** 2 for item in baseline]))
                    - float(np.mean([(item.probability_right - item.outcome_right) ** 2 for item in candidate]))
                )
            result.append(
                InputGain(
                    method.name,
                    depth,
                    estimate(tuple(accuracy), seed=plan.settings.seed, samples=plan.settings.bootstrap_samples),
                    estimate(tuple(brier), seed=plan.settings.seed, samples=plan.settings.bootstrap_samples),
                )
            )
    return tuple(result)


def ceiling_scores(parents: tuple[ParentReplay, ...], plan: StudyPlan) -> tuple[CeilingScore, ...]:
    """
    Estimate checkpoint full-state limits while preserving independent sources of uncertainty.

    Args:
        parents (tuple[ParentReplay, ...]): Completed exact-state future ensembles for the declared parent subset.
        plan (StudyPlan): Frozen experiment and bootstrap settings.

    Returns:
        tuple[CeilingScore, ...]: Plugin ceiling, unbiased variance floor, cross-fit diagnostic and distinct conditional MC envelopes.
    """
    result = []
    for depth in plan.settings.checkpoints:
        selected = tuple(next(item for item in parent.snapshots if item.snapshot.depth == depth) for parent in parents)
        probabilities = tuple(_probability(item.future_outcomes) for item in selected)
        accuracy_mc, brier_mc = conditional_mc_envelope(selected)
        result.append(
            CeilingScore(
                depth,
                plan.settings.replays,
                estimate(
                    tuple(max(value, 1 - value) for value in probabilities),
                    seed=plan.settings.seed,
                    samples=plan.settings.bootstrap_samples,
                ),
                estimate(
                    tuple(unbiased_floor(item.future_outcomes) for item in selected),
                    seed=plan.settings.seed,
                    samples=plan.settings.bootstrap_samples,
                ),
                estimate(
                    tuple(crossfit_accuracy(item.future_outcomes) for item in selected),
                    seed=plan.settings.seed,
                    samples=plan.settings.bootstrap_samples,
                ),
                accuracy_mc,
                brier_mc,
            )
        )
    return tuple(result)


def expected_scores(parents: tuple[ParentReplay, ...], forecasts: tuple[Forecast, ...], plan: StudyPlan) -> tuple[ExpectedScore, ...]:
    """
    Score observed-input models against the same independent future ensembles used by the mechanical oracle.

    Args:
        parents (tuple[ParentReplay, ...]): Exact test-parent snapshots and fresh future sides.
        forecasts (tuple[Forecast, ...]): Frozen original-test probabilities, observed before every original future.
        plan (StudyPlan): Complete common input/model and bootstrap declarations.

    Returns:
        tuple[ExpectedScore, ...]: Fresh-future expected accuracy/Brier and unbiased excess Brier, averaged over fixed seeds per parent.

    Raises:
        ValueError: If a mechanical snapshot and model forecast do not use the same observed cutoff.
    """
    groups = _forecast_groups(forecasts, plan, "test")
    result = []
    for method in plan.methods:
        for depth in plan.settings.checkpoints:
            accuracy = []
            brier = []
            excess = []
            for parent in parents:
                snapshot = next(item for item in parent.snapshots if item.snapshot.depth == depth)
                predicted = groups[method.name, depth, parent.parent_id]
                if any(
                    item.frame != snapshot.snapshot.frame or item.outcome_right != snapshot.snapshot.outcome_right for item in predicted
                ):
                    raise ValueError("Mechanical and model comparisons do not share the same original observed cutoff")
                probability = _probability(snapshot.future_outcomes)
                accuracy.append(float(np.mean([probability if item.probability_right >= 0.5 else 1 - probability for item in predicted])))
                loss = float(np.mean([item.probability_right**2 + (1 - 2 * item.probability_right) * probability for item in predicted]))
                brier.append(loss)
                excess.append(loss - unbiased_floor(snapshot.future_outcomes))
            result.append(
                ExpectedScore(
                    method.name,
                    depth,
                    estimate(tuple(accuracy), seed=plan.settings.seed, samples=plan.settings.bootstrap_samples),
                    estimate(tuple(brier), seed=plan.settings.seed, samples=plan.settings.bootstrap_samples),
                    estimate(tuple(excess), seed=plan.settings.seed, samples=plan.settings.bootstrap_samples),
                )
            )
    return tuple(result)


def contact_scores(parents: tuple[ParentReplay, ...], plan: StudyPlan) -> tuple[ContactScore, ...]:
    """
    Measure changed-draw landing sensitivity without treating contacts or sibling futures as independent drops.

    Args:
        parents (tuple[ParentReplay, ...]): Complete parent-level contact interventions.
        plan (StudyPlan): Frozen checkpoint, target and bootstrap budgets.

    Returns:
        tuple[ContactScore, ...]: Eligible-pair flip ratios and later physical-pin matching, with missing target support explicit.
    """
    result = []
    for depth in plan.settings.checkpoints:
        for contact in (1, 2, 3):
            groups = [
                tuple(
                    pair
                    for item in parent.snapshots
                    if item.snapshot.depth == depth
                    for pair in item.contact_pairs
                    if pair.contact == contact
                )
                for parent in parents
            ]
            eligible = tuple(sum(pair.eligible for pair in group) for group in groups)
            flipped = tuple(sum(pair.eligible and pair.base_right != pair.perturbed_right for pair in group) for group in groups)
            compared = sum(pair.compared_later_contacts for group in groups for pair in group if pair.eligible)
            matched = sum(pair.matched_later_pins for group in groups for pair in group if pair.eligible)
            result.append(
                ContactScore(
                    depth,
                    contact,
                    sum(eligible),
                    len(parents) * plan.settings.contact_pairs,
                    sum(value > 0 for value in eligible),
                    sum(flipped),
                    ratio_estimate(flipped, eligible, seed=plan.settings.seed, samples=plan.settings.bootstrap_samples),
                    matched / compared if compared else None,
                )
            )
    return tuple(result)


def convergence_scores(parents: tuple[ParentReplay, ...], plan: StudyPlan) -> tuple[ConvergenceScore, ...]:
    """
    Reuse stored future prefixes to display finite-ensemble bias and convergence without new simulations.

    Args:
        parents (tuple[ParentReplay, ...]): Exact retained future sequences in their original order.
        plan (StudyPlan): Predeclared maximum future budget and checkpoints.

    Returns:
        tuple[ConvergenceScore, ...]: Plugin, cross-fitted and unbiased-variance diagnostics at powers of two and the full budget.
    """
    budgets = sorted({2**power for power in range(2, 13) if 2**power <= plan.settings.replays} | {plan.settings.replays})
    result = []
    for depth in plan.settings.checkpoints:
        for budget in budgets:
            ensembles = tuple(
                next(item for item in parent.snapshots if item.snapshot.depth == depth).future_outcomes[:budget] for parent in parents
            )
            probabilities = tuple(_probability(item) for item in ensembles)
            result.append(
                ConvergenceScore(
                    depth,
                    budget,
                    estimate(
                        tuple(max(value, 1 - value) for value in probabilities),
                        seed=plan.settings.seed,
                        samples=plan.settings.bootstrap_samples,
                    ),
                    estimate(
                        tuple(crossfit_accuracy(item) for item in ensembles),
                        seed=plan.settings.seed,
                        samples=plan.settings.bootstrap_samples,
                    ),
                    estimate(
                        tuple(unbiased_floor(item) for item in ensembles), seed=plan.settings.seed, samples=plan.settings.bootstrap_samples
                    ),
                )
            )
    return tuple(result)
