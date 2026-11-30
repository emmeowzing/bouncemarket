"""
Compute calibration-only frequency screens and one-share paper policies with explicit whole-drop risk ownership.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean
from typing import Literal

from scipy.stats import binomtest

from bouncemarket.studies.necessity.statistics import paired_interval
from bouncemarket.studies.opportunity.records import (
    CalibrationBin,
    Entry,
    OpportunitySettings,
    PolicyResult,
    PolicySpec,
    PriorityCell,
    WealthStep,
)

__all__ = ["calibrate", "group_index", "policy_grid", "screen", "evaluate_policy", "select_policy", "qualify", "priorities"]


def group_index(entry: Entry, scope: str, settings: OpportunitySettings, width: float, height: float) -> int:
    """
    Locate a declared stratum using only the current prediction and observed position.

    Args:
        entry (Entry): Eligible causal entry.
        scope (str): Probability or coarse spatial grouping.
        settings (OpportunitySettings): Declared bin geometry.
        width (float): Actual canonical board width.
        height (float): Actual canonical board height.

    Returns:
        int: Stable zero-based stratum index.

    Raises:
        ValueError: If the requested grouping or entry has no valid observed state.
    """
    if (
        entry.probability_right is None
        or entry.x is None
        or entry.y is None
        or not math.isfinite(width)
        or not math.isfinite(height)
        or min(width, height) <= 0
    ):
        raise ValueError("Calibration grouping requires an observed position, finite geometry and a fixed NN probability")
    if scope == "probability":
        return min(settings.probability_bins - 1, int(entry.probability_right * settings.probability_bins))
    if scope != "spatial":
        raise ValueError("Unknown opportunity calibration scope")
    column = min(settings.spatial_columns - 1, max(0, int(entry.x / width * settings.spatial_columns)))
    row = min(settings.spatial_rows - 1, max(0, int(entry.y / height * settings.spatial_rows)))
    return row * settings.spatial_columns + column


def calibrate(entries: tuple[Entry, ...], settings: OpportunitySettings, width: float, height: float) -> tuple[CalibrationBin, ...]:
    """
    Estimate fixed-entry cohort frequencies with pointwise and declared-family exact binomial intervals.

    Args:
        entries (tuple[Entry, ...]): Calibration-owned entries, one per independent drop and nominal cutoff.
        settings (OpportunitySettings): Fixed strata and confidence contract.
        width (float): Board width.
        height (float): Board height.

    Returns:
        tuple[CalibrationBin, ...]: Every declared stratum, including explicitly empty intervals spanning zero through one.

    Raises:
        ValueError: If ownership, duplicate independent units or entry cutoffs are invalid.
    """
    if any(entry.phase != "calibration" or entry.seconds not in settings.times for entry in entries) or len(
        {(entry.round_id, entry.seconds) for entry in entries}
    ) != len(entries):
        raise ValueError("Frequency calibration requires unique calibration-only drops at declared entry times")
    family = len(settings.times) * (settings.probability_bins + settings.spatial_columns * settings.spatial_rows)
    groups: dict[tuple[float, str, int], list[Entry]] = defaultdict(list)
    for entry in entries:
        if entry.eligible:
            for scope in ("probability", "spatial"):
                groups[entry.seconds, scope, group_index(entry, scope, settings, width, height)].append(entry)
    result = []
    for seconds in settings.times:
        for scope, size in (("probability", settings.probability_bins), ("spatial", settings.spatial_columns * settings.spatial_rows)):
            for index in range(size):
                selected = groups[seconds, scope, index]
                wins = sum(entry.outcome_right for entry in selected)
                lower, upper, simultaneous_lower, simultaneous_upper = 0.0, 1.0, 0.0, 1.0
                if selected:
                    trial = binomtest(wins, len(selected))
                    pointwise = trial.proportion_ci(confidence_level=settings.confidence, method="exact")
                    simultaneous = trial.proportion_ci(confidence_level=1 - (1 - settings.confidence) / family, method="exact")
                    lower, upper = float(pointwise.low), float(pointwise.high)
                    simultaneous_lower, simultaneous_upper = float(simultaneous.low), float(simultaneous.high)
                result.append(
                    CalibrationBin(
                        f"{seconds:g}:{scope}:{index}",
                        seconds,
                        scope,
                        index,
                        len(selected),
                        wins,
                        fmean(entry.probability_right for entry in selected if entry.probability_right is not None) if selected else None,
                        wins / len(selected) if selected else None,
                        lower,
                        upper,
                        simultaneous_lower,
                        simultaneous_upper,
                    )
                )
    return tuple(result)


def policy_grid(settings: OpportunitySettings) -> tuple[PolicySpec, ...]:
    """
    Build the complete fixed screening grid without consulting outcomes.

    Args:
        settings (OpportunitySettings): Declared execution reserves and loss caps.

    Returns:
        tuple[PolicySpec, ...]: Stable scope/confidence/margin/exposure Cartesian product.
    """
    return tuple(
        PolicySpec(f"{scope}-{confidence}-m{margin:g}-f{fraction:g}", scope, confidence, margin, fraction)
        for scope in ("probability", "spatial")
        for confidence in ("pointwise", "simultaneous")
        for margin in settings.margins
        for fraction in settings.exposure_fractions
    )


def screen(
    entry: Entry,
    policy: PolicySpec,
    calibration: tuple[CalibrationBin, ...],
    settings: OpportunitySettings,
    width: float,
    height: float,
) -> tuple[float, float, CalibrationBin | None] | None:
    """
    Require both the NN coordinate screen and the selected cohort-frequency screen, without claiming a per-frame confidence bound.

    Args:
        entry (Entry): Current causal announcement, including separately labeled numerical sensitivity.
        policy (PolicySpec): Frozen raw or empirical-screen rule.
        calibration (tuple[CalibrationBin, ...]): Calibration-only estimates.
        settings (OpportunitySettings): Minimum independent support.
        width (float): Board width.
        height (float): Board height.

    Returns:
        tuple[float, float, CalibrationBin | None] | None: Left/right screening probabilities and their cohort, or explicit abstention.

    Raises:
        ValueError: If policy choices or eligible numerical fields are malformed.
    """
    if (
        policy.scope not in {"raw", "probability", "spatial"}
        or policy.confidence not in {"pointwise", "simultaneous"}
        or not math.isfinite(policy.margin)
        or not 0 <= policy.margin <= 0.25
        or not math.isfinite(policy.exposure_fraction)
        or not 0 < policy.exposure_fraction <= 1
    ):
        raise ValueError("Unknown opportunity policy or invalid quoted-loss control")
    if not entry.eligible:
        return None
    if (
        entry.probability_right is None
        or entry.rounding_lower is None
        or entry.rounding_upper is None
        or not 0 <= entry.rounding_lower <= entry.probability_right <= entry.rounding_upper <= 1
    ):
        raise ValueError("Eligible opportunity entries require ordered finite NN outputs")
    if policy.scope == "raw":
        return 1 - entry.probability_right, entry.probability_right, None
    index = group_index(entry, policy.scope, settings, width, height)
    cohort = next(
        (item for item in calibration if item.seconds == entry.seconds and item.scope == policy.scope and item.index == index), None
    )
    if cohort is None or cohort.drops < settings.minimum_support:
        return None
    lower, upper = (
        (cohort.lower, cohort.upper) if policy.confidence == "pointwise" else (cohort.simultaneous_lower, cohort.simultaneous_upper)
    )
    return min(1 - entry.rounding_upper, 1 - upper), min(entry.rounding_lower, lower), cohort


def evaluate_policy(
    entries: tuple[Entry, ...],
    policy: PolicySpec,
    calibration: tuple[CalibrationBin, ...],
    settings: OpportunitySettings,
    width: float,
    height: float,
) -> PolicyResult:
    """
    Paper-buy at most one share per independent drop using current cash, causal quotes and no outcome-dependent decisions.

    Args:
        entries (tuple[Entry, ...]): One phase and fixed-entry scenario, in actual whole-drop capture order.
        policy (PolicySpec): Frozen screening and cash-exposure rule.
        calibration (tuple[CalibrationBin, ...]): Frozen calibration cohort.
        settings (OpportunitySettings): Initial paper cash and existing edge threshold.
        width (float): Board width.
        height (float): Board height.

    Returns:
        PolicyResult: Full quoted-price path; the execution reserve affects eligibility, not the observed quote charged.

    Raises:
        ValueError: If the path is empty, duplicates a drop or mixes phases/cutoffs.
    """
    if (
        not entries
        or len({item.round_id for item in entries}) != len(entries)
        or len({(item.phase, item.seconds) for item in entries}) != 1
    ):
        raise ValueError("Paper paths need unique whole drops from one phase and one entry scenario")
    cash = peak = settings.initial_points
    spent = 0.0
    insolvent = False
    steps = []
    for entry in entries:
        scores = screen(entry, policy, calibration, settings, width, height)
        choices = []
        if scores is not None:
            left, right, _ = scores
            for side, probability, quote in (("left", left, entry.left_cost), ("right", right, entry.right_cost)):
                if quote is None or not math.isfinite(quote) or not 0 <= quote <= 1:
                    raise ValueError("Eligible paper purchases require finite executable one-share quotes")
                edge = probability - quote - policy.margin
                if (
                    edge >= settings.minimum_edge
                    and quote + policy.margin <= cash * policy.exposure_fraction
                    and quote + policy.margin <= cash
                ):
                    choices.append((edge, side, quote))
        side_selected: Literal["left", "right"] | None = None
        cost = edge_selected = won = None
        net = 0.0
        if choices:
            # Matching the existing buyer, an exact edge tie chooses right. All filtering precedes settlement access.
            edge_selected, selected, cost = max(choices)
            side_selected = "right" if selected == "right" else "left"
            won = entry.outcome_right == (side_selected == "right")
            net = int(won) - cost
            cash += net
            spent += cost
        peak = max(peak, cash)
        insolvent = insolvent or cash <= 0
        steps.append(WealthStep(entry.round_id, entry.frame, side_selected, cost, edge_selected, net, won, cash, (peak - cash) / peak))
    trades = sum(item.side is not None for item in steps)
    net_total = math.fsum(item.net_points for item in steps)
    return PolicyResult(
        entries[0].phase,
        entries[0].seconds,
        policy,
        len(entries),
        sum(item.eligible for item in entries),
        trades,
        sum(item.won is True for item in steps),
        spent,
        net_total,
        net_total / len(entries),
        net_total / trades if trades else None,
        cash,
        math.log(cash / settings.initial_points) if not insolvent else None,
        max(item.drawdown for item in steps),
        tuple(steps),
    )


def select_policy(results: tuple[PolicyResult, ...], settings: OpportunitySettings) -> tuple[PolicySpec, bool]:
    """
    Select only on the declared development cohort, preserving an explicit failed-selection status when support is insufficient.

    Args:
        results (tuple[PolicyResult, ...]): Complete primary-entry selection grid.
        settings (OpportunitySettings): Minimum trade support and observed drawdown constraint.

    Returns:
        tuple[PolicySpec, bool]: Frozen choice and whether selection qualification passed.

    Raises:
        ValueError: If the grid is incomplete or includes confirmation outcomes.
    """
    if (
        {item.policy for item in results} != set(policy_grid(settings))
        or len(results) != len(policy_grid(settings))
        or any(item.phase != "selection" or item.seconds != settings.primary_seconds for item in results)
    ):
        raise ValueError("Select from the complete declared primary-entry policy grid only")
    eligible = tuple(
        item
        for item in results
        if (
            item.trades >= settings.minimum_trades
            and item.maximum_drawdown <= settings.selection_drawdown_limit
            and item.log_growth is not None
        )
    )
    candidates = eligible or results
    selected = min(
        candidates,
        key=lambda item: (
            -(item.log_growth if item.log_growth is not None else -math.inf),
            item.maximum_drawdown,
            -item.trades,
            item.policy.key,
        ),
    )
    return selected.policy, bool(eligible)


def qualify(
    candidate: PolicyResult,
    current: PolicyResult,
    selection_eligible: bool,
    settings: OpportunitySettings,
) -> tuple[float, tuple[float, float] | None, tuple[float, float], tuple[str, ...]]:
    """
    Compare matched independent confirmation drops without retuning a selected policy.

    Args:
        candidate (PolicyResult): Frozen candidate's actual quoted-price paper path.
        current (PolicyResult): Current raw-NN control on the same ordered drops.
        selection_eligible (bool): Original selection support/drawdown result.
        settings (OpportunitySettings): Predeclared confirmation and bootstrap requirements.

    Returns:
        tuple[float, tuple[float, float] | None, tuple[float, float], tuple[str, ...]]: Mean gain, descriptive bootstrap,
            bounded adaptive-path interval and every unmet gate.

    Raises:
        ValueError: If paths are unmatched or are not the primary confirmation scenario.
    """
    if (
        candidate.phase != "confirmation"
        or current.phase != "confirmation"
        or candidate.seconds != settings.primary_seconds
        or current.seconds != settings.primary_seconds
        or tuple(item.round_id for item in candidate.steps) != tuple(item.round_id for item in current.steps)
    ):
        raise ValueError("Qualification requires matched independent primary confirmation paths")
    differences = tuple(left.net_points - right.net_points for left, right in zip(candidate.steps, current.steps, strict=True))
    gain = fmean(differences)
    interval = paired_interval(differences, seed=settings.seed, samples=settings.bootstrap_samples)
    # One-share net lies in [-1, 1], so paired gain lies in [-2, 2]. This fixed, primary-only look uses a
    # Hoeffding-Azuma interval for the average conditional expected gain, allowing cash-based adaptive abstention.
    radius = 4 * math.sqrt(math.log(2 / (1 - settings.confidence)) / (2 * len(differences)))
    bounded = (max(-2.0, gain - radius), min(2.0, gain + radius))
    reasons = []
    if not selection_eligible:
        reasons.append("Selection had insufficient trades or exceeded its observed drawdown limit")
    if min(candidate.eligible, current.eligible) < settings.minimum_confirmation:
        reasons.append("Too few independent actually open confirmation entries")
    if candidate.trades < settings.minimum_trades:
        reasons.append("Too few independent confirmation trades")
    if interval is None or interval[0] <= 0:
        reasons.append("No positive paired 95-percent quoted-profit gain over the current NN rule")
    if bounded[0] <= 0:
        reasons.append("The bounded adaptive-path gain interval does not establish positive conditional expected improvement")
    if candidate.maximum_drawdown > current.maximum_drawdown + 1e-12:
        reasons.append("Observed confirmation drawdown exceeds the current NN rule")
    if candidate.maximum_drawdown > settings.selection_drawdown_limit:
        reasons.append("Observed confirmation drawdown exceeds the declared limit")
    return gain, interval, bounded, tuple(reasons)


def priorities(
    entries: tuple[Entry, ...],
    policy: PolicySpec,
    calibration: tuple[CalibrationBin, ...],
    settings: OpportunitySettings,
    width: float,
    height: float,
) -> tuple[PriorityCell, ...]:
    """
    Rank calibration-only price/interval crossings while preserving unsupported cells as missing rather than zero priority.

    Args:
        entries (tuple[Entry, ...]): Calibration-owned primary entries only.
        policy (PolicySpec): Frozen chosen screening configuration.
        calibration (tuple[CalibrationBin, ...]): Calibration-only frequency limits.
        settings (OpportunitySettings): Fine map and support settings.
        width (float): Board width.
        height (float): Board height.

    Returns:
        tuple[PriorityCell, ...]: Every map cell with separate raw edge, numerical sensitivity and empirical-frequency uncertainty.

    Raises:
        ValueError: If targeting would consult another phase or an undeclared cutoff.
    """
    if any(item.phase != "calibration" or item.seconds != settings.primary_seconds for item in entries):
        raise ValueError("Advisory targeting weights may use primary-entry calibration data only")
    groups: dict[tuple[int, int], list[Entry]] = defaultdict(list)
    for entry in entries:
        if entry.eligible and entry.x is not None and entry.y is not None:
            column = min(settings.map_columns - 1, max(0, int(entry.x / width * settings.map_columns)))
            row = min(settings.map_rows - 1, max(0, int(entry.y / height * settings.map_rows)))
            groups[column, row].append(entry)
    result = []
    for row in range(settings.map_rows):
        for column in range(settings.map_columns):
            selected = groups[column, row]
            raw, screened, widths, rounding, crossings = [], [], [], [], []
            for entry in selected:
                if entry.probability_right is None or entry.left_cost is None or entry.right_cost is None:
                    raise ValueError("Targeting requires observed NN probabilities and executable costs")
                raw.append(max(1 - entry.probability_right - entry.left_cost, entry.probability_right - entry.right_cost))
                values = screen(entry, policy, calibration, settings, width, height)
                if values is None:
                    continue
                left, right, cohort = values
                if cohort is None:
                    continue
                if entry.rounding_lower is None or entry.rounding_upper is None:
                    raise ValueError("Targeting requires explicit coordinate sensitivity")
                lo, hi = (
                    (cohort.lower, cohort.upper)
                    if policy.confidence == "pointwise"
                    else (cohort.simultaneous_lower, cohort.simultaneous_upper)
                )
                screened.append(max(left - entry.left_cost - policy.margin, right - entry.right_cost - policy.margin))
                widths.append(hi - lo)
                rounding.append(entry.rounding_upper - entry.rounding_lower)
                crossing = max(
                    max(0.0, min(entry.right_cost + policy.margin - lo, hi - entry.right_cost - policy.margin)),
                    max(0.0, min(entry.left_cost + policy.margin - (1 - hi), 1 - lo - entry.left_cost - policy.margin)),
                )
                crossings.append(crossing)
            result.append(
                PriorityCell(
                    column,
                    row,
                    len(selected),
                    len(screened),
                    fmean(raw) if raw else None,
                    fmean(screened) if screened else None,
                    fmean(widths) if widths else None,
                    fmean(rounding) if rounding else None,
                    math.fsum(crossings) / len(entries) if crossings and entries else None,
                    "Supported cohort screen; targeting score is a heuristic, not expected information value"
                    if screened
                    else "More independent calibration data required; no numeric targeting weight assigned",
                )
            )
    return tuple(result)
