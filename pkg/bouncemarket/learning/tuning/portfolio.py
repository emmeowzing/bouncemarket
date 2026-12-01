"""
Replay hard purchase predicates and compute whole-bankroll growth with explicit downside and drawdown penalties.
"""

from __future__ import annotations

import math

from bouncemarket.game.purchase import choose_purchase, spending_target_pending
from bouncemarket.learning.tuning.records import (
    ObjectiveSettings,
    PaperState,
    PaperStep,
    PolicyParameters,
    PortfolioScore,
    QuoteRound,
    ReplayPath,
)

__all__ = ["advance", "score_path", "replay"]


def advance(
    observation: QuoteRound,
    parameters: PolicyParameters,
    state: PaperState,
    objective: ObjectiveSettings,
    *,
    shares_per_round: int,
    max_shares: int,
    max_points: float,
    min_points_per_round: float = 0.0,
    active: bool = True,
) -> tuple[PaperStep, PaperState]:
    """
    Commit hypothetical entries before reading settlement, sharing actual buyer qualification and reservation rules.

    Args:
        observation (QuoteRound): Causal announcements plus later independent settlement.
        parameters (PolicyParameters): Controls fixed before the first quote.
        state (PaperState): Earlier capital, reservations and completion-time cooldown.
        objective (ObjectiveSettings): Explicit hypothetical cost and latency stress.
        shares_per_round (int): Fixed user attempt cap per drop.
        max_shares (int): Fixed run-wide attempt cap.
        max_points (float): Fixed cumulative worst-case one-point reservation budget.
        min_points_per_round (float): Fixed spending target before probability and edge filters resume.
        active (bool): False for the explicit all-cash benchmark.

    Returns:
        tuple[PaperStep, PaperState]: One settled shadow step and new owned state; input records remain unchanged.

    Raises:
        ValueError: If authorization or portfolio state is invalid.
    """
    if (
        type(max_shares) is not int
        or max_shares < 1
        or not math.isfinite(max_points)
        or max_points < 1
        or not math.isfinite(state.cash)
        or state.cash < 0
        or not math.isfinite(state.peak)
        or state.peak < state.cash
        or state.peak <= 0
        or type(state.reserved) is not int
        or state.reserved < 0
        or state.last_finished is not None
        and not math.isfinite(state.last_finished)
    ):
        raise ValueError("Shadow portfolios require finite capital and unchanged explicit share/point authorization")
    policy = parameters.purchase_policy(shares_per_round, min_points_per_round=min_points_per_round)
    cash, reserved, last_finished = state.cash, state.reserved, state.last_finished
    purchases: list[tuple[bool, float]] = []
    last_frame = -1
    for quote in observation.quotes:
        if (
            not active
            or state.ruined
            or not quote.betting_open
            or quote.left_cost is None
            or quote.right_cost is None
            or len(purchases) >= shares_per_round
            or quote.frame <= last_frame
            or reserved >= max_shares
            or reserved + 1 > max_points
        ):
            continue
        if last_finished is not None and quote.seconds < last_finished + parameters.bet_interval:
            continue
        choice = choose_purchase(
            quote.left_probability,
            quote.right_probability,
            quote.left_cost,
            quote.right_cost,
            policy,
            parameters.min_edge,
            cash,
            force_minimum=spending_target_pending(math.fsum(cost for _, cost in purchases), min_points_per_round),
        )
        if choice is None:
            continue
        stressed = min(1.0, choice.cost + objective.cost_reserve)
        if stressed > cash:
            continue

        # Fresh-frame, cash and authorization checks precede every entry; no payout is borrowed before settlement.
        purchases.append((choice.side == "right", stressed))
        cash -= stressed
        reserved += 1
        last_frame = quote.frame
        last_finished = quote.seconds + objective.completion_delay
    spent = math.fsum(cost for _, cost in purchases)

    # Settlement is deliberately inaccessible to all predicates above this boundary.
    payout = sum(right == observation.outcome_right for right, _ in purchases)
    net = payout - spent
    settled = max(0.0, state.cash + net)
    peak = max(state.peak, settled)
    updated = PaperState(settled, peak, reserved, last_finished, state.ruined or settled <= 0)
    step = PaperStep(
        observation.round_id,
        parameters,
        len(purchases),
        spent,
        payout,
        net,
        settled,
        (peak - settled) / peak,
        net / state.cash if state.cash > 0 else 0.0,
    )
    return step, updated


def score_path(steps: tuple[PaperStep, ...], objective: ObjectiveSettings, *, min_points_per_round: float = 0.0) -> PortfolioScore:
    """
    Score every independent drop, including abstentions, without dividing utility by spent points.

    Args:
        steps (tuple[PaperStep, ...]): Chronological complete shadow path starting at the declared capital.
        objective (ObjectiveSettings): Dimensionless investor penalty weights.
        min_points_per_round (float): Fixed nonnegative per-drop spending target.

    Returns:
        PortfolioScore: Exact economic loss, both ROI denominators and explicit undefined growth after ruin.

    Raises:
        ValueError: If ownership, chronology or numerical capital consistency is invalid.
    """
    if (
        not steps
        or len({step.round_id for step in steps}) != len(steps)
        or not math.isfinite(min_points_per_round)
        or min_points_per_round < 0
    ):
        raise ValueError("Investor utility requires at least one unique independent drop, including abstentions")
    previous = objective.initial_points
    peak = objective.initial_points
    for step in steps:
        peak = max(peak, step.cash)
        if (
            any(not math.isfinite(value) for value in (step.spent, step.net, step.cash, step.drawdown, step.return_fraction))
            or step.cash < 0
            or step.spent < 0
            or not 0 <= step.drawdown <= 1
            or not math.isclose(step.cash, previous + step.net, abs_tol=1e-10)
            or type(step.trades) is not int
            or step.trades < 0
            or type(step.payout) is not int
            or not 0 <= step.payout <= step.trades
            or not math.isclose(step.net, step.payout - step.spent, abs_tol=1e-10)
            or not math.isclose(step.return_fraction, step.net / previous if previous > 0 else 0.0, abs_tol=1e-12)
            or not math.isclose(step.drawdown, (peak - step.cash) / peak, abs_tol=1e-12)
        ):
            raise ValueError("Shadow capital must agree with the complete chronological cash path")
        previous = step.cash
    ruined = any(step.cash <= 0 for step in steps)
    log_growth = math.fsum(math.log1p(step.return_fraction) for step in steps) / len(steps) if not ruined else None
    downside = math.fsum(min(0.0, step.return_fraction) ** 2 for step in steps) / len(steps)
    drawdown = max(step.drawdown for step in steps)
    loss = -log_growth + objective.drawdown_weight * drawdown**2 + objective.downside_weight * downside if log_growth is not None else None
    spent = math.fsum(step.spent for step in steps)
    net = math.fsum(step.net for step in steps)
    return PortfolioScore(
        len(steps),
        sum(step.trades for step in steps),
        spent,
        net,
        net / objective.initial_points,
        net / spent if spent > 0 else None,
        log_growth,
        drawdown,
        downside,
        loss,
        ruined,
        math.fsum(min_points_per_round - step.spent for step in steps if spending_target_pending(step.spent, min_points_per_round)),
    )


def replay(
    observations: tuple[QuoteRound, ...],
    parameters: PolicyParameters,
    objective: ObjectiveSettings,
    *,
    shares_per_round: int,
    max_shares: int,
    max_points: float,
    min_points_per_round: float = 0.0,
    active: bool = True,
) -> ReplayPath:
    """
    Evaluate one fixed policy over ordered independent drops with a persistent run budget and cooldown.

    Args:
        observations (tuple[QuoteRound, ...]): One capture's chronological complete independent drops.
        parameters (PolicyParameters): Fixed strategy.
        objective (ObjectiveSettings): Allocated shadow capital and cost assumptions.
        shares_per_round (int): Fixed per-drop attempt limit.
        max_shares (int): Fixed cumulative run share limit.
        max_points (float): Fixed cumulative worst-case reservation limit.
        min_points_per_round (float): Fixed per-drop spending target shared with the buyer.
        active (bool): False for the all-cash benchmark.

    Returns:
        ReplayPath: Every per-drop result, final state and investor objective.

    Raises:
        ValueError: If source identity, motion independence or cross-drop receipt chronology is invalid.
    """
    if (
        not observations
        or len({item.round_id for item in observations}) != len(observations)
        or len({item.motion_sha256 for item in observations}) != len(observations)
        or any(right.quotes[0].seconds < left.quotes[-1].seconds for left, right in zip(observations, observations[1:], strict=False))
    ):
        raise ValueError("Replay requires unique chronological whole drops from one receipt-clock epoch")
    state = PaperState(objective.initial_points, objective.initial_points)
    steps = []
    for observation in observations:
        step, state = advance(
            observation,
            parameters,
            state,
            objective,
            shares_per_round=shares_per_round,
            max_shares=max_shares,
            max_points=max_points,
            min_points_per_round=min_points_per_round,
            active=active,
        )
        steps.append(step)
    return ReplayPath(score_path(tuple(steps), objective, min_points_per_round=min_points_per_round), tuple(steps), state)
