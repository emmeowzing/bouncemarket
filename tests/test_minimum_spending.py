"""
Verify forced per-drop spending against exact synthetic charges, hard limits and quote-only replay.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from io import StringIO
from typing import Literal

import pytest
from attrs import evolve
from bouncemarket.exceptions import GameError, OrderError
from bouncemarket.game import automation
from bouncemarket.game.account import AccountState, ShareHoldings
from bouncemarket.game.automation import AutomaticBuyer
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.game.purchase import PurchasePolicy, choose_purchase
from bouncemarket.learning.tuning.portfolio import replay
from bouncemarket.learning.tuning.records import ObjectiveSettings, PolicyParameters
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.trajectories.records import Trajectory

from tests.support import analytic_round, tuning_round

_CONFIG = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
_OPEN = GameState(True, True, MarketPrices(0.05, 0.95), costs=MarketPrices(0.05, 0.95))


def _buyer(
    policy: PurchasePolicy, stream: StringIO, *, dry_run: bool = False, max_orders: int = 100, max_points: float = 100
) -> AutomaticBuyer:
    """
    Supply a fixed forecast that cannot pass the deliberately strict normal gates.

    Args:
        policy (PurchasePolicy): Explicit synthetic purchase controls.
        stream (StringIO): Caller-owned numerical evidence sink.
        dry_run (bool): Whether orders remain hypothetical.
        max_orders (int): Fixed global attempt cap.
        max_points (float): Fixed global worst-case point reservation cap.

    Returns:
        AutomaticBuyer: Isolated buyer without an actual game connection.
    """
    method = ForecastMethod("fixed", lambda item, frame: ForecastValue(0.94), (), (), "synthetic", "fixed", "Fixed")
    return AutomaticBuyer(_CONFIG, method, max_orders, max_points, minimum_edge=0.99, policy=policy, stream=stream, dry_run=dry_run)


def _prefix(round_id: str) -> Trajectory:
    """
    Remove settlement from an independent synthetic prefix.

    Args:
        round_id (str): Explicit synthetic drop identity.

    Returns:
        Trajectory: Unsettled motion for the controlled predictor.
    """
    return evolve(analytic_round(round_id), complete=False, result_added=False, outcome=None, incomplete_reason="Synthetic prefix")


def test_minimum_uses_reconciled_charges_and_resets_for_each_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Buy toward actual spending on each drop and restore normal gates after the exact target is met.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic acknowledged order responses without network access.

    Returns:
        None: Two 0.95 quotes require two real charges totaling 0.8, independently for each drop.
    """
    stream = StringIO()
    buyer = _buyer(PurchasePolicy(shares_per_round=5, min_win_probability=0.999, min_points_per_round=0.8), stream)
    responses = iter(
        (
            AccountState(9.7, ShareHoldings(0, 1), 0.3, 0),
            AccountState(9.2, ShareHoldings(0, 2), 0.8, 0),
            AccountState(8.9, ShareHoldings(0, 1), 0.3, 0),
            AccountState(8.4, ShareHoldings(0, 2), 0.8, 0),
        )
    )
    calls: list[str] = []

    def buy(config: PlayerConfig, side: Literal["left", "right"], *, account_metrics: bool = False) -> AccountState:
        """
        Return one exact independent numerical acceptance.

        Args:
            config (PlayerConfig): Synthetic selected account.
            side (Literal["left", "right"]): Most likely side, even with negative quoted edge.
            account_metrics (bool): Required execution-attribution projection.

        Returns:
            AccountState: Next synthetic acknowledged account state.
        """
        assert config is _CONFIG and side == "right" and account_metrics
        calls.append(side)
        return next(responses)

    monkeypatch.setattr(automation, "buy_share", buy)
    for index, identity in enumerate(("first", "second")):
        buyer.observe_account(AccountState(10 - index * 0.8, ShareHoldings(0, 0), 0, 0))
        for frame in (10, 11, 12):
            buyer.observe(_prefix(identity), frame, _OPEN)
        assert len(calls) == 2 * (index + 1)
        buyer.settle(analytic_round(identity))
        buyer.settle(analytic_round(identity))
    records = [json.loads(line) for line in stream.getvalue().splitlines()]
    attempts = [row for row in records if row["event"] == "order_attempt"]
    assert all(row["forced_minimum"] and row["modeled_win_probability"] == 0.94 for row in attempts)
    assert [row["round_spent_points_before"] for row in attempts] == pytest.approx([0, 0.3, 0, 0.3])
    results = [row for row in records if row["event"] == "minimum_spending_result"]
    assert len(results) == 2 and all(row["met"] is True and row["spent_points"] == pytest.approx(0.8) for row in results)


@pytest.mark.parametrize("target", [-1.0, float("nan"), float("inf"), 2.1])
def test_minimum_rejects_invalid_or_impossible_attempt_targets(target: float) -> None:
    """
    Reject invalid targets before any account or transport operation.

    Args:
        target (float): Invalid target or one exceeding the two-share maximum possible outlay.

    Returns:
        None: The fixed policy rejects the unsupported domain.
    """
    with pytest.raises(ValueError, match="--min-points-per-round"):
        PurchasePolicy(shares_per_round=2, min_points_per_round=target)


def test_forced_choice_keeps_prices_and_cash_but_prefers_probability() -> None:
    """
    Preserve hard price/cash filters while changing only the explicitly requested qualification and ranking.

    Returns:
        None: The most likely affordable side is selected only within the retained price interval.
    """
    policy = PurchasePolicy(min_win_probability=0.999, min_bet_points=0.2, max_share_price=0.7)
    assert choose_purchase(0.4, 0.6, 0.2, 0.7, policy, 0.9, 10) is None
    choice = choose_purchase(0.4, 0.6, 0.2, 0.7, policy, 0.9, 10, force_minimum=True)
    assert choice is not None and choice.side == "right" and choice.edge == pytest.approx(-0.1)
    choice = choose_purchase(0.4, 0.6, 0.2, 0.7, policy, 0.9, 0.3, force_minimum=True)
    assert choice is not None and choice.side == "left"
    assert choose_purchase(0.4, 0.6, 0.1, 0.8, policy, 0.9, 10, force_minimum=True) is None


def test_minimum_keeps_closed_market_fresh_frame_and_share_limits() -> None:
    """
    Keep every hard admission check ahead of a forced hypothetical share.

    Returns:
        None: A still-unmet target cannot place a second share beyond the configured per-drop cap.
    """
    buyer = _buyer(PurchasePolicy(shares_per_round=1, min_points_per_round=1), StringIO(), dry_run=True)
    prefix = _prefix("limited")
    buyer.observe(prefix, 10, evolve(_OPEN, betting_open=False))
    assert buyer.orders == 0
    buyer.observe(prefix, 10, _OPEN)
    buyer.observe(prefix, 10, _OPEN)
    buyer.observe(prefix, 11, _OPEN)
    assert buyer.orders == 1


@pytest.mark.parametrize("max_orders,max_points", [(1, 100.0), (100, 1.0)])
def test_minimum_keeps_global_authorization_across_drops(max_orders: int, max_points: float) -> None:
    """
    Preserve both global caps even when the first drop's spending target remains unmet.

    Args:
        max_orders (int): Independently restrictive or permissive share cap.
        max_points (float): Independently restrictive or permissive reservation cap.

    Returns:
        None: Neither another frame nor another drop can exceed the single authorized reservation.
    """
    buyer = _buyer(
        PurchasePolicy(shares_per_round=3, min_points_per_round=1),
        StringIO(),
        dry_run=True,
        max_orders=max_orders,
        max_points=max_points,
    )
    for identity in ("first", "second"):
        for frame in (10, 11):
            buyer.observe(_prefix(identity), frame, _OPEN)
    assert buyer.orders == 1


def test_unpriced_execution_does_not_turn_quotes_into_actual_spending(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Pause forced spending when concurrent activity makes an accepted charge unavailable.

    Args:
        monkeypatch (pytest.MonkeyPatch): One ambiguous numerical acceptance without external effects.

    Returns:
        None: An initial account is required and an unattributable charge cannot trigger repeated forced orders.
    """
    stream = StringIO()
    buyer = _buyer(PurchasePolicy(shares_per_round=3, min_points_per_round=1), stream)
    calls: list[str] = []

    def buy(config: PlayerConfig, side: Literal["left", "right"], *, account_metrics: bool = False) -> AccountState:
        """
        Return two added shares, preventing attribution of this invocation's single request.

        Args:
            config (PlayerConfig): Synthetic selected account.
            side (Literal["left", "right"]): Selected side.
            account_metrics (bool): Requested numerical response projection.

        Returns:
            AccountState: Ambiguous concurrent holdings change.
        """
        assert account_metrics
        calls.append(side)
        return AccountState(9, ShareHoldings(0, 2), 1, 0)

    monkeypatch.setattr(automation, "buy_share", buy)
    prefix = _prefix("unpriced")
    buyer.observe(prefix, 10, _OPEN)
    assert not calls
    buyer.observe_account(AccountState(10, ShareHoldings(0, 0), 0, 0))
    buyer.observe(prefix, 10, _OPEN)
    buyer.observe(prefix, 11, _OPEN)
    assert calls == ["right"]
    buyer.settle(analytic_round("unpriced"))
    result = next(json.loads(line) for line in stream.getvalue().splitlines() if json.loads(line)["event"] == "minimum_spending_result")
    assert result["met"] is None and result["spent_points"] is None


@pytest.mark.parametrize("rejected", [True, False])
def test_forced_minimum_never_retries_a_refused_or_unknown_order(rejected: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve refusal and uncertain-effect ownership under a still-unmet target.

    Args:
        rejected (bool): Confirmed market refusal or unknown acceptance.
        monkeypatch (pytest.MonkeyPatch): One synthetic failing transport.

    Returns:
        None: Exactly one attempt is reserved and no repeated frame submits another request.
    """
    buyer = _buyer(PurchasePolicy(shares_per_round=3, min_points_per_round=1), StringIO())
    buyer.observe_account(AccountState(10, ShareHoldings(0, 0), 0, 0))
    calls: list[str] = []

    def buy(config: PlayerConfig, side: Literal["left", "right"], *, account_metrics: bool = False) -> AccountState:
        """
        Record one attempted request and return only a typed failure.

        Args:
            config (PlayerConfig): Synthetic account.
            side (Literal["left", "right"]): Selected side.
            account_metrics (bool): Required receipt projection.

        Returns:
            AccountState: Never returned.

        Raises:
            OrderError: For either explicit refusal or unknown acceptance.
        """
        calls.append(side)
        raise OrderError(
            HTTPStatus.BAD_REQUEST if rejected else None, rejected=rejected, reason="market_closed" if rejected else "unavailable"
        )

    monkeypatch.setattr(automation, "buy_share", buy)
    if rejected:
        buyer.observe(_prefix("failed"), 10, _OPEN)
    else:
        with pytest.raises(GameError, match="unknown"):
            buyer.observe(_prefix("failed"), 10, _OPEN)
    buyer.observe(_prefix("failed"), 11, _OPEN)
    assert buyer.orders == 1 and calls == ["right"]


def test_shadow_minimum_spending_matches_live_threshold_bypass_and_counts_shortfall() -> None:
    """
    Apply the immutable target to every shadow drop and expose missed targets to proposal validation.

    Returns:
        None: Strict normal filters produce no trades, while forced replay buys until the per-drop target is met.
    """
    rows = (tuning_round(0, cost=0.3), tuning_round(1, cost=0.3))
    controls = PolicyParameters(min_win_probability=0.99, min_edge=0.99)
    objective = ObjectiveSettings(cost_reserve=0, completion_delay=0)
    ordinary = replay(rows, controls, objective, shares_per_round=3, max_shares=100, max_points=100)
    forced = replay(rows, controls, objective, shares_per_round=3, max_shares=100, max_points=100, min_points_per_round=0.5)
    cash = replay(rows, controls, objective, shares_per_round=3, max_shares=100, max_points=100, min_points_per_round=0.5, active=False)
    assert ordinary.score.trades == 0
    assert [step.trades for step in forced.steps] == [2, 2]
    assert [step.spent for step in forced.steps] == pytest.approx([0.6, 0.6])
    assert forced.score.minimum_spending_shortfall == 0
    assert cash.score.minimum_spending_shortfall == 1
