"""
Verify account baselines and settled betting returns from synthetic acknowledged execution charges.
"""

from __future__ import annotations

import json
from typing import Literal

import pytest
from attrs import asdict, evolve
from bouncemarket.game import automation
from bouncemarket.game.account import AccountState, ShareHoldings
from bouncemarket.game.automation import AutomaticBuyer, PurchasePolicy
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.trajectories.records import Trajectory

from tests.support import analytic_round


def _buyer(*, require_account: bool = True, dry_run: bool = False) -> AutomaticBuyer:
    """
    Construct a fixed synthetic predictor and bounded buyer without network effects.

    Args:
        require_account (bool): Whether an initial numeric snapshot is required before live orders.
        dry_run (bool): Whether all shares must remain hypothetical.

    Returns:
        AutomaticBuyer: New independently owned buyer with a fixed right-side forecast.
    """
    method = ForecastMethod("synthetic", lambda trajectory, frame: ForecastValue(0.9), (), (), "synthetic", "", "Fixed synthetic forecast")
    return AutomaticBuyer(
        PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001"),
        method,
        max_orders=10,
        max_points=10000,
        policy=PurchasePolicy(shares_per_round=3, max_share_price=2.0),
        require_account=require_account,
        dry_run=dry_run,
    )


def _prefix(round_id: str) -> Trajectory:
    """
    Remove settlement from a synthetic round used only for a fixed-probability order test.

    Args:
        round_id (str): Independent synthetic drop identity.

    Returns:
        Trajectory: Unsettled synthetic observation with no result label.
    """
    return evolve(analytic_round(round_id), result_added=False, complete=False, outcome=None, incomplete_reason="Synthetic prefix")


def test_live_cash_and_average_returns_use_reconciled_fills(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Distinguish actual execution charges from observed quotes across one winning and one losing share.

    Args:
        monkeypatch (pytest.MonkeyPatch): Controlled accepted-order receipt transport.

    Returns:
        None: Starting/current cash, win rate, signed averages, net points and return on cost match the two actual fills.
    """
    buyer = _buyer()
    receipts = iter(
        (
            AccountState(9.35, ShareHoldings(0, 1), 0.65, 0.0),
            AccountState(9.65, ShareHoldings(0, 1), 0.7, 0.35),
        )
    )

    def buy(config: PlayerConfig, side: Literal["left", "right"], *, account_metrics: bool = False) -> AccountState:
        """
        Return a synthetic execution response whose charge differs from the 0.6 observed quote.

        Args:
            config (PlayerConfig): Synthetic explicit player.
            side (Literal["left", "right"]): Qualified right-side order.
            account_metrics (bool): Required explicit numerical-receipt opt-in.

        Returns:
            AccountState: Next accepted numerical account snapshot.
        """
        assert config.base_url == "https://example.test" and side == "right" and account_metrics
        return next(receipts)

    monkeypatch.setattr(automation, "buy_share", buy)
    buyer.observe_account(AccountState(10.0, ShareHoldings(0, 0), 0.0, 0.0))
    state = GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6))
    buyer.observe(_prefix("won"), 10, state)
    buyer.settle(evolve(analytic_round("won"), outcome="right"))
    buyer.observe_account(AccountState(10.35, ShareHoldings(0, 0), 0.0, 0.35))
    buyer.observe(_prefix("lost"), 10, state)
    buyer.settle(evolve(analytic_round("lost"), outcome="left"))
    buyer.observe_account(AccountState(9.65, ShareHoldings(0, 0), 0.0, -0.7))
    summary = buyer.report()
    assert summary.account is not None and summary.performance is not None
    assert summary.account.starting_points == 10.0 and summary.account.current_points == 9.65
    assert summary.account.change_points == pytest.approx(-0.35)
    assert summary.account.change_percent == pytest.approx(-3.5)
    assert summary.performance.win_rate == 0.5 and summary.performance.priced_settled_orders == 2
    assert summary.performance.spent_points == pytest.approx(1.35)
    assert summary.performance.settled_net_points == pytest.approx(-0.35)
    assert summary.performance.average_net_points == pytest.approx(-0.175)
    assert summary.performance.average_win_points == pytest.approx(0.35)
    assert summary.performance.average_loss_points == pytest.approx(-0.7)
    assert summary.performance.return_on_cost == pytest.approx(-0.35 / 1.35)
    assert summary.performance.basis == "execution"


def test_live_purchase_waits_for_initial_balance_and_observed_funds(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Require the initial cash baseline before any live request and skip a quote the observed account cannot afford.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic transport call recorder.

    Returns:
        None: Missing or insufficient account data consumes neither a share attempt nor a point reservation.
    """
    buyer = _buyer()
    calls: list[str] = []
    monkeypatch.setattr(automation, "buy_share", lambda config, side, **kwargs: calls.append(side))
    state = GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6))
    buyer.observe(_prefix("waiting"), 10, state)
    assert not calls and buyer.orders == 0
    buyer.observe_account(AccountState(0.0, ShareHoldings(0, 0), 0.0, 0.0))
    buyer.observe(_prefix("waiting"), 11, state)
    assert not calls and buyer.orders == 0
    buyer.observe_account(AccountState(10.0, ShareHoldings(0, 0), 0.0, 0.0))
    buyer.observe(_prefix("waiting"), 12, state)
    assert calls == ["right"] and buyer.orders == 1
    account = buyer.summary().account
    assert account is not None and account.starting_points == 0.0


def test_affordable_qualifying_side_is_selected_before_the_expensive_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Apply observed affordability before ranking otherwise qualified sides by edge.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic accepted-order side recorder.

    Returns:
        None: A less profitable affordable side is selected when the highest-edge side cannot be funded.
    """
    buyer = _buyer()
    buyer.model = ForecastMethod("synthetic", lambda path, frame: ForecastValue(0.4), (), (), "synthetic", "", "Synthetic")
    buyer.observe_account(AccountState(0.25, ShareHoldings(0, 0), 0.0, 0.0))
    calls: list[str] = []
    monkeypatch.setattr(automation, "buy_share", lambda config, side, **kwargs: calls.append(side))
    buyer.observe(_prefix("affordable"), 10, GameState(True, True, MarketPrices(0.6, 0.4), costs=MarketPrices(0.3, 0.2)))
    assert calls == ["right"]


def test_stale_stream_snapshot_cannot_reprice_an_acknowledged_repeat_purchase(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Use the prior same-round order receipt when a delayed SSE account snapshot follows that acknowledgement.

    Args:
        monkeypatch (pytest.MonkeyPatch): Two controlled numerical accepted-order receipts.

    Returns:
        None: Both individual execution charges reconcile despite an older observed account state between them.
    """
    buyer = _buyer()
    before = AccountState(10.0, ShareHoldings(0, 0), 0.0, 0.0)
    receipts = iter((AccountState(9.35, ShareHoldings(0, 1), 0.65, 0.0), AccountState(8.55, ShareHoldings(0, 2), 1.45, 0.0)))
    monkeypatch.setattr(automation, "buy_share", lambda config, side, **kwargs: next(receipts))
    buyer.observe_account(before)
    state = GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6))
    buyer.observe(_prefix("repeat"), 10, state)
    buyer.observe_account(before)
    buyer.observe(_prefix("repeat"), 11, state)
    buyer.settle(evolve(analytic_round("repeat"), outcome="right"))
    performance = buyer.summary().performance
    assert performance is not None and performance.priced_settled_orders == 2
    assert performance.spent_points == pytest.approx(1.45)
    assert performance.settled_net_points == pytest.approx(0.55)


def test_concurrent_activity_leaves_attributed_returns_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve observed account cash but do not attribute another purchase's charge to this bot.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic response with two new shares for a one-share request.

    Returns:
        None: Win rate remains known while execution cost, average net and ROI are explicitly unavailable.
    """
    buyer = _buyer()
    buyer.observe_account(AccountState(10.0, ShareHoldings(0, 0), 0.0, 0.0))
    monkeypatch.setattr(automation, "buy_share", lambda config, side, **kwargs: AccountState(8.8, ShareHoldings(0, 2), 1.2, 0.0))
    buyer.observe(_prefix("concurrent"), 10, GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6)))
    buyer.settle(evolve(analytic_round("concurrent"), outcome="right"))
    summary = buyer.summary()
    assert summary.account is not None and summary.account.current_points == 8.8
    assert summary.performance is not None and summary.performance.win_rate == 1.0
    assert summary.performance.unpriced_settled_orders == 1
    assert summary.performance.settled_net_points is summary.performance.average_net_points is summary.performance.return_on_cost is None


def test_unrequested_programmatic_buyer_does_not_capture_private_account_receipts(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve the public-only programmatic/CI default when no caller has opted into account observations.

    Args:
        monkeypatch (pytest.MonkeyPatch): Transport that would reveal whether numerical metrics were requested.

    Returns:
        None: The legacy two-argument request path remains in use and no account projection is retained.
    """
    buyer = _buyer(require_account=False)

    def buy(config: PlayerConfig, side: Literal["left", "right"]) -> None:
        """
        Confirm acceptance without allowing a numerical-account keyword or body.

        Args:
            config (PlayerConfig): Synthetic caller-owned player configuration.
            side (Literal["left", "right"]): Qualified one-share side.

        Returns:
            None: Confirmed synthetic acceptance only.
        """
        assert config.base_url == "https://example.test" and side == "right"

    monkeypatch.setattr(automation, "buy_share", buy)
    buyer.observe(_prefix("public-default"), 10, GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6)))
    assert buyer.summary().account is None and buyer.summary().accepted_orders == 1


def test_hypothetical_metrics_do_not_change_observed_account_cash(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep quote-based paper net and actual observed account points in separate named fields.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fatal transport guard against any live order.

    Returns:
        None: The paper win adds quote-based performance while actual cash and live counters remain unchanged.
    """
    buyer = _buyer(dry_run=True)
    buyer.observe_account(AccountState(10.0, ShareHoldings(0, 0), 0.0, 0.0))
    monkeypatch.setattr(automation, "buy_share", lambda *args, **kwargs: pytest.fail("Hypothetical metrics submitted an order"))
    buyer.observe(_prefix("paper"), 10, GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6)))
    buyer.settle(evolve(analytic_round("paper"), outcome="right"))
    summary = buyer.summary()
    assert summary.account is not None and summary.account.current_points == 10.0 and summary.account.change_points == 0.0
    assert summary.performance is not None and summary.performance.basis == "quoted"
    assert summary.performance.average_win_points == pytest.approx(0.4)
    assert summary.order_attempts == summary.accepted_orders == 0


def test_unrepresentable_return_ratio_stays_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep a valid tiny execution charge from introducing Infinity into reports or interrupting acknowledged bets.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic accepted one-share response with the smallest positive finite charge.

    Returns:
        None: Net points remain available, the unrepresentable ROI is None and strict JSON serialization succeeds.
    """
    buyer = _buyer()
    buyer.observe_account(AccountState(1.0, ShareHoldings(0, 0), 0.0, 0.0))
    monkeypatch.setattr(automation, "buy_share", lambda config, side, **kwargs: AccountState(1.0, ShareHoldings(0, 1), 5e-324, 0.0))
    buyer.observe(_prefix("tiny"), 10, GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.0)))
    buyer.settle(evolve(analytic_round("tiny"), outcome="right"))
    summary = buyer.summary()
    assert summary.performance is not None and summary.performance.settled_net_points == 1.0
    assert summary.performance.return_on_cost is None
    json.dumps(asdict(summary), allow_nan=False)
