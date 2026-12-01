"""
Keep explicitly invoked game-point automation bounded even when an order response is unknown.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from io import StringIO
from typing import Literal

import pytest
from attrs import evolve
from bouncemarket.exceptions import GameError
from bouncemarket.game import automation
from bouncemarket.game.account import AccountState, ShareHoldings
from bouncemarket.game.automation import AutomaticBuyer, PurchasePolicy
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.learning.network import PathClassifier
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.trajectories.records import Arrival

from tests.support import analytic_round


def test_frame_summaries_reuse_bet_totals_and_keep_account_updates_current(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Avoid rescanning settled history on every frame while preserving fresh cash and immutable attempt transitions.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixed offline probabilities and an aggregate-computation observer.

    Returns:
        None: Repeated reads reuse totals, account changes remain visible, and purchases and settlements refresh totals.
    """
    calls: list[bool] = []
    original = AutomaticBuyer._summarize_bets

    def summarize(buyer: AutomaticBuyer) -> automation.BettingSummary:
        """
        Count full-history aggregation without changing its numerical behavior.

        Args:
            buyer (AutomaticBuyer): Owned synthetic buyer.

        Returns:
            automation.BettingSummary: Original exact immutable-state aggregate.
        """
        calls.append(True)
        return original(buyer)

    monkeypatch.setattr(AutomaticBuyer, "_summarize_bets", summarize)
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: 0.9)
    buyer = AutomaticBuyer(
        PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001"),
        PathClassifier(7),
        max_orders=2,
        max_points=2,
        dry_run=True,
    )
    first = buyer.summary()
    assert all(buyer.summary() == first for _ in range(50)) and len(calls) == 1
    buyer.observe_account(AccountState(10, ShareHoldings(0, 0), 0, 0))
    account = buyer.summary().account
    assert account is not None and account.current_points == 10 and len(calls) == 1
    trajectory = evolve(analytic_round(), outcome="right")
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6))
    buyer.observe(trajectory, 10, state)
    attempted = buyer.summary()
    assert attempted.hypothetical is not None and attempted.hypothetical.unsettled_shares == 1
    assert all(buyer.summary() == attempted for _ in range(50)) and len(calls) == 2
    buyer.observe_account(AccountState(9, ShareHoldings(0, 1), 1, 0))
    updated = buyer.summary().account
    assert updated is not None and updated.current_points == 9 and len(calls) == 2
    buyer.settle(trajectory)
    settled = buyer.summary()
    assert settled.hypothetical is not None and settled.hypothetical.wins == 1 and len(calls) == 3


@pytest.mark.parametrize("probability,costs,side", [(0.9, (0.1, 0.3), "right"), (0.1, (0.3, 0.1), "left"), (0.5, (0.1, 0.3), "right")])
def test_minimum_point_quote_filters_both_sides_before_reservation(
    probability: float, costs: tuple[float, float], side: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Apply the minimum quoted stake to either side, including equality, before consuming an attempt or calling transport.

    Args:
        probability (float): Controlled right-side model probability.
        costs (tuple[float, float]): Exact-threshold quotes for the selected side.
        side (str): Expected chosen side.
        monkeypatch (pytest.MonkeyPatch): Offline model and transport spies.

    Returns:
        None: Below-threshold quotes abstain, the exact threshold qualifies and the policy is retained in the event.
    """
    calls: list[str] = []
    stream = StringIO()
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: probability)
    monkeypatch.setattr(automation, "buy_share", lambda config, selected: calls.append(selected))
    buyer = AutomaticBuyer(
        PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001"),
        PathClassifier(7),
        max_orders=1,
        max_points=1,
        policy=PurchasePolicy(min_bet_points=0.3),
        stream=stream,
    )
    trajectory = analytic_round()
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.1, 0.1))
    buyer.observe(trajectory, 10, state)
    assert calls == [] and buyer.orders == 0 and not buyer.attempted
    buyer.observe(trajectory, 11, evolve(state, costs=MarketPrices(*costs)))
    assert calls == [side] and buyer.orders == 1
    event = json.loads(stream.getvalue().splitlines()[0])
    assert event["purchase_policy"]["min_bet_points"] == 0.3


@pytest.mark.parametrize("minimum", [-0.1, float("nan"), float("inf"), 0.61])
def test_minimum_point_quote_rejects_invalid_or_conflicting_limits(minimum: float) -> None:
    """
    Reject an undefined or impossible quoted-price interval during policy construction.

    Args:
        minimum (float): Invalid minimum stake or one exceeding the selected maximum.

    Returns:
        None: Invalid settings fail before any game interaction.
    """
    with pytest.raises(ValueError, match="--min-share-price"):
        PurchasePolicy(max_share_price=0.6, min_bet_points=minimum)


def test_automatic_buyer_reserves_worst_case_points_and_never_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Enforce closed-market abstention, one attempt per drop, shared point budgets and failure ownership.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixed probability and an order spy that never contacts the game.

    Returns:
        None: Both successful and unknown orders consume their reserved attempt without a retry.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    model = PathClassifier(7)
    buyer = AutomaticBuyer(config, model, max_orders=2, max_points=1)
    calls: list[str] = []
    failure = False

    def buy(selected: PlayerConfig, side: Literal["left", "right"]) -> None:
        """
        Record one authorized synthetic attempt and optionally simulate an unknown transport outcome.

        Args:
            selected (PlayerConfig): Expected synthetic existing player configuration.
            side (Literal["left", "right"]): Selected one-share side.

        Returns:
            None: Records the attempt.

        Raises:
            GameError: When the controlled response outcome is unknown.
        """
        assert selected is config
        calls.append(side)
        if failure:
            raise GameError("Order outcome is unknown; check before retrying")

    monkeypatch.setattr(automation, "buy_share", buy)
    monkeypatch.setattr(automation, "predict_probability", lambda classifier, trajectory, frame: 0.9)
    trajectory = analytic_round()
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6))
    buyer.observe(trajectory, 10, evolve(state, betting_open=False))
    assert calls == []
    buyer.observe(trajectory, 10, state)
    buyer.observe(trajectory, 30, state)
    buyer.observe(evolve(trajectory, round_id="another"), 10, state)
    assert calls == ["right"] and buyer.orders == 1
    failure = True
    uncertain = AutomaticBuyer(config, model, max_orders=2, max_points=2, policy=PurchasePolicy(shares_per_round=3))
    with pytest.raises(GameError, match="unknown"):
        uncertain.observe(trajectory, 10, state)
    uncertain.observe(trajectory, 30, state)
    assert calls == ["right", "right"] and uncertain.orders == 1
    uncertain.settle(trajectory)
    summary = uncertain.report()
    assert summary.failed_or_unknown_orders == 1 and summary.accepted_orders == 0
    assert summary.wins == summary.losses == summary.unsettled_orders == 0
    with pytest.raises(ValueError, match="Authorize"):
        AutomaticBuyer(config, model, max_orders=0, max_points=1)


def test_automatic_buyer_rejects_nonfinite_forecasts_before_reserving_or_ordering(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Stop undefined model output before a comparison can fall through to an authorized order.

    Args:
        monkeypatch (pytest.MonkeyPatch): Non-finite predictor and synthetic order spy, without network access.

    Returns:
        None: Undefined probabilities consume no order attempt and cannot reach the transport.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    buyer = AutomaticBuyer(config, PathClassifier(7), max_orders=1, max_points=1)
    calls: list[str] = []
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: float("nan"))
    monkeypatch.setattr(automation, "buy_share", lambda selected, side: calls.append(side))
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6))
    with pytest.raises(ValueError, match="finite probability"):
        buyer.observe(analytic_round(), 10, state)
    assert not calls and buyer.orders == 0


@pytest.mark.parametrize("max_points", [101.0, 10000.0, 1e300])
def test_large_point_budgets_preserve_the_order_limit(max_points: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Accept finite budgets above 100 without increasing the separately authorized order count.

    Args:
        max_points (float): Explicit finite reservation budget above the previous ceiling.
        monkeypatch (pytest.MonkeyPatch): Fixed forecast and order spy without network access.

    Returns:
        None: Exactly two synthetic drops reach the transport despite the larger point budget.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    buyer = AutomaticBuyer(config, PathClassifier(7), max_orders=2, max_points=max_points)
    calls: list[str] = []
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: 0.9)
    monkeypatch.setattr(automation, "buy_share", lambda selected, side: calls.append(side))
    trajectory = analytic_round()
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6))

    # Each drop is independent, so only the explicit order count stops the third attempt.
    for round_id in ("first", "second", "third"):
        buyer.observe(evolve(trajectory, round_id=round_id), 10, state)
    assert calls == ["right", "right"] and buyer.orders == 2


@pytest.mark.parametrize("max_points", [0.0, 0.5, -1.0, float("inf"), float("-inf"), float("nan")])
def test_point_budgets_still_require_a_finite_minimum(max_points: float) -> None:
    """
    Reject missing usable authorization when the numeric ceiling is removed.

    Args:
        max_points (float): Nonfinite or below-minimum reservation budget.

    Returns:
        None: Invalid budgets fail before any order or stream can start.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    with pytest.raises(ValueError, match="Authorize"):
        AutomaticBuyer(config, PathClassifier(7), max_orders=2, max_points=max_points)


@pytest.mark.parametrize("dry_run", [False, True])
def test_bet_results_and_debug_metrics_preserve_unsettled_orders(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, dry_run: bool
) -> None:
    """
    Report confirmed wins and losses once while leaving an unfinished bet unresolved.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixed predictor and accepted-order transport without network access.
        caplog (pytest.LogCaptureFixture): Captured INFO results and DEBUG decision metrics.
        dry_run (bool): Whether to simulate quote-based shares without reaching the order transport.

    Returns:
        None: Independent settlement, causal position logging, totals and credential exclusion are verified.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    stream = StringIO()
    buyer = AutomaticBuyer(config, PathClassifier(7), max_orders=3, max_points=10000, stream=stream, dry_run=dry_run)
    calls: list[str] = []
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: 0.9)
    monkeypatch.setattr(automation, "buy_share", lambda selected, side: calls.append(side))
    caplog.set_level(logging.DEBUG, logger=automation.__name__)
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6))
    won = evolve(analytic_round("won"), outcome="right")
    lost = evolve(analytic_round("lost"), outcome="left")
    pending = analytic_round("pending")
    for trajectory in (won, lost, pending):
        buyer.observe(trajectory, 10, state)

    # Missing settlement and duplicate callbacks must never invent or double-count a result.
    partial = evolve(won, complete=False, result_added=False, outcome=None, incomplete_reason="Falling")
    with pytest.raises(ValueError, match="newly observed settlement"):
        buyer.settle(partial)
    buyer.settle(won)
    buyer.settle(won)
    buyer.settle(lost)
    summary = buyer.report()
    if dry_run:
        assert not calls and summary.order_attempts == summary.accepted_orders == summary.worst_case_points_reserved == 0
        assert summary.mode == "dry-run" and summary.hypothetical is not None
        paper = summary.hypothetical
        assert paper.share_attempts == paper.simulated_shares == paper.points_reserved == 3
        assert paper.wins == paper.losses == paper.unsettled_shares == 1
        assert paper.settled_net_points == pytest.approx(-0.2)
    else:
        assert calls == ["right"] * 3
        assert summary.order_attempts == summary.accepted_orders == summary.worst_case_points_reserved == 3
        assert summary.wins == summary.losses == summary.unsettled_orders == 1
        assert summary.hypothetical is None
    assert summary.failed_or_unknown_orders == 0
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    results = [event for event in events if event["event"] == ("hypothetical_bet_result" if dry_run else "bet_result")]
    assert [result["won"] for result in results] == [True, False]
    assert "result=WON" in caplog.text and "result=LOST" in caplog.text and "unsettled=1" in caplog.text
    sample = won.samples[10]
    assert f"position=({sample.x:.3f}, {sample.y:.3f}) at frame 10" in caplog.text
    assert "probability_right=0.900000" in caplog.text and "right_edge=0.300000" in caplog.text
    assert config.player_id not in caplog.text + stream.getvalue()


def test_interrupted_order_acceptance_remains_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep an interrupted transport attempt visible without inventing an accepted or settled bet.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixed predictor and interrupted synthetic order transport.

    Returns:
        None: The reserved attempt remains in failed-or-unknown totals after cancellation.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    buyer = AutomaticBuyer(config, PathClassifier(7), max_orders=2, max_points=10000)
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: 0.9)

    def interrupt(selected: PlayerConfig, side: Literal["left", "right"]) -> None:
        """
        Interrupt before acceptance can be confirmed.

        Args:
            selected (PlayerConfig): Synthetic existing player.
            side (Literal["left", "right"]): Selected one-share side.

        Returns:
            None: Never returns because the request is interrupted.

        Raises:
            KeyboardInterrupt: Represents cancellation with an unknown transport outcome.
        """
        raise KeyboardInterrupt

    monkeypatch.setattr(automation, "buy_share", interrupt)
    with pytest.raises(KeyboardInterrupt):
        buyer.observe(analytic_round(), 10, GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6)))
    summary = buyer.report()
    assert summary.order_attempts == summary.failed_or_unknown_orders == summary.worst_case_points_reserved == 1
    assert summary.accepted_orders == summary.wins == summary.losses == summary.unsettled_orders == 0


@pytest.mark.parametrize("dry_run", [False, True])
def test_purchase_quantity_spacing_and_fresh_frames(monkeypatch: pytest.MonkeyPatch, dry_run: bool) -> None:
    """
    Recheck each fresh share quote while enforcing per-round, completion-time and run-wide limits.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixed predictor and synthetic order spy without network access.
        dry_run (bool): Whether to exercise the same controls through simulated purchases.

    Returns:
        None: Only four eligible attempts occur, and every accepted share receives exactly one settlement result.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    policy = PurchasePolicy(shares_per_round=3, bet_interval=2, max_share_price=0.65, min_win_probability=0.8)
    current_seconds = 0.0
    buyer = AutomaticBuyer(
        config, PathClassifier(7), max_orders=4, max_points=10000, policy=policy, clock=lambda: current_seconds, dry_run=dry_run
    )
    if dry_run:
        with pytest.raises(AttributeError):
            buyer.dry_run = False
    calls: list[str] = []
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: 0.9)
    monkeypatch.setattr(automation, "buy_share", lambda selected, side: calls.append(side))
    trajectory = analytic_round()
    cases: tuple[tuple[str, int, float, float, int], ...] = (
        ("a", 10, 0.0, 0.6, 1),
        ("a", 10, 0.5, 0.6, 1),
        ("a", 11, 1.0, 0.6, 1),
        ("a", 11, 2.0, 0.6, 2),
        ("a", 12, 4.0, 0.7, 2),
        ("a", 12, 4.5, 0.64, 3),
        ("a", 13, 5.0, 0.6, 3),
        ("b", 10, 6.0, 0.6, 3),
        ("b", 10, 6.5, 0.6, 4),
        ("c", 10, 9.0, 0.6, 4),
    )

    # Duplicate frames, cooling down, a changed expensive quote and exhausted quotas each reject a distinct candidate.
    for round_id, frame, received, cost, expected in cases:
        current_seconds = received
        current = evolve(trajectory, round_id=round_id, arrivals=(Arrival(received, frame, 0, frame + 1),))
        buyer.observe(current, frame, GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, cost)))
        assert buyer.orders == expected
    assert calls == ([] if dry_run else ["right"] * 4)
    buyer.settle(evolve(trajectory, round_id="a", outcome="right"))
    buyer.settle(evolve(trajectory, round_id="a", outcome="right"))
    buyer.settle(evolve(trajectory, round_id="b", outcome="left"))
    summary = buyer.summary()
    if dry_run:
        assert summary.order_attempts == summary.accepted_orders == 0 and summary.hypothetical is not None
        assert summary.hypothetical.simulated_shares == 4
        assert summary.hypothetical.wins == 3 and summary.hypothetical.losses == 1 and summary.hypothetical.unsettled_shares == 0
    else:
        assert summary.order_attempts == summary.accepted_orders == 4
        assert summary.wins == 3 and summary.losses == 1 and summary.unsettled_orders == 0


@pytest.mark.parametrize(
    ("probability", "left_cost", "right_cost", "max_price", "min_probability", "expected"),
    [
        (0.9, 0.4, 0.6, 0.6, 0.9, "right"),
        (0.9, 0.4, 0.61, 0.6, 0.0, None),
        (0.89, 0.4, 0.6, 1.0, 0.9, None),
        (0.7, 0.2, 0.4, 0.3, 0.0, "left"),
    ],
)
def test_share_qualification_filters_each_side(
    monkeypatch: pytest.MonkeyPatch,
    probability: float,
    left_cost: float,
    right_cost: float,
    max_price: float,
    min_probability: float,
    expected: str | None,
) -> None:
    """
    Admit only a side meeting every quote-price, modeled-probability and edge condition.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixed model probability and synthetic order transport.
        probability (float): Issued right-side probability.
        left_cost (float): Observed left quote in game points.
        right_cost (float): Observed right quote in game points.
        max_price (float): Inclusive maximum observed quote.
        min_probability (float): Inclusive minimum selected-side modeled win probability.
        expected (str | None): Qualified side, or None when both fail.

    Returns:
        None: Boundary equality is accepted, and a disqualified higher-edge side cannot mask an eligible alternative.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    policy = PurchasePolicy(max_share_price=max_price, min_win_probability=min_probability)
    buyer = AutomaticBuyer(config, PathClassifier(7), max_orders=10000, max_points=10000, policy=policy)
    calls: list[str] = []
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: probability)
    monkeypatch.setattr(automation, "buy_share", lambda selected, side: calls.append(side))
    buyer.observe(analytic_round(), 10, GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(left_cost, right_cost)))
    assert calls == ([] if expected is None else [expected])


@pytest.mark.parametrize(
    ("factory", "flag"),
    [
        (lambda: PurchasePolicy(shares_per_round=0), "--shares-per-round"),
        (lambda: PurchasePolicy(bet_interval=-1), "--bet-interval"),
        (lambda: PurchasePolicy(bet_interval=float("inf")), "--bet-interval"),
        (lambda: PurchasePolicy(max_share_price=-0.1), "--max-share-price"),
        (lambda: PurchasePolicy(max_share_price=float("nan")), "--max-share-price"),
        (lambda: PurchasePolicy(min_win_probability=-0.1), "--min-win-probability"),
        (lambda: PurchasePolicy(min_win_probability=float("inf")), "--min-win-probability"),
    ],
)
def test_purchase_policy_rejects_invalid_named_controls(factory: Callable[[], PurchasePolicy], flag: str) -> None:
    """
    Reject invalid purchase controls before any client or output side effect.

    Args:
        factory (Callable[[], PurchasePolicy]): Constructor supplying one invalid field.
        flag (str): Named CLI control the validation must identify.

    Returns:
        None: Each failure points to the specific rejected input.
    """
    with pytest.raises(ValueError, match=flag):
        factory()


@pytest.mark.parametrize(("threshold", "accepted"), [(0.6, True), (0.61, False)])
def test_win_probability_filter_uses_the_conditional_lower_bound(monkeypatch: pytest.MonkeyPatch, threshold: float, accepted: bool) -> None:
    """
    Apply the selected-side probability floor to the same conservative bound used for its edge.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic single-share transport with no live requests.
        threshold (float): Required lower win probability on the selected side.
        accepted (bool): Whether the conditional lower bound reaches that requirement.

    Returns:
        None: A high point estimate cannot bypass the conditional probability floor.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    method = ForecastMethod(
        "bounded", lambda trajectory, frame: ForecastValue(0.9, lower=0.6, upper=0.95), (), (), "synthetic", "", "Bounded fixture"
    )
    buyer = AutomaticBuyer(config, method, max_orders=2, max_points=10000, policy=PurchasePolicy(min_win_probability=threshold))
    calls: list[str] = []
    monkeypatch.setattr(automation, "buy_share", lambda selected, side: calls.append(side))
    buyer.observe(analytic_round(), 10, GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.6, 0.4)))
    assert calls == (["right"] if accepted else [])


def test_purchase_spacing_uses_attempt_time_after_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Enforce actual attempt spacing even when a delayed inference makes observation timestamps misleading.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixed prediction, explicit clock and synthetic order transport.

    Returns:
        None: A stale early observation cannot admit the next share before the previous actual attempt's interval expires.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    now = 5.0
    buyer = AutomaticBuyer(
        config,
        PathClassifier(7),
        max_orders=3,
        max_points=10000,
        policy=PurchasePolicy(shares_per_round=3, bet_interval=1),
        clock=lambda: now,
    )
    calls: list[str] = []
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: 0.9)
    monkeypatch.setattr(automation, "buy_share", lambda selected, side: calls.append(side))
    trajectory = analytic_round()
    for frame, received, attempted_at, expected in ((10, 0.0, 5.0, 1), (11, 5.4, 5.5, 1), (12, 5.9, 6.0, 2)):
        now = attempted_at
        current = evolve(trajectory, arrivals=(Arrival(received, frame, 0, frame + 1),))
        buyer.observe(current, frame, GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6)))
        assert len(calls) == expected


def test_purchase_cooldown_includes_request_completion_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Start the cooldown after slow request work finishes rather than before its output or transport begins.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixed predictor and a synthetic request that advances the injected clock.

    Returns:
        None: A long first request cannot admit a second share immediately after it returns.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    now = 0.0
    buyer = AutomaticBuyer(
        config,
        PathClassifier(7),
        max_orders=3,
        max_points=10000,
        policy=PurchasePolicy(shares_per_round=3, bet_interval=1),
        clock=lambda: now,
    )
    calls: list[float] = []

    def buy(selected: PlayerConfig, side: Literal["left", "right"]) -> None:
        """
        Complete the first synthetic request ten seconds after its initial decision.

        Args:
            selected (PlayerConfig): Expected synthetic player configuration.
            side (Literal["left", "right"]): Qualified right-side share.

        Returns:
            None: Records a completed request without waiting or contacting the game.
        """
        nonlocal now
        assert selected is config and side == "right"
        if not calls:
            now = 10.0
        calls.append(now)

    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: 0.9)
    monkeypatch.setattr(automation, "buy_share", buy)
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6))
    for frame, observed, expected in ((10, 0.0, 1), (11, 10.5, 1), (12, 11.0, 2)):
        now = observed
        buyer.observe(analytic_round(), frame, state)
        assert len(calls) == expected
    assert calls == [10.0, 11.0]


def test_positive_purchase_spacing_requires_a_monotonic_clock() -> None:
    """
    Reject a configured interval when a direct library caller provides no actual-attempt clock.

    Returns:
        None: Clock ownership is explicit before any model or game operation.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    with pytest.raises(ValueError, match="explicit monotonic clock"):
        AutomaticBuyer(config, PathClassifier(7), max_orders=2, max_points=10000, policy=PurchasePolicy(bet_interval=1))
