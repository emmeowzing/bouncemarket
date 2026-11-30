"""
Separate explicit buy refusals from uncertain effects without live requests or sensitive diagnostics.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from http import HTTPStatus
from io import StringIO
from typing import Literal

import httpx
import pytest
from attrs import evolve
from bouncemarket.exceptions import OrderError
from bouncemarket.game import automation
from bouncemarket.game.automation import AutomaticBuyer, PurchasePolicy
from bouncemarket.game.client import buy_share
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.learning.network import PathClassifier

from tests.support import analytic_round

_PLAYER = "00000000-0000-4000-8000-000000000001"


@pytest.mark.parametrize(
    ("status", "body", "rejected", "reason"),
    [
        (HTTPStatus.CONFLICT, b"", True, "unavailable"),
        (HTTPStatus.BAD_REQUEST, b'{"error":"Betting is closed.","name":"private-name"}', True, "market_closed"),
        (HTTPStatus.BAD_REQUEST, b"not enough points", True, "insufficient_points"),
        (HTTPStatus.FORBIDDEN, b'{"error":"private-name"}', True, "unavailable"),
        (HTTPStatus.BAD_REQUEST, b"\xff", True, "unavailable"),
        (HTTPStatus.BAD_REQUEST, b'{"error":{"name":"private-name"}}', True, "unavailable"),
        pytest.param(HTTPStatus.BAD_REQUEST, b"[" * 4096, True, "unavailable", id="deep-malformed-json"),
        (HTTPStatus.INTERNAL_SERVER_ERROR, b'{"error":"Betting is closed"}', False, "unavailable"),
        (HTTPStatus.SERVICE_UNAVAILABLE, b'{"moved":true}', False, "unavailable"),
        (HTTPStatus.REQUEST_TIMEOUT, b"", False, "unavailable"),
        (HTTPStatus.TEMPORARY_REDIRECT, b"", False, "unavailable"),
    ],
)
def test_order_http_diagnostics_are_bounded_and_do_not_retry(
    status: HTTPStatus, body: bytes, rejected: bool, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Preserve real statuses and only safe categories while making exactly one request.

    Args:
        status (HTTPStatus): Synthetic HTTP result.
        body (bytes): Synthetic private or malformed response.
        rejected (bool): Expected confirmed-refusal classification.
        reason (str): Expected fixed diagnostic category.
        caplog (pytest.LogCaptureFixture): Captures logs for private-data exclusion.

    Returns:
        None: Status, refusal semantics, single transport effect and caller ownership are asserted.
    """
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Return one controlled refusal without contacting a game.

        Args:
            request (httpx.Request): Synthetic POST containing only the test credential.

        Returns:
            httpx.Response: Controlled error or redirect.
        """
        calls.append(request.method)
        return httpx.Response(status, content=body)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(OrderError) as failure:
            buy_share(PlayerConfig("https://example.test", _PLAYER), "right", client=client)
        assert not client.is_closed
    error = failure.value
    assert error.status_code == status and error.rejected is rejected and error.reason == reason
    assert f"HTTP {int(status)}" in str(error)
    assert calls == ["POST"]
    assert _PLAYER not in str(error) + caplog.text and "private-name" not in str(error) + caplog.text


def test_rejection_body_read_stops_at_its_byte_budget() -> None:
    """
    Discard oversized error content without consuming the rest of an unbounded response stream.

    Returns:
        None: The refused request remains classified and its body is closed without another read or request.
    """

    class Oversized(httpx.SyncByteStream):
        """
        Fail if a rejection parser reads beyond its first oversized chunk.
        """

        def __iter__(self) -> Iterator[bytes]:
            """
            Yield one chunk above the allowed error-body budget.

            Yields:
                bytes: One oversized synthetic chunk.

            Raises:
                AssertionError: If the parser continues past the bounded body.
            """
            yield b"private-name" * 500
            raise AssertionError("The rejection body must not be drained without a bound")

    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(HTTPStatus.CONFLICT, stream=Oversized()))) as client:
        with pytest.raises(OrderError) as failure:
            buy_share(PlayerConfig("https://example.test", _PLAYER), "right", client=client)
    assert failure.value.rejected and failure.value.reason == "unavailable"


def test_confirmed_refusal_holds_current_drop_and_keeps_prior_settlements(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Continue after a conflict without retrying that drop, refunding a reservation or losing already accepted shares.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic transport, fixed forecast and an owned monotonic clock.

    Returns:
        None: A later independent drop remains eligible only after completion-time spacing and budget checks.
    """
    calls: list[str] = []
    clock = [0.0]

    def buy(config: PlayerConfig, side: Literal["left", "right"]) -> None:
        """
        Reject the second synthetic request after a measured completion delay.

        Args:
            config (PlayerConfig): Explicit synthetic account, never contacted.
            side (Literal["left", "right"]): Qualified one-share selection.

        Returns:
            None: Accepts the first and third requests.

        Raises:
            OrderError: For the second request's confirmed state conflict.
        """
        calls.append(side)
        if len(calls) == 2:
            clock[0] += 0.5
            raise OrderError(HTTPStatus.CONFLICT, rejected=True)

    monkeypatch.setattr(automation, "buy_share", buy)
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: 0.95)
    evidence = StringIO()
    buyer = AutomaticBuyer(
        PlayerConfig("https://example.test", _PLAYER),
        PathClassifier(7),
        max_orders=3,
        max_points=3,
        policy=PurchasePolicy(shares_per_round=3, bet_interval=1),
        clock=lambda: clock[0],
        stream=evidence,
    )
    first = analytic_round("first")
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6))
    buyer.observe(first, 10, state)
    clock[0] = 1.0
    buyer.observe(first, 11, state)
    clock[0] = 1.6
    buyer.observe(first, 12, state)
    assert calls == ["right", "right"]
    buyer.settle(evolve(first, outcome="right"))
    summary = buyer.summary()
    assert summary.order_attempts == summary.worst_case_points_reserved == 2
    assert summary.accepted_orders == summary.wins == summary.rejected_orders == summary.failed_or_unknown_orders == 1
    assert summary.unknown_orders == summary.unsettled_orders == summary.losses == 0
    second = analytic_round("second")
    clock[0] = 2.0
    buyer.observe(second, 10, state)
    assert len(calls) == 2
    clock[0] = 2.5
    buyer.observe(second, 11, state)
    buyer.observe(analytic_round("over-budget"), 10, state)
    assert len(calls) == 3 and buyer.summary().accepted_orders == 2
    events = [json.loads(line) for line in evidence.getvalue().splitlines()]
    refusals = [event for event in events if event["event"] == "order_rejected"]
    assert len(refusals) == 1 and refusals[0]["http_status"] == 409
    assert _PLAYER not in evidence.getvalue()


@pytest.mark.parametrize(
    ("status", "reason", "rejected", "continues"),
    [
        (HTTPStatus.BAD_REQUEST, "market_closed", True, True),
        (HTTPStatus.BAD_REQUEST, "insufficient_points", True, True),
        (HTTPStatus.BAD_REQUEST, "unavailable", True, False),
        (HTTPStatus.FORBIDDEN, "market_closed", True, False),
        (HTTPStatus.TOO_MANY_REQUESTS, "unavailable", True, False),
        (HTTPStatus.INTERNAL_SERVER_ERROR, "unavailable", False, False),
    ],
)
def test_only_recognized_nonfatal_order_refusals_continue(
    status: HTTPStatus,
    reason: Literal["market_closed", "insufficient_points", "unavailable"],
    rejected: bool,
    continues: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Keep permanent refusal, server failure and uncertain effects terminal while retaining exact classification.

    Args:
        status (HTTPStatus): Synthetic server status.
        reason (Literal["market_closed", "insufficient_points", "unavailable"]): Fixed safe reason category.
        rejected (bool): Whether the response confirms refusal.
        continues (bool): Whether collection may continue after holding this drop.
        monkeypatch (pytest.MonkeyPatch): Fixed predictor and controlled order failure.

    Returns:
        None: One reserved attempt is rejected or unknown, never accepted or retried.
    """

    def buy(config: PlayerConfig, side: Literal["left", "right"]) -> None:
        """
        Raise the selected synthetic response without a network request.

        Args:
            config (PlayerConfig): Synthetic configuration.
            side (Literal["left", "right"]): Qualified side.

        Returns:
            None: Never returns normally.

        Raises:
            OrderError: For the selected refusal or uncertain server outcome.
        """
        raise OrderError(status, rejected=rejected, reason=reason)

    monkeypatch.setattr(automation, "buy_share", buy)
    monkeypatch.setattr(automation, "predict_probability", lambda model, trajectory, frame: 0.95)
    buyer = AutomaticBuyer(PlayerConfig("https://example.test", _PLAYER), PathClassifier(7), max_orders=2, max_points=2)
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6))
    if continues:
        buyer.observe(analytic_round(), 10, state)
    else:
        with pytest.raises(OrderError):
            buyer.observe(analytic_round(), 10, state)
    summary = buyer.summary()
    assert summary.order_attempts == summary.failed_or_unknown_orders == summary.worst_case_points_reserved == 1
    assert summary.rejected_orders == int(rejected) and summary.unknown_orders == int(not rejected)
    assert summary.accepted_orders == summary.unsettled_orders == 0
