"""
Verify minimal account projection, confirmed-charge reconciliation and accepted-order response failures without live orders.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from http import HTTPStatus

import httpx
import pytest
from attrs import asdict
from bouncemarket.exceptions import GameError
from bouncemarket.game import client as game_client
from bouncemarket.game.account import AccountState, ShareHoldings, execution_cost, parse_account
from bouncemarket.game.client import buy_share, watch_game
from bouncemarket.game.events import decode_events
from bouncemarket.game.models import PlayerConfig
from hypothesis import given, settings
from hypothesis import strategies as st

_PLAYER = "00000000-0000-4000-8000-000000000001"


def _payload() -> dict[str, object]:
    """
    Build a synthetic numerical account response with identifying extension fields that must be discarded.

    Returns:
        dict[str, object]: Newly owned account wire data containing only synthetic identity markers.
    """
    return {
        "points": 9.25,
        "shares": {"left": 1, "right": 0, "private_extension": "synthetic-private-holding"},
        "spent": 0.75,
        "last_won": -0.2,
        "name": "synthetic-private-name",
        "player": _PLAYER,
    }


def test_account_projection_discards_identity_fields() -> None:
    """
    Retain only the requested numerical projection from a valid extended private payload.

    Returns:
        None: Numeric values survive and no identifying extension appears in the structured record or its serialization.
    """
    state = parse_account(json.dumps(_payload()).encode())
    assert state == AccountState(9.25, ShareHoldings(1, 0), 0.75, -0.2)
    assert set(asdict(state)) == {"points", "shares", "spent", "last_won"}
    assert "synthetic-private" not in repr(state) + json.dumps(asdict(state))
    assert _PLAYER not in repr(state) + json.dumps(asdict(state))


@pytest.mark.parametrize(
    "change",
    [
        {"points": -1},
        {"points": "9.0"},
        {"points": True},
        {"points": float("nan")},
        {"spent": float("inf")},
        {"spent": -0.5},
        {"last_won": None},
        {"shares": {"left": True, "right": 0}},
        {"shares": {"left": 0.5, "right": 0}},
        {"shares": {"left": -1, "right": 0}},
    ],
)
def test_invalid_account_fixture_is_sanitized(change: dict[str, object]) -> None:
    """
    Reject negative, nonfinite and coercible account fields without revealing payload contents.

    Args:
        change (dict[str, object]): Synthetic invalid field override.

    Returns:
        None: A bounded domain error contains neither the synthetic name nor bearer identifier.
    """
    with pytest.raises(GameError) as failure:
        parse_account(json.dumps({**_payload(), **change}).encode())
    assert "synthetic-private" not in str(failure.value) and _PLAYER not in str(failure.value)
    assert len(str(failure.value)) < 100


def test_account_wire_bounds_and_required_fields() -> None:
    """
    Reject incomplete and oversized account data before retaining a private payload.

    Returns:
        None: Positive and negative synthetic schema fixtures exercise the packaged account contract.
    """
    for wire in (b"{}", b"not-json", b"x" * (128 * 1024 + 1)):
        with pytest.raises(GameError):
            parse_account(wire)


@given(width=st.integers(min_value=1, max_value=150))
@settings(max_examples=20)
def test_account_callback_is_opt_in_and_preserves_chunk_order(width: int) -> None:
    """
    Keep the public iterator unchanged while delivering only explicitly requested numerical account updates.

    Args:
        width (int): Generated arbitrary wire chunk size.

    Returns:
        None: Default decoding drops private events, and opt-in decoding reports sanitized accounts in arrival order.
    """
    public = b'event: game\ndata: {"dropping":false,"betting_open":true,"prices":{"left":0.5,"right":0.5}}\n\n'
    wire = b"event: me\ndata: " + json.dumps(_payload()).encode() + b"\n\n" + public
    chunks = tuple(wire[index : index + width] for index in range(0, len(wire), width))
    observed: list[AccountState] = []
    records = list(decode_events(chunks, on_account=observed.append))
    assert len(records) == 1 and len(observed) == 1 and observed[0].points == 9.25
    assert list(decode_events(chunks)) == records
    assert "synthetic-private" not in repr(records) + repr(observed)


def test_invalid_account_event_does_not_break_public_stream(caplog: pytest.LogCaptureFixture) -> None:
    """
    Keep observing public frames after an invalid optional account update without leaking its payload.

    Args:
        caplog (pytest.LogCaptureFixture): Captured sanitized diagnostics.

    Returns:
        None: The malformed account is ignored, the public frame survives and no private value is logged.
    """
    wire = (
        b'event: me\ndata: {"points":"synthetic-private-value"}\n\n'
        b'event: game\ndata: {"dropping":false,"betting_open":true,"prices":{"left":0.5,"right":0.5}}\n\n'
    )
    accounts: list[AccountState] = []
    assert len(list(decode_events([wire], on_account=accounts.append))) == 1
    assert not accounts and "Ignored invalid numerical account update" in caplog.text
    assert "synthetic-private-value" not in caplog.text


def test_stream_forwards_numeric_projection_without_yielding_it() -> None:
    """
    Pass the optional account observer through the real HTTP/SSE path without changing public event limits.

    Returns:
        None: One numerical callback and one public state arrive through a caller-owned mock client.
    """
    wire = (
        b"event: me\ndata: "
        + json.dumps(_payload()).encode()
        + b'\n\nevent: game\ndata: {"dropping":false,"betting_open":true,"prices":{"left":0.5,"right":0.5}}\n\n'
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(HTTPStatus.OK, headers={"content-type": "text/event-stream"}, content=wire)
    )
    accounts: list[AccountState] = []
    with httpx.Client(transport=transport) as client:
        records = list(watch_game(PlayerConfig("https://example.test", _PLAYER), events=1, client=client, on_account=accounts.append))
        assert not client.is_closed
    assert len(records) == len(accounts) == 1


def test_one_share_charge_requires_cash_spend_and_holding_agreement() -> None:
    """
    Attribute execution charges only to a consistent one-share account transition.

    Returns:
        None: Price movement is captured, while round changes, concurrent buys and inconsistent cash remain unpriced.
    """
    before = AccountState(10.0, ShareHoldings(0, 0), 0.0, 0.0)
    after = AccountState(9.25, ShareHoldings(1, 0), 0.75, 0.0)
    assert execution_cost(before, after, "left") == 0.75
    assert execution_cost(before, after, "right") is None
    assert execution_cost(None, after, "left") is None
    assert execution_cost(before, AccountState(9.0, ShareHoldings(2, 0), 1.0, 0.0), "left") is None
    assert execution_cost(before, AccountState(9.0, ShareHoldings(1, 0), 0.75, 0.0), "left") is None
    assert execution_cost(after, before, "left") is None


def test_order_returns_only_projected_account_state() -> None:
    """
    Read the accepted order's bounded numerical receipt while discarding identifying response fields.

    Returns:
        None: The one request returns a typed account snapshot without closing the injected client.
    """
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Return one synthetic accepted-order account snapshot.

        Args:
            request (httpx.Request): Synthetic explicit one-share request.

        Returns:
            httpx.Response: Accepted response with a bounded extended account body.
        """
        calls.append(request)
        return httpx.Response(HTTPStatus.OK, json=_payload())

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        account = buy_share(PlayerConfig("https://example.test", _PLAYER), "left", client=client, account_metrics=True)
        assert not client.is_closed
    assert len(calls) == 1 and account == AccountState(9.25, ShareHoldings(1, 0), 0.75, -0.2)


@pytest.mark.parametrize("body", [b"{}", b"not-json", b"x" * (128 * 1024 + 1)])
def test_accepted_order_with_bad_optional_metrics_is_not_unknown(body: bytes, caplog: pytest.LogCaptureFixture) -> None:
    """
    Preserve confirmed acceptance when an optional numerical receipt is invalid or oversized.

    Args:
        body (bytes): Invalid synthetic accepted response body.
        caplog (pytest.LogCaptureFixture): Captured bounded diagnostics.

    Returns:
        None: The order is never retried and returns unavailable metrics rather than an unknown-order exception.
    """
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Accept one order with an unusable optional account body.

        Args:
            request (httpx.Request): Synthetic one-share request.

        Returns:
            httpx.Response: Accepted headers and a malformed numerical projection.
        """
        requests.append(request)
        return httpx.Response(HTTPStatus.OK, content=body)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert buy_share(PlayerConfig("https://example.test", _PLAYER), "left", client=client, account_metrics=True) is None
    assert len(requests) == 1 and "Order accepted but its numerical account update is unavailable" in caplog.text


def test_accepted_headers_with_interrupted_body_are_not_retried() -> None:
    """
    Keep a successful acknowledgement distinct from failure while reading its optional response body.

    Returns:
        None: Confirmed acceptance survives a synthetic body timeout and no second request is made.
    """

    class InterruptedBody(httpx.SyncByteStream):
        """
        Fail only after accepted response headers are available.
        """

        def __iter__(self) -> Iterator[bytes]:
            """
            Raise before yielding the optional body.

            Yields:
                bytes: One partial JSON fragment before the controlled response read fails.

            Raises:
                httpx.ReadTimeout: Synthetic body interruption after acceptance.
            """
            yield b"{"
            raise httpx.ReadTimeout("synthetic private body interruption")

    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Return accepted headers with an interrupted synthetic body.

        Args:
            request (httpx.Request): Synthetic one-share request.

        Returns:
            httpx.Response: Accepted response whose optional body times out.
        """
        requests.append(request)
        return httpx.Response(HTTPStatus.OK, stream=InterruptedBody())

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert buy_share(PlayerConfig("https://example.test", _PLAYER), "right", client=client, account_metrics=True) is None
    assert len(requests) == 1


def test_accepted_order_with_unreadable_optional_schema_remains_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep acknowledged order acceptance when local optional-metrics metadata cannot be read.

    Args:
        monkeypatch (pytest.MonkeyPatch): Controlled local account-schema read failure.

    Returns:
        None: Missing metrics return None and never turn accepted headers into an unknown or retried order.
    """

    def unavailable(data: bytes) -> AccountState:
        """
        Fail only the optional local projection step after accepted headers.

        Args:
            data (bytes): Bounded synthetic accepted-response body.

        Returns:
            AccountState: Never returned because the controlled metadata read fails.

        Raises:
            OSError: Synthetic local packaged-schema read failure.
        """
        raise OSError("synthetic unreadable account schema")

    monkeypatch.setattr(game_client, "parse_account", unavailable)
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Acknowledge one synthetic order before the optional local projection fails.

        Args:
            request (httpx.Request): Synthetic one-share request.

        Returns:
            httpx.Response: Valid accepted headers and account JSON.
        """
        requests.append(request)
        return httpx.Response(HTTPStatus.OK, json=_payload())

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert buy_share(PlayerConfig("https://example.test", _PLAYER), "right", client=client, account_metrics=True) is None
    assert len(requests) == 1
