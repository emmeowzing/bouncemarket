"""
Verify continuous read ownership, reconnection limits and callback failure propagation without live game access.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from http import HTTPStatus
from pathlib import Path

import httpx
import pytest
from bouncemarket.exceptions import GameError
from bouncemarket.game import capture
from bouncemarket.game.account import AccountState, ShareHoldings
from bouncemarket.game.automation import AutomaticBuyer, PurchasePolicy
from bouncemarket.game.board import parse_board
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.trajectories.serialization import load_trajectory

_CONFIG = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")


@pytest.mark.parametrize("interrupted", [False, True])
def test_reconnections_preserve_drop_identity_and_purchase_limits(
    tmp_path: Path, board_payload: dict[str, object], monkeypatch: pytest.MonkeyPatch, interrupted: bool
) -> None:
    """
    Continue one complete drop over a clean or interrupted read while keeping the same one-share limit.

    Args:
        tmp_path (Path): Owned synthetic capture output.
        board_payload (dict[str, object]): Three-frame synthetic geometry.
        monkeypatch (pytest.MonkeyPatch): Scripted connections and nonblocking backoff.
        interrupted (bool): Raise a transient transport error instead of returning cleanly.

    Returns:
        None: Both connections close, one complete drop is retained, and reconnection creates zero extra purchase allowances.
    """
    calls: list[PlayerConfig] = []
    closed: list[int] = []
    delays: list[float] = []
    prices = MarketPrices(0.5, 0.5)
    method = ForecastMethod("selected", lambda item, frame: ForecastValue(0.99), (), (), "synthetic", "fixed", "Fixed")
    buyer = AutomaticBuyer(_CONFIG, method, 2, 2, policy=PurchasePolicy(shares_per_round=1), dry_run=True)

    def watch(config: PlayerConfig, *, events: int, seconds: float) -> Generator[GameState]:
        """
        Split the same physical drop across two bounded public connections.

        Args:
            config (PlayerConfig): Unchanged synthetic account.
            events (int): Bounded event allowance.
            seconds (float): Bounded connection allowance.

        Yields:
            GameState: Initial launch, continued motion and one settlement.

        Raises:
            GameError: For the selected synthetic transient interruption.
        """
        calls.append(config)
        connection = len(calls)
        assert events == 100000 and 0 < seconds <= 3600 and connection <= 2
        try:
            if connection == 1:
                yield GameState(False, True, prices)
                yield GameState(True, True, prices, frame=2, first_position=0, positions=((50, 0), (51, 80), (52, 158)), costs=prices)
                if interrupted:
                    raise GameError("Synthetic stream failure") from httpx.ReadError("Synthetic read interruption")
                return
            yield GameState(True, True, prices, frame=3, first_position=3, positions=((53, 158),), costs=prices)
            yield GameState(False, True, prices, last_bucket="right")
        finally:
            closed.append(connection)

    monkeypatch.setattr(capture, "fetch_board", lambda origin: parse_board(board_payload))
    monkeypatch.setattr(capture, "watch_game", watch)
    monkeypatch.setattr(time, "sleep", delays.append)
    assert (
        capture.capture_rounds(_CONFIG, tmp_path, rounds=1, seconds=None, reconnect=True, on_market=buyer.observe, on_result=buyer.settle)
        == 1
    )
    records = tuple(load_trajectory(path) for path in tmp_path.glob("round-*.json"))
    assert len(records) == 1 and records[0].complete and len(records[0].samples) == 4
    summary = buyer.summary()
    assert summary.hypothetical is not None and summary.hypothetical.share_attempts == 1
    assert calls == [_CONFIG, _CONFIG] and closed == [1, 2] and delays == [1.0]


@pytest.mark.parametrize("status", [HTTPStatus.BAD_REQUEST, HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN])
def test_permanent_http_errors_propagate_without_reconnection(monkeypatch: pytest.MonkeyPatch, status: HTTPStatus) -> None:
    """
    Keep unsupported credentials and requests outside the transient retry policy.

    Args:
        monkeypatch (pytest.MonkeyPatch): One failing HTTP read and forbidden delay.
        status (HTTPStatus): Permanent HTTP response classification.

    Returns:
        None: The original sanitized error is returned after exactly one attempt.
    """
    calls: list[bool] = []
    request = httpx.Request("GET", "https://example.test/events")
    response = httpx.Response(status, request=request)
    cause = httpx.HTTPStatusError("Synthetic status", request=request, response=response)

    def watch(config: PlayerConfig, *, events: int, seconds: float) -> Generator[GameState]:
        """
        Reject a public connection with an explicit permanent HTTP response.

        Args:
            config (PlayerConfig): Synthetic existing account.
            events (int): Event bound.
            seconds (float): Connection bound.

        Yields:
            GameState: No updates because admission fails.

        Raises:
            GameError: Always, preserving the permanent HTTP cause.
        """
        calls.append(True)
        raise GameError("Synthetic permanent failure") from cause
        yield GameState(False, False, MarketPrices(0.5, 0.5))

    monkeypatch.setattr(capture, "watch_game", watch)
    monkeypatch.setattr(time, "sleep", lambda delay: pytest.fail("Permanent rejection was retried"))
    with pytest.raises(GameError, match="permanent"):
        next(capture._watch_updates(_CONFIG, seconds=None, reconnect=True, on_account=None))
    assert len(calls) == 1


def test_account_callback_transport_error_is_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Distinguish a caller callback failure from a transport failure even when their exception causes match.

    Args:
        monkeypatch (pytest.MonkeyPatch): Controlled account callback and read generator.

    Returns:
        None: The callback's error escapes without opening another connection.
    """
    calls: list[bool] = []

    def account(state: AccountState) -> None:
        """
        Fail a numerical observer before any public update is returned.

        Args:
            state (AccountState): Synthetic numerical account.

        Returns:
            None: Never returns in this failure case.

        Raises:
            GameError: Controlled caller failure with a transport-shaped cause.
        """
        raise GameError("Synthetic stream failure") from httpx.ReadError("Synthetic read interruption")

    def watch(config: PlayerConfig, *, events: int, seconds: float, on_account: Callable[[AccountState], None]) -> Generator[GameState]:
        """
        Forward the account observation at the same boundary as the real stream decoder.

        Args:
            config (PlayerConfig): Synthetic account.
            events (int): Event allowance.
            seconds (float): Connection allowance.
            on_account (Callable[[AccountState], None]): Caller-owned numerical observer.

        Yields:
            GameState: Unreachable after the observer failure.
        """
        calls.append(True)
        assert len(calls) == 1, "Callback failure opened a second connection"
        on_account(AccountState(10, ShareHoldings(0, 0), 0, 0))
        yield GameState(False, False, MarketPrices(0.5, 0.5))

    monkeypatch.setattr(capture, "watch_game", watch)
    monkeypatch.setattr(time, "sleep", lambda delay: None)
    with pytest.raises(GameError, match="Synthetic"):
        next(capture._watch_updates(_CONFIG, seconds=None, reconnect=True, on_account=account))
    assert len(calls) == 1


def test_generator_close_transport_error_never_reopens_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve caller cancellation when closing a read raises its own transport-shaped exception.

    Args:
        monkeypatch (pytest.MonkeyPatch): Controlled read and teardown failure.

    Returns:
        None: Closing the owned generator fails honestly and opens zero replacement connections.
    """
    calls: list[bool] = []

    def watch(config: PlayerConfig, *, events: int, seconds: float) -> Generator[GameState]:
        """
        Raise a cleanup error after the owner explicitly closes its first observation.

        Args:
            config (PlayerConfig): Synthetic existing account.
            events (int): Event allowance.
            seconds (float): Connection allowance.

        Yields:
            GameState: One public idle update.

        Raises:
            GameError: During owned stream cleanup.
        """
        calls.append(True)
        assert len(calls) == 1, "Cancellation reopened the stream"
        try:
            yield GameState(False, True, MarketPrices(0.5, 0.5))
        finally:
            raise GameError("Synthetic stream failure") from httpx.ReadError("Synthetic read interruption")

    monkeypatch.setattr(capture, "watch_game", watch)
    monkeypatch.setattr(time, "sleep", lambda delay: None)
    updates = capture._watch_updates(_CONFIG, seconds=None, reconnect=True, on_account=None)
    next(updates)
    with pytest.raises(GameError, match="Synthetic"):
        updates.close()
    assert len(calls) == 1


def test_one_second_budget_opens_its_first_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep a valid minimum deadline from disappearing during initial monotonic-clock bookkeeping.

    Args:
        monkeypatch (pytest.MonkeyPatch): Advancing clock and one bounded empty connection.

    Returns:
        None: The first connection receives the valid one-second allowance.
    """
    now = [0.0]
    budgets: list[float] = []

    def clock() -> float:
        """
        Advance a small deterministic scheduling interval per observation.

        Returns:
            float: Next explicit clock reading.
        """
        now[0] += 0.01
        return now[0]

    def watch(config: PlayerConfig, *, events: int, seconds: float) -> Generator[GameState]:
        """
        Exhaust the supplied clock allowance without returning a game observation.

        Args:
            config (PlayerConfig): Synthetic existing account.
            events (int): Event allowance.
            seconds (float): Connection allowance.

        Yields:
            GameState: No public observations in this deterministic budget check.
        """
        budgets.append(seconds)
        now[0] += seconds
        return
        yield GameState(False, False, MarketPrices(0.5, 0.5))

    monkeypatch.setattr(time, "monotonic", clock)
    monkeypatch.setattr(capture, "watch_game", watch)
    assert list(capture._watch_updates(_CONFIG, seconds=1, reconnect=True, on_account=None)) == []
    assert budgets == [1.0]


@pytest.mark.parametrize("transient_http", [False, True])
def test_reconnect_deadline_includes_backoff_and_protocol_errors_stay_fatal(monkeypatch: pytest.MonkeyPatch, transient_http: bool) -> None:
    """
    Apply an overall deadline across transient HTTP retries while leaving malformed protocol errors terminal.

    Args:
        monkeypatch (pytest.MonkeyPatch): Explicit clock, scripted read failures and deterministic interruptible waits.
        transient_http (bool): Return a retryable unavailable response instead of an uncaused protocol failure.

    Returns:
        None: Transient reconnect waits exhaust the original deadline; invalid protocol opens only one connection.
    """
    now = [0.0]
    budgets: list[float] = []
    delays: list[float] = []
    cause = None
    if transient_http:
        request = httpx.Request("GET", "https://example.test/events")
        response = httpx.Response(HTTPStatus.SERVICE_UNAVAILABLE, request=request)
        cause = httpx.HTTPStatusError("Synthetic transient response", request=request, response=response)

    def wait(delay: float) -> None:
        """
        Advance the same explicit deadline clock without a real wait.

        Args:
            delay (float): Owner-selected retry delay.

        Returns:
            None: Records and consumes the selected retry allowance.
        """
        delays.append(delay)
        now[0] += delay

    def watch(config: PlayerConfig, *, events: int, seconds: float) -> Generator[GameState]:
        """
        Fail a synthetic read before receiving an update.

        Args:
            config (PlayerConfig): Synthetic account without live access.
            events (int): Connection event bound.
            seconds (float): Remaining connection allowance.

        Yields:
            GameState: No observations because the controlled read fails.

        Raises:
            GameError: The selected transport status or protocol failure.
        """
        budgets.append(seconds)
        raise GameError("Synthetic malformed protocol") from cause
        yield GameState(False, False, MarketPrices(0.5, 0.5))

    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", wait)
    monkeypatch.setattr(capture, "watch_game", watch)
    updates = capture._watch_updates(_CONFIG, seconds=2, reconnect=True, on_account=None)
    if transient_http:
        assert list(updates) == [] and budgets == [2.0, 1.0] and delays == [1.0, 1.0] and now[0] == 2
    else:
        with pytest.raises(GameError, match="malformed"):
            next(updates)
        assert budgets == [2.0] and not delays
