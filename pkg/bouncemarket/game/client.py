"""
Own bounded game transports and explicit single-share requests.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import closing
from http import HTTPStatus
from typing import Literal

import httpx

from bouncemarket.exceptions import GameError, OrderError, OrderFailureReason
from bouncemarket.game.account import MAX_ACCOUNT_BYTES, AccountState, parse_account
from bouncemarket.game.events import decode_events
from bouncemarket.game.models import GameState, PlayerConfig
from bouncemarket.latency import chunk_received

__all__ = ["watch_game", "buy_share"]

_LOGGER = logging.getLogger(__name__)
_MAX_ORDER_ERROR_BYTES = 4096
_ORDER_REASONS: dict[str, OrderFailureReason] = {
    "betting closed": "market_closed",
    "betting is closed": "market_closed",
    "betting not open": "market_closed",
    "betting is not open": "market_closed",
    "bets are closed": "market_closed",
    "market closed": "market_closed",
    "market is closed": "market_closed",
    "trading closed": "market_closed",
    "trading is closed": "market_closed",
    "not betting": "market_closed",
    "insufficient points": "insufficient_points",
    "not enough points": "insufficient_points",
    "insufficient funds": "insufficient_points",
    "not enough funds": "insufficient_points",
}


def _order_reason(response: httpx.Response) -> OrderFailureReason:
    """
    Project a bounded rejected-response body onto fixed non-sensitive reason categories.

    Unrecognized text, extra JSON fields, malformed encoding and unavailable bodies are discarded.

    Args:
        response (httpx.Response): Caller-owned non-timeout 4xx order response.

    Returns:
        OrderFailureReason: Recognized refusal category, or unavailable without echoing server data.
    """
    try:
        data = bytearray()
        for chunk in response.iter_bytes():
            if len(data) + len(chunk) > _MAX_ORDER_ERROR_BYTES:
                return "unavailable"
            data.extend(chunk)
        text = bytes(data).decode("utf-8").strip()
        try:
            payload = json.loads(text)
        except ValueError, RecursionError:
            payload = text
        message = payload.get("error") if isinstance(payload, dict) else payload
        if not isinstance(message, str):
            return "unavailable"
        normalized = " ".join(message.casefold().strip().rstrip(".").replace("_", " ").split())
        return _ORDER_REASONS.get(normalized, "unavailable")
    except httpx.HTTPError, OSError, UnicodeError:
        return "unavailable"


def _timed_chunks(response: httpx.Response, deadline: float) -> Iterator[bytes]:
    """
    Stop receiving at the deadline even when only private or heartbeat events arrive.

    Args:
        response (httpx.Response): Caller-owned streaming HTTP response.
        deadline (float): Absolute monotonic deadline; socket reads have a separate timeout.

    Yields:
        bytes: Available decoded HTTP chunks before the deadline.
    """
    for chunk in response.iter_bytes():
        if time.monotonic() >= deadline:
            return
        chunk_received()
        yield chunk


def watch_game(
    config: PlayerConfig,
    *,
    events: int = 10,
    seconds: float = 30.0,
    client: httpx.Client | None = None,
    on_account: Callable[[AccountState], None] | None = None,
) -> Generator[GameState]:
    """
    Read a bounded event stream for an existing player without placing orders.

    Args:
        config (PlayerConfig): Explicit origin and existing player credential.
        events (int): Maximum public events, between one and 1000000.
        seconds (float): Wall-clock budget, between one and 3600 seconds, plus read-timeout latency.
        client (httpx.Client | None): Optional caller-owned HTTP client.
        on_account (Callable[[AccountState], None] | None): Explicit numerical account observer; private events are otherwise discarded.

    Yields:
        GameState: Sanitized public game messages only.

    Raises:
        GameError: If limits, transport, or public events are invalid.
    """
    if not 1 <= events <= 1000000 or not math.isfinite(seconds) or not 1 <= seconds <= 3600:
        raise GameError("Use 1-1000000 events and 1-3600 seconds")
    owned = client is None
    transport = client if client is not None else httpx.Client(trust_env=False)
    started = time.monotonic()
    _LOGGER.info("Starting bounded public game stream: events=%d seconds=%.0f", events, seconds)
    try:
        with transport.stream(
            "GET",
            f"{config.base_url.rstrip('/')}/events",
            params={"player": config.player_id},
            timeout=min(10.0, seconds),
            follow_redirects=False,
        ) as response:
            response.raise_for_status()
            if response.headers.get("content-type", "").split(";", 1)[0].strip() != "text/event-stream":
                raise GameError("Expected a server-sent event stream")
            with closing(decode_events(_timed_chunks(response, started + seconds), on_account=on_account)) as decoded:
                for count, state in enumerate(decoded, start=1):
                    yield state
                    if count >= events or time.monotonic() - started >= seconds:
                        break
    except httpx.HTTPError as error:
        raise GameError("Game stream ended or was unavailable; reconnect explicitly") from error
    finally:
        if owned:
            transport.close()
        _LOGGER.info("Closed public game stream")


def buy_share(
    config: PlayerConfig,
    side: Literal["left", "right"],
    *,
    client: httpx.Client | None = None,
    account_metrics: bool = False,
) -> AccountState | None:
    """
    Submit exactly one explicit one-share order without an automatic retry.

    Args:
        config (PlayerConfig): Explicit origin and existing player credential.
        side (Literal["left", "right"]): Side chosen by the player.
        client (httpx.Client | None): Optional caller-owned HTTP client.
        account_metrics (bool): Explicit opt-in to a numerical account receipt; default discards the private response body.

    Returns:
        AccountState | None: Requested accepted-order account projection, or None when disabled or its response could not be read.
            No name, credential or raw response is retained. A missing projection does not undo confirmed acceptance.

    Raises:
        GameError: If the selected side is invalid.
        OrderError: If the server refused the order or its outcome is unknown; status and safe classification are retained.
    """
    if side not in {"left", "right"}:
        raise GameError("Choose left or right")
    owned = client is None
    transport = client if client is not None else httpx.Client(trust_env=False)
    account = None
    accepted = False
    _LOGGER.info("Submitting one explicit %s share order", side)
    try:
        # A lost response can follow an accepted order, so transport failures never retry.
        with transport.stream(
            "POST",
            f"{config.base_url.rstrip('/')}/buy",
            json={"player": config.player_id, "side": side, "frame": None},
            timeout=10.0,
            follow_redirects=False,
        ) as response:
            # Read rejection metadata while the response is still open, but never expose arbitrary private response text.
            if response.is_error and response.status_code != HTTPStatus.REQUEST_TIMEOUT and response.is_client_error:
                raise OrderError(response.status_code, rejected=True, reason=_order_reason(response))
            response.raise_for_status()
            accepted = True
            if account_metrics:
                try:
                    data = bytearray()
                    for chunk in response.iter_bytes():
                        if len(data) + len(chunk) > MAX_ACCOUNT_BYTES:
                            raise GameError("Account update exceeds 128 KiB")
                        data.extend(chunk)
                    account = parse_account(bytes(data))
                except GameError, httpx.HTTPError, OSError:
                    _LOGGER.warning("Order accepted but its numerical account update is unavailable; awaiting the next stream snapshot")
    except httpx.HTTPStatusError as error:
        raise OrderError(error.response.status_code, rejected=False) from error
    except httpx.HTTPError as error:
        if not accepted:
            raise OrderError(None, rejected=False) from error
        _LOGGER.warning("Order accepted but the response stream did not close cleanly; no retry was made")
    finally:
        if owned:
            transport.close()
    _LOGGER.info("Server accepted one %s share order", side)
    return account
