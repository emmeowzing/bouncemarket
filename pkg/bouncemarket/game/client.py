"""
Own bounded game transports and explicit single-share requests.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Generator, Iterator
from typing import Literal

import httpx

from bouncemarket.exceptions import GameError
from bouncemarket.game.events import decode_events
from bouncemarket.game.models import GameState, PlayerConfig

__all__ = ["watch_game", "buy_share"]

_LOGGER = logging.getLogger(__name__)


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
        yield chunk


def watch_game(
    config: PlayerConfig,
    *,
    events: int = 10,
    seconds: float = 30.0,
    client: httpx.Client | None = None,
) -> Generator[GameState]:
    """
    Read a bounded event stream for an existing player without placing orders.

    Args:
        config (PlayerConfig): Explicit origin and existing player credential.
        events (int): Maximum public events, between one and 1000000.
        seconds (float): Wall-clock budget, between one and 3600 seconds, plus read-timeout latency.
        client (httpx.Client | None): Optional caller-owned HTTP client.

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
            for count, state in enumerate(decode_events(_timed_chunks(response, started + seconds)), start=1):
                yield state
                if count >= events or time.monotonic() - started >= seconds:
                    break
    except httpx.HTTPError as error:
        raise GameError("Game stream ended or was unavailable; reconnect explicitly") from error
    finally:
        if owned:
            transport.close()
        _LOGGER.info("Closed public game stream")


def buy_share(config: PlayerConfig, side: Literal["left", "right"], *, client: httpx.Client | None = None) -> None:
    """
    Submit exactly one explicit one-share order without an automatic retry.

    Args:
        config (PlayerConfig): Explicit origin and existing player credential.
        side (Literal["left", "right"]): Side chosen by the player.
        client (httpx.Client | None): Optional caller-owned HTTP client.

    Returns:
        None: The server accepted the order; no private response body is retained.

    Raises:
        GameError: If input is invalid or the order was rejected or its outcome is unknown.
    """
    if side not in {"left", "right"}:
        raise GameError("Choose left or right")
    owned = client is None
    transport = client if client is not None else httpx.Client(trust_env=False)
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
            response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise GameError("Order was rejected by the server; refresh before another action") from error
    except httpx.HTTPError as error:
        raise GameError("Order outcome is unknown; check the game before retrying") from error
    finally:
        if owned:
            transport.close()
    _LOGGER.info("Server accepted one %s share order", side)
