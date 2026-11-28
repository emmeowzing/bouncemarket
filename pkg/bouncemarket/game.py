"""
Decode public SSE updates and submit explicit single-share player actions.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Generator, Iterable, Iterator
from importlib.resources import files
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID

import cattrs
import httpx
from attrs import field, frozen
from cattrs.errors import ClassValidationError
from jsonschema import Draft202012Validator, ValidationError

from bouncemarket.exceptions import GameError

__all__ = ["GameState", "MarketPrices", "PlayerConfig", "buy_share", "decode_events", "watch_game"]

_LOGGER = logging.getLogger(__name__)
_MAX_EVENT_BYTES = 128 * 1024


@frozen
class PlayerConfig:
    """
    Own an explicit server origin and an existing player's bearer identifier.

    Attributes:
        base_url (str): HTTPS game origin without a path, credentials, or query.
        player_id (str): Existing browser UUID; omitted from representations and logs.
    """

    base_url: str
    player_id: str = field(repr=False)

    def __attrs_post_init__(self) -> None:
        """
        Reject unsafe origins and missing or malformed player credentials.

        Returns:
            None: Validates this immutable configuration.

        Raises:
            GameError: If either configuration input is invalid.
        """
        try:
            origin = urlsplit(self.base_url)
            UUID(self.player_id)
        except ValueError as error:
            raise GameError("Use a valid HTTPS origin and an existing player UUID") from error
        if (
            origin.scheme != "https"
            or not origin.netloc
            or origin.username is not None
            or origin.password is not None
            or origin.path not in {"", "/"}
            or bool(origin.query)
            or bool(origin.fragment)
        ):
            raise GameError("Use an HTTPS origin without credentials, a query, or a path")


@frozen
class MarketPrices:
    """
    Represent the two public share prices.

    Attributes:
        left (float): Current left-side price in game points.
        right (float): Current right-side price in game points.
    """

    left: float
    right: float


@frozen
class GameState:
    """
    Project an update onto public modeling fields only.

    Attributes:
        dropping (bool): Whether the ball is falling.
        betting_open (bool): Whether player orders are currently accepted.
        prices (MarketPrices): Public marginal share prices.
        costs (MarketPrices | None): Current one-share costs, if supplied.
        frame (int | None): Server frame, if supplied during a drop.
        first_position (int | None): Frame corresponding to the first buffered position.
        positions (tuple[tuple[float, float], ...]): Buffered ball coordinates.
        last_bucket (Literal["left", "right"] | None): Previous settled side, if supplied.
    """

    dropping: bool
    betting_open: bool
    prices: MarketPrices
    costs: MarketPrices | None = None
    frame: int | None = None
    first_position: int | None = None
    positions: tuple[tuple[float, float], ...] = ()
    last_bucket: Literal["left", "right"] | None = None


def _parse_game(data: bytes) -> GameState:
    """
    Validate a public message and discard unrecognized fields.

    Args:
        data (bytes): Bounded assembled SSE data.

    Returns:
        GameState: Public geometry and prices without player records.

    Raises:
        GameError: If the public game message is malformed.
    """
    try:
        payload = json.loads(data)
        schema = json.loads(files("bouncemarket").joinpath("schemas/game.json").read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(payload)
        state = cattrs.structure(payload, GameState)
    except (ValueError, TypeError, KeyError, ClassValidationError, ValidationError) as error:
        raise GameError("Invalid public game update") from error

    # Finite values and bounded collections keep captured data usable for later modeling.
    prices: tuple[float, ...] = (state.prices.left, state.prices.right)
    if state.costs is not None:
        prices += (state.costs.left, state.costs.right)
    if (
        any(not math.isfinite(value) or not 0 <= value <= 1 for value in prices)
        or len(state.positions) > 4096
        or any(not math.isfinite(value) for point in state.positions for value in point)
        or (state.frame is not None and state.frame < 0)
        or (state.first_position is not None and state.first_position < 0)
    ):
        raise GameError("Invalid public game values")
    return state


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


def decode_events(chunks: Iterable[bytes]) -> Iterator[GameState]:
    """
    Incrementally decode bounded SSE records while dropping private event types.

    Args:
        chunks (Iterable[bytes]): HTTP response chunks, with arbitrary byte boundaries.

    Yields:
        GameState: Valid complete public game events in source order.

    Raises:
        GameError: If an event is oversized or a public game payload is invalid.
    """
    pending = bytearray()
    event_type = b"message"
    data: list[bytes] = []
    event_size = 0
    for chunk in chunks:
        pending.extend(chunk)
        while b"\n" in pending:
            line_bytes, _, rest = pending.partition(b"\n")
            pending = bytearray(rest)
            line = bytes(line_bytes).rstrip(b"\r")
            event_size += len(line)
            if event_size > _MAX_EVENT_BYTES:
                raise GameError("SSE event exceeds 128 KiB")
            if not line:
                if event_type == b"game" and data:
                    yield _parse_game(b"\n".join(data))
                event_type, data, event_size = b"message", [], 0
                continue
            key, separator, value = line.partition(b":")
            if not separator:
                continue
            value = value.removeprefix(b" ")
            if key == b"event":
                event_type = value
            elif key == b"data":
                data.append(value)
        if len(pending) + event_size > _MAX_EVENT_BYTES:
            raise GameError("SSE event exceeds 128 KiB")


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
