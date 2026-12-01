"""
Validate and decode bounded public server-sent events.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Generator, Iterable
from importlib.resources import files

import cattrs
from cattrs.errors import ClassValidationError
from jsonschema import Draft202012Validator, ValidationError

from bouncemarket.exceptions import GameError
from bouncemarket.game.account import AccountState, parse_account
from bouncemarket.game.models import GameState
from bouncemarket.latency import chunk_timestamp, processing_frame, processing_stage

__all__ = ["decode_events"]


_MAX_EVENT_BYTES = 128 * 1024
_LOGGER = logging.getLogger(__name__)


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


def decode_events(chunks: Iterable[bytes], *, on_account: Callable[[AccountState], None] | None = None) -> Generator[GameState]:
    """
    Decode public records and optionally deliver only the requested numerical account projection.

    Args:
        chunks (Iterable[bytes]): HTTP response chunks, with arbitrary byte boundaries.
        on_account (Callable[[AccountState], None] | None): Numeric account observer; absent means private events are discarded.

    Yields:
        GameState: Valid complete public game events in source order.

    Raises:
        GameError: If an event is oversized or a public game payload is invalid.
    """
    pending = bytearray()
    event_type = b"message"
    data: list[bytes] = []
    event_size = 0
    event_started_ns: int | None = None
    for chunk in chunks:
        received_ns = chunk_timestamp()
        if event_started_ns is None and chunk:
            event_started_ns = received_ns
        pending.extend(chunk)
        while b"\n" in pending:
            if event_started_ns is None:
                event_started_ns = received_ns
            line_bytes, _, rest = pending.partition(b"\n")
            pending = bytearray(rest)
            line = bytes(line_bytes).rstrip(b"\r")
            event_size += len(line)
            if event_size > _MAX_EVENT_BYTES:
                raise GameError("SSE event exceeds 128 KiB")
            if not line:
                if event_type == b"game" and data:
                    # The generator owns the frame through its synchronous caller's tracker/decision callback.
                    with processing_frame(event_started_ns) as trace:
                        with processing_stage("Decode and validate public update"):
                            state = _parse_game(b"\n".join(data))
                            if trace is not None:
                                trace.frame = state.frame
                        yield state
                elif event_type == b"me" and data and on_account is not None:
                    # An invalid account projection must not turn an accepted order into an unknown outcome.
                    try:
                        account = parse_account(b"\n".join(data))
                    except GameError:
                        _LOGGER.warning("Ignored invalid numerical account update; waiting for the next valid server snapshot")
                    else:
                        on_account(account)
                event_type, data, event_size = b"message", [], 0
                event_started_ns = None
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
