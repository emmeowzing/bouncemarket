"""
Validate the observed public board protocol without retaining player data.
"""

from __future__ import annotations

import json
import logging
import math
from importlib.resources import files
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import cattrs
import httpx
from attrs import frozen
from jsonschema import Draft202012Validator, ValidationError

from bouncemarket.exceptions import BoardError

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["Board", "fetch_board", "parse_board"]

_LOGGER = logging.getLogger(__name__)
_MAX_BOARD_BYTES = 128 * 1024


@frozen
class Board:
    """
    Retain public geometry in the units supplied by the server.

    Attributes:
        width (float): Board width.
        height (float): Board height.
        ball_r (float): Physics ball radius, distinct from its drawn radius.
        pin_r (float): Pin radius.
        last_row_y (float): Vertical position of the last pin row.
        pins (tuple[tuple[float, float], ...]): Pin centers in server order.
        wall_slant (float): Horizontal wall inset across the board height.
        countdown_seconds (float): Delay between rounds.
    """

    width: float
    height: float
    ball_r: float
    pin_r: float
    last_row_y: float
    pins: tuple[tuple[float, float], ...]
    wall_slant: float
    countdown_seconds: float

    def __attrs_post_init__(self) -> None:
        """
        Enforce finite physical geometry at the immutable model's owning boundary.

        Returns:
            None: Validates scalar and pin-coordinate invariants.

        Raises:
            BoardError: If geometry is nonfinite or exceeds its physical dimensions.
        """
        numbers = (self.width, self.height, self.ball_r, self.pin_r, self.last_row_y, self.wall_slant, self.countdown_seconds)
        if not all(math.isfinite(value) for value in numbers) or any(not math.isfinite(value) for pin in self.pins for value in pin):
            raise BoardError("Board geometry must contain finite numbers")
        if (
            min(self.width, self.height, self.ball_r, self.pin_r) <= 0
            or max(self.width, self.height) > 100000
            or not 0 <= self.last_row_y <= self.height
            or not 0 <= self.wall_slant * 2 < self.width
            or self.countdown_seconds < 0
            or self.ball_r * 2 >= min(self.width, self.height)
            or len(self.pins) > 10000
            or any(x < 0 or x > self.width or y < 0 or y > self.height for x, y in self.pins)
        ):
            raise BoardError("Board geometry exceeds its dimensions")


def parse_board(payload: Mapping[str, object]) -> Board:
    """
    Validate geometry before constructing an immutable board.

    Args:
        payload (Mapping[str, object]): Decoded response, which remains caller-owned.

    Returns:
        Board: Validated public geometry; unrecognized extension fields are ignored.

    Raises:
        BoardError: If required geometry is malformed or outside its domain.
    """
    schema = json.loads(files("bouncemarket").joinpath("schemas/board.json").read_text(encoding="utf-8"))
    try:
        Draft202012Validator(schema).validate(payload)
    except ValidationError as error:
        # Report the failing field only; a response can contain unexpected private data.
        location = ".".join(str(part) for part in error.absolute_path) or "root"
        raise BoardError(f"Invalid board field: {location}") from error

    try:
        return cattrs.structure(payload, Board)
    except cattrs.ClassValidationError as error:
        raise BoardError("Invalid board geometry") from error


def fetch_board(base_url: str, *, client: httpx.Client | None = None) -> Board:
    """
    Read one public board response using bounded, credential-free HTTP.

    Args:
        base_url (str): Explicit HTTPS game origin, without credentials, query, or path.
        client (httpx.Client | None): Optional caller-owned client for transport injection.

    Returns:
        Board: Validated board geometry.

    Raises:
        BoardError: If the origin, HTTP response, JSON, or geometry is invalid.
    """
    origin = urlsplit(base_url)
    if (
        origin.scheme != "https"
        or not origin.netloc
        or origin.username is not None
        or origin.password is not None
        or origin.path not in {"", "/"}
        or bool(origin.query)
        or bool(origin.fragment)
    ):
        raise BoardError("Use an HTTPS origin without credentials, a query, or a path")

    # The owned client ignores ambient proxies and credentials and never follows redirects.
    owned = client is None
    transport = client if client is not None else httpx.Client(trust_env=False)
    _LOGGER.info("Reading public board geometry")
    try:
        with transport.stream("GET", f"{base_url.rstrip('/')}/board", timeout=10.0, follow_redirects=False) as response:
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                if len(body) + len(chunk) > _MAX_BOARD_BYTES:
                    raise BoardError("Board response exceeds 128 KiB")
                body.extend(chunk)
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise BoardError("Board response must be a JSON object")
        board = parse_board(payload)
    except (httpx.HTTPError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise BoardError("Could not read a valid public board response") from error
    finally:
        if owned:
            transport.close()

    _LOGGER.info("Validated board with %d pins", len(board.pins))
    return board
