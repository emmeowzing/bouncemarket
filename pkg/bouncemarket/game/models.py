"""
Define public game state and explicit player configuration.
"""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID

from attrs import field, frozen

from bouncemarket.exceptions import GameError

__all__ = ["PlayerConfig", "MarketPrices", "GameState"]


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
