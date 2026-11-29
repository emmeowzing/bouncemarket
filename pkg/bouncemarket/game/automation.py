"""
Bound explicitly invoked one-share automation using the packaged or caller-selected CPU model.
"""

from __future__ import annotations

import json
import logging
import math
from typing import TYPE_CHECKING, Literal

from attrs import define, field

from bouncemarket.game.client import buy_share
from bouncemarket.learning.inference import predict_probability
from bouncemarket.studies.live.predictors import ForecastMethod

if TYPE_CHECKING:
    from typing import TextIO

    from bouncemarket.game.models import GameState, PlayerConfig
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["AutomaticBuyer"]

_LOGGER = logging.getLogger(__name__)


@define
class AutomaticBuyer:
    """
    Own explicit game-point order limits and never retry an attempted drop.

    Attributes:
        config (PlayerConfig): Existing player's explicit origin and credential, excluded from representations.
        model (PathClassifier | ForecastMethod): Fixed CPU weights or a shared native-hypothesis predictor selected before the session.
        max_orders (int): Maximum one-share attempts across all drops.
        max_points (float): Worst-case reservation budget, one full game point per attempt.
        minimum_edge (float): Required model probability minus quoted one-share cost.
        attempted (set[str]): Drop identities whose order was attempted, including unknown outcomes.
        orders (int): Attempt count reserved before each request.
        stream (TextIO | None): Caller-owned public audit sink for attempts and outcomes, never player credentials.
    """

    config: PlayerConfig = field(repr=False)
    model: PathClassifier | ForecastMethod = field(repr=False)
    max_orders: int
    max_points: float
    minimum_edge: float = 0.05
    attempted: set[str] = field(factory=set)
    orders: int = 0
    stream: TextIO | None = field(default=None, repr=False)

    def __attrs_post_init__(self) -> None:
        """
        Reject unbounded or invalid game-point authorization before opening a stream.

        Returns:
            None: Confirms finite explicit order and worst-case point budgets.

        Raises:
            ValueError: If limits or the probability edge are outside the supported domain.
        """
        if (
            not 1 <= self.max_orders <= 100
            or not math.isfinite(self.max_points)
            or not 1 <= self.max_points <= 100
            or not math.isfinite(self.minimum_edge)
            or not 0 < self.minimum_edge < 1
        ):
            raise ValueError("Authorize 1-100 one-share attempts, 1-100 worst-case game points and a positive probability edge below one")

    def observe(self, trajectory: Trajectory, frame: int, state: GameState) -> None:
        """
        Submit at most one favorable one-share attempt per drop while retaining worst-case budget ownership.

        Args:
            trajectory (Trajectory): Current caller-owned observation prefix.
            frame (int): Announced server cutoff, excluding future buffered coordinates.
            state (GameState): Same update's public order-admission status and actual one-share costs.

        Returns:
            None: Abstains or reserves one full point before a single order request; no action is retried.

        Raises:
            ValueError: If a forecast or quote is invalid.
            GameError: If the single order fails or has an unknown outcome; the reserved attempt remains consumed.
        """
        if (
            not state.dropping
            or not state.betting_open
            or state.costs is None
            or trajectory.round_id in self.attempted
            or self.orders >= self.max_orders
            or self.orders + 1 > self.max_points
        ):
            return
        costs = state.costs
        if any(not math.isfinite(cost) or not 0 <= cost <= 1 for cost in (costs.left, costs.right)):
            raise ValueError("Automatic orders require finite one-share costs between zero and one game point")
        lower = upper = None
        if isinstance(self.model, ForecastMethod):
            value = self.model.predict(trajectory, frame)
            probability = value.probability_right
            if probability is None:
                self._record(
                    {"event": "order_abstention", "round_id": trajectory.round_id, "frame": frame, "reason": value.unavailable_reason}
                )
                return
            lower, upper = value.lower, value.upper
        else:
            probability = predict_probability(self.model, trajectory, frame)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Automatic orders require a finite probability between zero and one")
        left = 1 - (upper if upper is not None else probability) - costs.left
        right = (lower if lower is not None else probability) - costs.right
        if max(left, right) < self.minimum_edge:
            return
        side: Literal["left", "right"] = "left" if left > right else "right"

        # A failed response may follow acceptance; reserve the attempt and full-point budget before any transport effect.
        self.attempted.add(trajectory.round_id)
        self.orders += 1
        event: dict[str, object] = {
            "event": "order_attempt",
            "round_id": trajectory.round_id,
            "frame": frame,
            "side": side,
            "probability_right": probability,
            "conditional_lower_right": lower,
            "conditional_upper_right": upper,
            "quoted_cost": costs.left if side == "left" else costs.right,
            "attempt": self.orders,
            "reserved_points": self.orders,
        }
        self._record(event)
        _LOGGER.info("Reserved one automatic %s share attempt, %d/%d attempts used", side, self.orders, self.max_orders)
        from bouncemarket.exceptions import GameError

        try:
            buy_share(self.config, side)
        except GameError:
            self._record(dict(event, event="order_failed_or_unknown"))
            raise
        self._record(dict(event, event="order_accepted"))

    def _record(self, event: dict[str, object]) -> None:
        """
        Flush one bounded public decision event without changing caller-owned evidence.

        Args:
            event (dict[str, object]): Public quote, decision and attempt metadata only.

        Returns:
            None: Appends and flushes the event when an explicit audit stream was supplied.
        """
        if self.stream is not None:
            self.stream.write(json.dumps(event, allow_nan=False) + "\n")
            self.stream.flush()
