"""
Commit causal forecasts beside public executable quotes and the actual betting-open boundary.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import cattrs
from attrs import define, field, frozen

from bouncemarket.learning.inference import predict_probability
from bouncemarket.studies.live.predictors import ForecastMethod

if TYPE_CHECKING:
    from typing import TextIO

    from bouncemarket.game.models import GameState
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["MarketQuote", "MarketRecorder"]


@frozen
class MarketQuote:
    """
    Preserve one public quote and fixed-model decision before settlement.

    Attributes:
        round_id (str): Independent capture identity.
        frame (int): Announced causal frame cutoff.
        seconds (float): Motion time since launch.
        received_seconds (float): Local monotonic receipt time within the capture.
        probability_right (float): Fixed neural probability, not an asserted calibrated bound.
        left_price (float): Displayed marginal left price.
        right_price (float): Displayed marginal right price.
        left_cost (float | None): Actual quoted one-share left cost, if supplied.
        right_cost (float | None): Actual quoted one-share right cost, if supplied.
        betting_open (bool): Actual server admission status at this observation.
        pick (str | None): Positive predicted-net-value side while open, otherwise abstention.
        model_sha256 (str): Exact issued model revision, empty for callers without a portable artifact.
        lower_right (float | None): Issued conservative right endpoint, absent for the basic point classifier.
        upper_right (float | None): Corresponding issued upper endpoint.
    """

    round_id: str
    frame: int
    seconds: float
    received_seconds: float
    probability_right: float
    left_price: float
    right_price: float
    left_cost: float | None
    right_cost: float | None
    betting_open: bool
    pick: str | None
    model_sha256: str = ""
    lower_right: float | None = None
    upper_right: float | None = None


@define
class MarketRecorder:
    """
    Own quote commitment without submitting or retrying player orders.

    Attributes:
        model (PathClassifier | ForecastMethod): CPU weights or one shared memoized native predictor fixed before this sample.
        stream (TextIO): Caller-owned exclusive audit stream.
    """

    model: PathClassifier | ForecastMethod
    stream: TextIO = field(repr=False)

    def observe(self, trajectory: Trajectory, frame: int, state: GameState) -> MarketQuote | None:
        """
        Compare probability with executable cost only while the actual market is open.

        Args:
            trajectory (Trajectory): Current public prefix snapshot; future buffered positions remain excluded.
            frame (int): Announced server frame.
            state (GameState): Same update's public prices, one-share costs and admission status.

        Returns:
            MarketQuote | None: Flushed causal quote, or None for a recorded abstention; no later outcome is consulted.
        """
        if isinstance(self.model, ForecastMethod):
            value = self.model.predict(trajectory, frame)
            probability = value.probability_right
        else:
            value = None
            probability = predict_probability(self.model, trajectory, frame)
        if probability is None:
            self.stream.write(
                json.dumps(
                    {
                        "event": "quote_abstention",
                        "round_id": trajectory.round_id,
                        "frame": frame,
                        "reason": value.unavailable_reason if value is not None else "Unavailable forecast",
                    },
                    allow_nan=False,
                )
                + "\n"
            )
            self.stream.flush()
            return None
        left_cost = state.costs.left if state.costs is not None else None
        right_cost = state.costs.right if state.costs is not None else None
        pick = None
        if state.betting_open and left_cost is not None and right_cost is not None:
            lower = value.lower if value is not None and value.lower is not None else probability
            upper = value.upper if value is not None and value.upper is not None else probability
            left_value, right_value = 1 - upper - left_cost, lower - right_cost
            if max(left_value, right_value) > 0:
                pick = "left" if left_value > right_value else "right"
        quote = MarketQuote(
            trajectory.round_id,
            frame,
            frame / trajectory.fps,
            trajectory.arrivals[-1].received_seconds,
            probability,
            state.prices.left,
            state.prices.right,
            left_cost,
            right_cost,
            state.betting_open,
            pick,
            self.model.source_sha256 if isinstance(self.model, ForecastMethod) else "",
            value.lower if value is not None else None,
            value.upper if value is not None else None,
        )
        event: dict[str, object] = {"event": "quote_forecast", "quote": cattrs.unstructure(quote)}
        if value is not None and value.hypotheses is not None:
            event["native_hypotheses"] = cattrs.unstructure(value.hypotheses)
            event["operational_lower_right"] = value.lower
            event["operational_upper_right"] = value.upper
        self.stream.write(json.dumps(event, allow_nan=False) + "\n")
        self.stream.flush()
        return quote

    def settle(self, trajectory: Trajectory) -> None:
        """
        Append an independently saved market result after the committed quote events.

        Args:
            trajectory (Trajectory): Collector-validated complete round.

        Returns:
            None: Flushes public settlement without changing the fixed model.

        Raises:
            ValueError: If the round is incomplete.
        """
        if not trajectory.complete:
            raise ValueError("Market quote scoring requires complete independent settlement")
        self.stream.write(json.dumps({"event": "settlement", "round_id": trajectory.round_id, "outcome": trajectory.outcome}) + "\n")
        self.stream.flush()
