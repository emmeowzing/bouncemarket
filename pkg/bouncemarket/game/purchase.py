"""
Share immutable purchase controls and side qualification between live orders and quote-only policy research.
"""

from __future__ import annotations

import math
from typing import Literal

from attrs import frozen

__all__ = ["PurchasePolicy", "PurchaseChoice", "choose_purchase", "spending_target_pending"]


@frozen
class PurchasePolicy:
    """
    Configure per-round quantity, completion-time spacing and observed-quote qualification.

    Attributes:
        shares_per_round (int): Maximum single-share attempts per independent drop.
        bet_interval (float): Monotonic cooldown after purchase completion, in seconds.
        max_share_price (float): Maximum observed one-share cost, without constraining the final server charge.
        min_win_probability (float): Minimum modeled win probability, using an available conservative endpoint.
        min_bet_points (float): Minimum observed one-share cost.
        min_points_per_round (float): Fixed minimum spending target that bypasses probability and edge filters while unmet.
    """

    shares_per_round: int = 1
    bet_interval: float = 0.0
    max_share_price: float = 1.0
    min_win_probability: float = 0.0
    min_bet_points: float = 0.0
    min_points_per_round: float = 0.0

    def __attrs_post_init__(self) -> None:
        """
        Validate existing CLI domains before stream or replay admission.

        Returns:
            None: Preserves finite price filters above one and the zero-through-one probability domain.

        Raises:
            ValueError: If a quantity, timing or qualification control is invalid.
        """
        if type(self.shares_per_round) is not int or self.shares_per_round < 1:
            raise ValueError("--shares-per-round must be an integer of at least 1")
        if not math.isfinite(self.bet_interval) or self.bet_interval < 0:
            raise ValueError("--bet-interval must be a finite number of seconds at least 0")
        if not math.isfinite(self.max_share_price) or self.max_share_price < 0:
            raise ValueError("--max-share-price must be a finite quoted price of at least 0 game points")
        if not math.isfinite(self.min_bet_points) or not 0 <= self.min_bet_points <= self.max_share_price:
            raise ValueError("--min-share-price must be finite, at least 0 and no greater than --max-share-price")
        if not math.isfinite(self.min_win_probability) or not 0 <= self.min_win_probability <= 1:
            raise ValueError("--min-win-probability must be a finite probability between 0 and 1")
        if not math.isfinite(self.min_points_per_round) or not 0 <= self.min_points_per_round <= self.shares_per_round:
            raise ValueError("--min-points-per-round must be finite, nonnegative and no greater than --shares-per-round")


@frozen
class PurchaseChoice:
    """
    Retain one qualified side without reserving cash or placing an order.

    Attributes:
        side (Literal["left", "right"]): Selected side, with right winning the final exact tie.
        cost (float): Observed executable quote.
        probability (float): Modeled win probability used by the filters.
        edge (float): Probability minus observed quote.
    """

    side: Literal["left", "right"]
    cost: float
    probability: float
    edge: float


def spending_target_pending(spent: float | None, target: float) -> bool:
    """
    Share the numerical target comparison between execution tracking and hypothetical replay.

    Args:
        spent (float | None): Known nonnegative spending, or None when an accepted charge is unavailable.
        target (float): Fixed nonnegative spending target.

    Returns:
        bool: Whether known spending is below target beyond roundoff; unavailable charges pause forced spending.

    Raises:
        ValueError: If a supplied amount is nonfinite or negative.
    """
    if not math.isfinite(target) or target < 0 or spent is not None and (not math.isfinite(spent) or spent < 0):
        raise ValueError("Spending-target comparisons require finite nonnegative amounts")
    return spent is not None and spent < target and not math.isclose(spent, target, rel_tol=1e-9, abs_tol=1e-9)


def choose_purchase(
    left_probability: float,
    right_probability: float,
    left_cost: float,
    right_cost: float,
    policy: PurchasePolicy,
    minimum_edge: float,
    available: float | None,
    *,
    force_minimum: bool = False,
    prefer_probability: bool = False,
) -> PurchaseChoice | None:
    """
    Choose under normal qualification or the explicit spending target, preserving price and cash filters.

    Args:
        left_probability (float): Modeled left win probability.
        right_probability (float): Modeled right win probability.
        left_cost (float): Observed left one-share quote.
        right_cost (float): Observed right one-share quote.
        policy (PurchasePolicy): Immutable qualification settings.
        minimum_edge (float): Required strictly positive edge below one.
        available (float | None): Observed available cash, or absent for the established unconstrained caller.
        force_minimum (bool): Bypass probability/edge thresholds and prefer the most likely affordable side for the spending target.
        prefer_probability (bool): Rank normally qualifying sides by modeled confidence for within-round timing.

    Returns:
        PurchaseChoice | None: Qualified share or abstention; quantity, spending progress and cooldown remain caller-owned.

    Raises:
        ValueError: If probabilities, quotes, edge or optional cash are invalid.
    """
    values = (left_probability, right_probability, left_cost, right_cost)
    if (
        any(not math.isfinite(value) or not 0 <= value <= 1 for value in values)
        or not math.isfinite(minimum_edge)
        or not 0 < minimum_edge < 1
        or available is not None
        and (not math.isfinite(available) or available < 0)
    ):
        raise ValueError("Purchase qualification requires finite probabilities, unit-payout costs and nonnegative available cash")
    choices = []
    for side, probability, cost in (("left", left_probability, left_cost), ("right", right_probability, right_cost)):
        if (
            (force_minimum or (probability - cost >= minimum_edge and probability >= policy.min_win_probability))
            and policy.min_bet_points <= cost <= policy.max_share_price
            and (available is None or cost <= available)
        ):
            choices.append(PurchaseChoice("right" if side == "right" else "left", cost, probability, probability - cost))
    return (
        max(
            choices,
            key=lambda item: (
                (item.probability, item.edge, item.side) if force_minimum or prefer_probability else (item.edge, 0.0, item.side)
            ),
        )
        if choices
        else None
    )
