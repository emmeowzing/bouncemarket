"""
Project requested account metrics without retaining names, credentials or other private player fields.
"""

from __future__ import annotations

import json
import math
from importlib.resources import files
from typing import Literal

import cattrs
from attrs import frozen
from cattrs.errors import ClassValidationError
from jsonschema import Draft202012Validator, ValidationError

from bouncemarket.exceptions import GameError

__all__ = ["MAX_ACCOUNT_BYTES", "AccountState", "AccountSummary", "ShareHoldings", "execution_cost", "parse_account"]

MAX_ACCOUNT_BYTES = 128 * 1024


@frozen
class ShareHoldings:
    """
    Retain only the account's current numerical share quantities.

    Attributes:
        left (int): Nonnegative left-share count in the open round.
        right (int): Nonnegative right-share count in the open round.
    """

    left: int
    right: int

    def __attrs_post_init__(self) -> None:
        """
        Validate direct constructors as well as structured account input.

        Returns:
            None: Requires nonnegative integer share counts without Boolean coercion.

        Raises:
            ValueError: If either share count is invalid.
        """
        if type(self.left) is not int or type(self.right) is not int or self.left < 0 or self.right < 0:
            raise ValueError("Use nonnegative integer account share counts")


@frozen
class AccountState:
    """
    Carry the numerical account projection supplied by a stream or accepted order response.

    Attributes:
        points (float): Server-reported available game points.
        shares (ShareHoldings): Current round's left and right holdings.
        spent (float): Server-reported cumulative spending in the current round.
        last_won (float): Server-reported net result of the previous round, including its costs.
    """

    points: float
    shares: ShareHoldings
    spent: float
    last_won: float

    def __attrs_post_init__(self) -> None:
        """
        Keep all direct numerical account instances within the same finite wire domain.

        Returns:
            None: Requires finite points, spending and signed previous-round net, with nonnegative cash and spending.

        Raises:
            ValueError: If account values are nonfinite or cash/spending is negative.
        """
        values = (self.points, self.spent, self.last_won)
        if (
            any(type(value) not in (int, float) for value in values)
            or any(not math.isfinite(value) for value in values)
            or self.points < 0
            or self.spent < 0
        ):
            raise ValueError("Use finite account values with nonnegative cash and spending")


@frozen
class AccountSummary:
    """
    Describe observed account cash separately from the bot's attributable settled returns.

    Attributes:
        starting_points (float | None): First observed balance before this invocation attempted an order, otherwise unavailable.
        current_points (float): Latest received server balance; stream delivery can lag the server.
        change_points (float | None): Current minus starting cash, including open positions and other activity on this account.
        change_percent (float | None): Percentage cash change when the observed starting balance is positive.
        left_shares (int): Latest observed current-round left holdings.
        right_shares (int): Latest observed current-round right holdings.
        round_spent_points (float): Latest observed spending in the current round.
        last_round_net_points (float): Latest server-reported previous-round net result for the entire account.
        updates (int): Distinct numerical snapshots observed during this invocation.
        source (Literal["stream", "order_response"]): Source of the latest received snapshot.
    """

    starting_points: float | None
    current_points: float
    change_points: float | None
    change_percent: float | None
    left_shares: int
    right_shares: int
    round_spent_points: float
    last_round_net_points: float
    updates: int
    source: Literal["stream", "order_response"]


def parse_account(data: bytes) -> AccountState:
    """
    Validate a bounded player response and discard every field outside the numerical projection.

    Args:
        data (bytes): One assembled account JSON message, at most 128 KiB.

    Returns:
        AccountState: Newly owned numerical state without a name, bearer identifier or raw payload.

    Raises:
        GameError: If the account message is malformed, oversized, nonfinite or outside its observed value domain.
    """
    if len(data) > MAX_ACCOUNT_BYTES:
        raise GameError("Account update exceeds 128 KiB")
    try:
        payload = json.loads(data)
        schema = json.loads(files("bouncemarket").joinpath("schemas/account.json").read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(payload)
        state = cattrs.structure(payload, AccountState)
    except (ValueError, TypeError, KeyError, ClassValidationError, ValidationError) as error:
        raise GameError("Invalid numerical account update") from error
    if any(not math.isfinite(value) for value in (state.points, state.spent, state.last_won)):
        raise GameError("Invalid numerical account values")
    return state


def execution_cost(before: AccountState | None, after: AccountState, side: Literal["left", "right"]) -> float | None:
    """
    Attribute a charge only when an accepted response reconciles one share with both cash and spending.

    Args:
        before (AccountState | None): Prior same-round numerical state, absent when no reliable baseline was observed.
        after (AccountState): Numerical state returned by the accepted one-share request.
        side (Literal["left", "right"]): Side submitted in that request.

    Returns:
        float | None: Reconciled execution charge, or unavailable for a round change, concurrent activity or inconsistent state.
    """
    if before is None:
        return None
    left_added = after.shares.left - before.shares.left
    right_added = after.shares.right - before.shares.right
    expected = (1, 0) if side == "left" else (0, 1)
    cost = after.spent - before.spent
    if (
        (left_added, right_added) != expected
        or not math.isfinite(cost)
        or cost < 0
        or not math.isclose(before.points - after.points, cost, rel_tol=1e-7, abs_tol=1e-7)
    ):
        return None
    return cost
