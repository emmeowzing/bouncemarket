"""
Define failures that the research command can report without a traceback.
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Literal

__all__ = ["BoardError", "GameError", "OrderError", "OrderFailureReason"]

OrderFailureReason = Literal["market_closed", "insufficient_points", "unavailable"]


class BoardError(ValueError):
    """
    Indicate an unavailable or invalid public board response.
    """


class GameError(ValueError):
    """
    Indicate invalid game data, missing configuration, or a failed player action.
    """


class OrderError(GameError):
    """
    Retain sanitized order-response evidence without preserving private response text.

    Attributes:
        status_code (int | None): Actual HTTP status, or None when no response status was received.
        rejected (bool): True for an explicit non-timeout client rejection; false for uncertain outcomes.
        reason (OrderFailureReason): Recognized fixed diagnostic category, never arbitrary server content.
    """

    status_code: int | None
    rejected: bool
    reason: OrderFailureReason

    def __init__(self, status_code: int | None, *, rejected: bool, reason: OrderFailureReason = "unavailable") -> None:
        """
        Describe confirmed refusal separately from an order whose effects remain unknown.

        Args:
            status_code (int | None): HTTP response status when available.
            rejected (bool): Whether a non-timeout 4xx response explicitly refused the request.
            reason (OrderFailureReason): Fixed allowlisted reason category.

        Raises:
            ValueError: If status, outcome classification or reason is invalid.
        """
        if (
            status_code is not None
            and (isinstance(status_code, bool) or not isinstance(status_code, int) or not 100 <= status_code <= 599)
            or type(rejected) is not bool
            or rejected
            and (status_code is None or not 400 <= status_code < 500 or status_code == HTTPStatus.REQUEST_TIMEOUT)
            or reason not in {"market_closed", "insufficient_points", "unavailable"}
        ):
            raise ValueError("Use an actual HTTP status, explicit refusal classification and a fixed order-error category")
        self.status_code = status_code
        self.rejected = rejected
        self.reason = reason
        status = f"HTTP {status_code}" if status_code is not None else "no HTTP response"
        if rejected:
            message = f"Order was rejected by the server ({status}, reason={reason}); refresh before another action"
        else:
            message = f"Order outcome is unknown ({status}); check the game before retrying"
        super().__init__(message)
