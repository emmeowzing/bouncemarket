"""
Evaluate geometric clearance without mixing collision and flight evidence.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bouncemarket.game.board import Board

__all__ = []


def _closest(point: NDArray[np.float64], start: NDArray[np.float64], end: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Project a point onto a closed geometric segment.

    Args:
        point (NDArray[np.float64]): Two-dimensional query coordinate.
        start (NDArray[np.float64]): First segment endpoint.
        end (NDArray[np.float64]): Second segment endpoint.

    Returns:
        NDArray[np.float64]: Closest coordinate on the segment.
    """
    delta = end - start
    square = float(delta @ delta)
    fraction = 0.0 if square == 0 else float(np.clip((point - start) @ delta / square, 0.0, 1.0))
    return start + fraction * delta


def _clear_flight(positions: NDArray[np.float64], board: Board) -> bool:
    """
    Exclude windows whose finite-frame travel could conceal a sub-frame contact.

    Args:
        positions (NDArray[np.float64]): Consecutive two-dimensional positions in one local window.
        board (Board): Known static geometry.

    Returns:
        bool: Whether pins, walls, divider, and floor remain beyond a conservative travel margin.
    """
    margin = 0.25 + 1.5 * float(np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
    if board.pins:
        centers = np.asarray(board.pins)
        separation = np.linalg.norm(positions[:, None, :] - centers[None, :, :], axis=2)
        if float(separation.min()) <= board.ball_r + board.pin_r + margin:
            return False
    slope = board.wall_slant / board.height
    scale = math.sqrt(1 + slope * slope)
    left = (positions[:, 0] - slope * positions[:, 1]) / scale
    right = (board.width - positions[:, 0] - slope * positions[:, 1]) / scale
    if float(min(left.min(), right.min())) <= board.ball_r + margin:
        return False
    if float(positions[:, 1].max()) + board.ball_r + margin >= board.height:
        return False
    near_divider = (positions[:, 1] >= board.last_row_y - board.ball_r - margin) & (
        np.abs(positions[:, 0] - board.width / 2) <= board.ball_r + margin
    )
    return not bool(near_divider.any())
