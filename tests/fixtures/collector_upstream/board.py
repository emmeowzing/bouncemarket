"""
Provide independently authored synthetic board exports for collector isolation tests.
"""

from __future__ import annotations

from bouncemarket.game.board import Board as _BaseBoard
from bouncemarket.game.layout import canonical_board

__all__ = ["Board", "WIDTH", "HEIGHT", "BALL_R", "PIN_R", "LAST_ROW_Y", "PINS", "WALL_SLANT"]


class Board(_BaseBoard):
    """
    Distinguish the fixture's isolated board type without changing its typed contract.
    """


_BOARD = canonical_board()
WIDTH = _BOARD.width
HEIGHT = _BOARD.height
BALL_R = _BOARD.ball_r
PIN_R = _BOARD.pin_r
LAST_ROW_Y = _BOARD.last_row_y
PINS = _BOARD.pins
WALL_SLANT = _BOARD.wall_slant
