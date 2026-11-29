"""
Bind public research to the reviewed game's ordered pin layout and physical geometry.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from importlib.resources import files

from bouncemarket.exceptions import BoardError
from bouncemarket.game.board import Board, parse_board

__all__ = ["canonical_board", "require_canonical_layout"]


@lru_cache(maxsize=1)
def canonical_board() -> Board:
    """
    Load the reviewed public board snapshot after verifying its retained source digest.

    Returns:
        Board: The game's ordered 90-pin geometry, without a network request.

    Raises:
        BoardError: If packaged geometry no longer matches its reviewed provenance.
    """
    assets = files("bouncemarket").joinpath("assets")
    data = assets.joinpath("game-board.json").read_bytes()
    provenance = json.loads(assets.joinpath("board-provenance.json").read_bytes())
    board = parse_board(json.loads(data))
    if hashlib.sha256(data).hexdigest() != provenance.get("sha256") or len(board.pins) != provenance.get("pins"):
        raise BoardError("Packaged game geometry differs from its reviewed source receipt")
    return board


def require_canonical_layout(board: Board) -> None:
    """
    Reject a different pin arrangement or physical board before generating a public study.

    Args:
        board (Board): Caller-owned observed or selected physical geometry.

    Returns:
        None: Confirms pin order, positions, radii, walls and dimensions; countdown changes are independent.

    Raises:
        BoardError: If research would model a different reviewed physical layout.
    """
    expected = canonical_board()
    fields = ("width", "height", "ball_r", "pin_r", "last_row_y", "wall_slant", "pins")
    if any(getattr(board, name) != getattr(expected, name) for name in fields):
        raise BoardError("Study geometry differs from the reviewed game pin layout; preserve the snapshot and review the upstream change")
