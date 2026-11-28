"""
Draw measured board geometry without allocating a simulation or changing physical inputs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from bouncemarket.visualization.style import theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from bouncemarket.game.board import Board

__all__ = ["draw_board"]


def draw_board(axis: Axes, board: Board) -> None:
    """
    Draw pins, leaning walls and the divider in a consistent downward coordinate system.

    Args:
        axis (Axes): Caller-owned plotting axes.
        board (Board): Original measured or explicitly simulated geometry.

    Returns:
        None: Adds geometry with equal physical x/y scale and no model inference.
    """
    palette = theme()
    axis.set_facecolor("white")
    if board.pins:
        axis.scatter([pin[0] for pin in board.pins], [pin[1] for pin in board.pins], color=palette.foreground, s=8, alpha=0.4, zorder=4)
    axis.plot([0, board.wall_slant], [0, board.height], color=palette.foreground, linewidth=1)
    axis.plot([board.width, board.width - board.wall_slant], [0, board.height], color=palette.foreground, linewidth=1)
    axis.plot([board.width / 2] * 2, [board.last_row_y, board.height], color=palette.foreground, linewidth=1)
    axis.set(xlim=(0, board.width), ylim=(board.height, 0), xlabel="x (pixels)", ylabel="y (pixels)", aspect="equal")
