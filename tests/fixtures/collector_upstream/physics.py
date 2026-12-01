"""
Provide an independent tiny engine fixture whose import must be redirected.
"""

from __future__ import annotations

from bouncemarket.game.board import Board

__all__ = ["simulate_drop", "positions"]

_BOARD = Board(400.0, 560.0, 5.0, 3.0, 516.0, (), 60.0, 0.0)


def simulate_drop(
    start_x: float, gravity: float, bounce: float, nudge: float, nudge_seed: int
) -> tuple[list[tuple[float, float, float, float]], str]:
    """
    Produce a three-frame controlled path using every explicit numerical input.

    Args:
        start_x (float): Independent launch coordinate.
        gravity (float): Fixture acceleration contribution.
        bounce (float): Fixture restitution contribution.
        nudge (float): Fixture hidden-turn contribution.
        nudge_seed (int): Explicit independent stochastic input.

    Returns:
        tuple[list[tuple[float, float, float, float]], str]: Controlled served-resolution source states and label.
    """
    finish = start_x + gravity / 1000 + bounce + nudge * (nudge_seed % 1000)
    return [(start_x, 0.0, 0.0, 0.0), (finish, 300.0, 1.0, 1.0), (finish, _BOARD.height - _BOARD.ball_r, 1.0, 1.0)], "right"


def positions(states: list[tuple[float, float, float, float]]) -> list[tuple[float, float]]:
    """
    Apply the fixture's explicit tenth-pixel observation contract.

    Args:
        states (list[tuple[float, float, float, float]]): Controlled full-precision states.

    Returns:
        list[tuple[float, float]]: Rounded observed positions.
    """
    return [(round(state[0], 1), round(state[1], 1)) for state in states]
