"""
Provide independently authored toy mechanics for testing the resumable AST boundary without upstream source distribution.
"""

from __future__ import annotations

import random

from bouncemarket.game.board import Board

__all__ = ["simulate_drop", "positions"]

_BOARD = Board(400.0, 560.0, 5.0, 3.0, 516.0, ((100.0, 120.0),), 60.0, 0.0)
WIDTH, HEIGHT, BALL_R = _BOARD.width, _BOARD.height, _BOARD.ball_r
PINS = _BOARD.pins
DT = 1 / 240
STEPS_PER_FRAME = 4


def simulate_drop(
    start_x: float, gravity: float, bounce: float, nudge: float = 0.0, nudge_seed: int | None = None
) -> tuple[list[tuple[float, float, float, float]], str]:
    """
    Produce toy falling motion and periodic stochastic horizontal impulses.

    Args:
        start_x (float): Initial horizontal coordinate.
        gravity (float): Downward acceleration.
        bounce (float): Deterministic toy horizontal impulse factor.
        nudge (float): Stochastic impulse scale, deliberately different from production physics.
        nudge_seed (int | None): Explicit private toy uniform-stream seed, or None for no impulses.

    Returns:
        tuple[list[tuple[float, float, float, float]], str]: Native-phase toy state frames and landing side.
    """
    turns = random.Random(nudge_seed) if nudge and nudge_seed is not None else None
    x, y = start_x, 0.0
    vx, vy = 0.0, 0.0
    states = []
    step = 0
    while y < HEIGHT - BALL_R:
        if step % STEPS_PER_FRAME == 0:
            states.append((x, y, vx, vy))
        step += 1
        vy += gravity * DT
        x += vx * DT
        y += vy * DT

        # Periodic toy contacts exercise draw ownership and continuation phase, not the game's collision law.
        for pin_x, pin_y in PINS:
            speed_into_pin = 1.0 if step % 80 == 0 and pin_x + pin_y > 0 else 0.0
            if speed_into_pin > 0:
                vx += bounce / 1000
                vy += 0.0
                if turns:
                    vx += (2 * turns.random() - 1) * nudge * 10000
    bucket = "left" if x < WIDTH / 2 else "right"
    return states, bucket


def positions(states: list[tuple[float, float, float, float]]) -> list[tuple[float, float]]:
    """
    Round only the toy engine's observed coordinates.

    Args:
        states (list[tuple[float, float, float, float]]): Full-precision toy states.

    Returns:
        list[tuple[float, float]]: Tenth-pixel positions without velocity exposure.
    """
    return [(round(x, 1), round(y, 1)) for x, y, _, _ in states]
