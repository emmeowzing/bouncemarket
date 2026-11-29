"""
Construct analytic round evidence independently of the candidate rigid-body engine.
"""

from __future__ import annotations

import numpy as np
from bouncemarket.game.board import Board
from bouncemarket.trajectories.records import Sample, Trajectory

__all__ = ["analytic_round", "canonical_round"]


def analytic_round(round_id: str = "synthetic-analytic", *, x: float = 40.0, vx: float = 10.0, noise: float = 0.0) -> Trajectory:
    """
    Generate known constant-gravity motion with optional interior measurement noise.

    Args:
        round_id (str): Synthetic independent example identity.
        x (float): Initial horizontal position in pixels.
        vx (float): Constant horizontal velocity in pixels/second.
        noise (float): Interior coordinate standard deviation in pixels.

    Returns:
        Trajectory: Complete one-second round with gravity 200 pixels/second squared.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    times = np.arange(61, dtype=np.float64) / 60
    positions = np.column_stack((x + vx * times, 100 * times**2))
    if noise:
        positions[3:-3] += np.random.default_rng(19).normal(0, noise, size=positions[3:-3].shape)
    samples = tuple(Sample(frame, float(point[0]), float(point[1])) for frame, point in enumerate(positions))
    return Trajectory(
        round_id,
        "synthetic",
        board,
        samples,
        start_observed=True,
        result_added=True,
        outcome="right" if samples[-1].x >= board.width / 2 else "left",
        complete=True,
    )


def canonical_round(round_id: str = "canonical-example", *, start: float = 180) -> Trajectory:
    """
    Build a complete deterministic test drop using the reviewed real pin layout.

    Args:
        round_id (str): Synthetic independent test identity.
        start (float): Explicit resting launch coordinate within the physical board.

    Returns:
        Trajectory: Source-matched synthetic positions on the canonical 90-pin board.

    Raises:
        ValueError: If a symmetric or trapped launch does not reach the floor within the solver horizon.
    """
    from bouncemarket.game.layout import canonical_board
    from bouncemarket.physics.server.solver import simulate_server

    board = canonical_board()
    trace = simulate_server(board, start)
    if not trace.landed or trace.outcome is None or trace.floor_x is None:
        raise ValueError("Choose a canonical test launch that reaches the floor within the solver horizon")
    samples = tuple(Sample(index, round(state.x, 1), round(state.y, 1)) for index, state in enumerate(trace.states))
    # The broadcast omits its terminal crossing; the synthetic fixture can retain the modeled floor contact explicitly.
    if samples[-1].y < board.height - board.ball_r:
        samples += (Sample(len(samples), trace.floor_x, board.height - board.ball_r),)
    return Trajectory(round_id, "synthetic", board, samples, start_observed=True, result_added=True, outcome=trace.outcome, complete=True)
