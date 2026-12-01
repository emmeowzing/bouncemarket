"""
Continue translational states with the upstream 240 Hz gravity, bounce and pin-nudge law.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.physics.records import BallState, Collision, Trace
from bouncemarket.physics.server.records import ServerParameters, ServerState
from bouncemarket.physics.server.solver import ServerRollout

if TYPE_CHECKING:
    from bouncemarket.game.board import Board

__all__ = ["trace_ball"]


def trace_ball(
    board: Board,
    initial: BallState,
    parameters: PhysicsParameters,
    *,
    frames: int = 1800,
    fps: float = 60.0,
    seed: int = 0,
) -> Trace:
    """
    Simulate a bounded upstream-law continuation from explicit observed position and velocity.

    Args:
        board (Board): Static public pin, wall and divider geometry.
        initial (BallState): Caller-owned position and velocity; acceleration remains diagnostic.
        parameters (PhysicsParameters): Gravity, shared restitution and pin-direction nudge.
        frames (int): Maximum future samples, one through ten thousand.
        fps (float): Retained sample cadence, 60, 120 or native 240 Hz.
        seed (int): Explicit independent future pin-nudge seed.

    Returns:
        Trace: Immutable states including an explicit terminal sample, contacts and horizon status.
            A terminal sample is placed at the next output frame after its native-step crossing.

    Raises:
        ValueError: If cadence, workload, state or a contact normal is outside the supported domain.
    """
    if (
        type(frames) is not int
        or not 1 <= frames <= 10000
        or fps not in {60, 120, 240}
        or not all(math.isfinite(value) for value in (initial.x, initial.y, initial.vx, initial.vy))
        or any(value is not None and not math.isfinite(value) for value in (initial.ax, initial.ay))
        or max(abs(initial.vx), abs(initial.vy)) > 10000
    ):
        raise ValueError("Use finite bounded state, horizon and a 60, 120 or 240 Hz sample cadence")
    rollout = ServerRollout(
        board,
        initial.x,
        ServerParameters(parameters.gravity, parameters.restitution),
        frames,
        int(fps),
        initial_state=ServerState(initial.x, initial.y, initial.vx, initial.vy),
        nudge=parameters.nudge,
        seed=seed,
    )
    states = [initial]
    steps = 240 // int(fps)

    # Preserve the native arithmetic; output sampling never changes the physical integration step.
    for _ in range(frames):
        if rollout.finished:
            break
        previous = states[-1]
        rollout.advance(steps)
        current = rollout.current_state
        states.append(
            BallState(
                current.x,
                current.y,
                current.vx,
                current.vy,
                ax=(current.vx - previous.vx) * fps,
                ay=(current.vy - previous.vy) * fps,
            )
        )
    result = rollout.trace()
    contacts = tuple(
        Collision(item.step / 240, item.collider, math.cos(item.normal_angle), math.sin(item.normal_angle)) for item in result.contacts
    )
    return Trace(tuple(states), contacts, fps, result.landed, steps, seed)
