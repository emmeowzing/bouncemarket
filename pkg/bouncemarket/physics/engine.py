"""
Integrate finite-radius ball dynamics and rigid contacts on CPU.
"""

from __future__ import annotations

import math

import numpy as np
import pymunk

from bouncemarket.game.board import Board
from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.physics.records import BallState, Collision, Trace

__all__ = ["trace_ball"]


def trace_ball(
    board: Board,
    initial: BallState,
    parameters: PhysicsParameters,
    *,
    frames: int = 1800,
    fps: float = 60.0,
    substeps: int = 8,
    acceleration_noise: float = 0.0,
    seed: int = 0,
) -> Trace:
    """
    Simulate gravity, atmospheric drag, wind, spin lift, and finite-radius contact.

    Args:
        board (Board): Static pin centers, radii, leaning walls, and bucket divider.
        initial (BallState): Explicit initial linear and angular state.
        parameters (PhysicsParameters): Explicit candidate forces and material coefficients.
        frames (int): Maximum future frames, from one to 10000.
        fps (float): Output frames per second, from one to 1000.
        substeps (int): Integration steps per frame, from one to 64.
        acceleration_noise (float): Synthetic independent per-frame acceleration standard deviation in pixels/second squared.
        seed (int): Explicit nonnegative local noise-generator seed.

    Returns:
        Trace: CPU prediction, collision identities, and an explicit landed/horizon status.

    Raises:
        ValueError: If the workload or state is outside the supported numerical domain.
    """
    if (
        not 1 <= frames <= 10000
        or not 1 <= substeps <= 64
        or not math.isfinite(fps)
        or not 1 <= fps <= 1000
        or not all(math.isfinite(value) for value in (initial.x, initial.y, initial.vx, initial.vy, initial.spin, initial.angle))
        or any(value is not None and not math.isfinite(value) for value in (initial.ax, initial.ay))
        or not math.isfinite(acceleration_noise)
        or not 0 <= acceleration_noise <= 10000
        or not 0 <= seed < 2**64
    ):
        raise ValueError("Use finite state and bounded trace frames, frame rate, and substeps")
    space = pymunk.Space()
    space.gravity = (0.0, parameters.gravity)
    space.damping = 1.0
    space.iterations = 20
    space.collision_slop = 0.0
    body = pymunk.Body(1.0, pymunk.moment_for_circle(1.0, 0.0, board.ball_r))
    body.position = (initial.x, initial.y)
    body.velocity = (initial.vx, initial.vy)
    body.angular_velocity = initial.spin
    body.angle = initial.angle
    ball = pymunk.Circle(body, board.ball_r)
    ball.collision_type = 1
    ball.elasticity = 1.0
    ball.friction = 1.0
    space.add(body, ball)
    collider_names: dict[int, str] = {}

    # Static shapes share the observed geometry; the candidate engine remains distinct from the unknown server solver.
    for index, (x, y) in enumerate(board.pins):
        pin = pymunk.Circle(space.static_body, board.pin_r, offset=(x, y))
        pin.collision_type = 100 + index
        pin.elasticity = parameters.pin_restitution
        pin.friction = parameters.friction
        collider_names[pin.collision_type] = f"pin:{index}"
        space.add(pin)
    boundaries = (
        ((0.0, 0.0), (board.wall_slant, board.height), "wall:left"),
        ((board.width, 0.0), (board.width - board.wall_slant, board.height), "wall:right"),
        ((board.width / 2, board.last_row_y), (board.width / 2, board.height), "divider"),
    )
    for index, (start, end, name) in enumerate(boundaries, start=2):
        wall = pymunk.Segment(space.static_body, start, end, 0.0)
        wall.collision_type = index
        wall.elasticity = parameters.wall_restitution
        wall.friction = parameters.friction
        collider_names[index] = name
        space.add(wall)

    collisions: list[Collision] = []
    elapsed = 0.0

    def contact(arbiter: pymunk.Arbiter, owner: pymunk.Space, data: object) -> None:
        """
        Record a modeled contact without retaining mutable engine objects.

        Args:
            arbiter (pymunk.Arbiter): Contact between the ball and static geometry.
            owner (pymunk.Space): Owning local simulation.
            data (object): Unused engine callback context.

        Returns:
            None: Adds one immutable collision to trace-owned memory.
        """
        other = next(shape for shape in arbiter.shapes if shape.collision_type != 1)
        normal = arbiter.contact_point_set.normal
        collisions.append(Collision(elapsed, collider_names[other.collision_type], body.position.x, body.position.y, normal.x, normal.y))

    space.on_collision(1, None, begin=contact)
    states = [initial]
    landed = False
    maximum_steps = substeps
    random = np.random.default_rng(seed)
    for _ in range(frames):
        forcing = random.normal(0.0, acceleration_noise, size=2) if acceleration_noise else np.zeros(2)
        acceleration_bound = abs(parameters.gravity) + abs(parameters.horizontal_acceleration) + float(np.linalg.norm(forcing))
        required_steps = math.ceil((body.velocity.length + acceleration_bound / fps) / (fps * board.ball_r * 0.5))
        relative_speed = math.hypot(body.velocity.x - parameters.wind_x, body.velocity.y - parameters.wind_y)
        drag_steps = math.ceil((parameters.linear_drag + parameters.quadratic_drag * relative_speed) / (fps * 0.1))
        lift_steps = math.ceil(abs(parameters.magnus * body.angular_velocity) / (fps * 0.1))
        if max(required_steps, drag_steps, lift_steps) > 64:
            raise ValueError("Trace exceeds its supported per-frame travel or drag integration budget")
        steps = max(substeps, required_steps, drag_steps, lift_steps)
        maximum_steps = max(maximum_steps, steps)
        dt = 1.0 / (fps * steps)
        for _ in range(steps):
            relative_x = body.velocity.x - parameters.wind_x
            relative_y = body.velocity.y - parameters.wind_y
            speed = math.hypot(relative_x, relative_y)
            drag = parameters.linear_drag + parameters.quadratic_drag * speed
            lift = parameters.magnus * body.angular_velocity
            body.force = (
                parameters.horizontal_acceleration - drag * relative_x - lift * relative_y + float(forcing[0]),
                -drag * relative_y + lift * relative_x + float(forcing[1]),
            )
            elapsed += dt
            space.step(dt)
        # Total frame-averaged acceleration includes contact impulses; it is distinct from continuous-force acceleration.
        previous = states[-1]
        states.append(
            BallState(
                body.position.x,
                body.position.y,
                body.velocity.x,
                body.velocity.y,
                body.angular_velocity,
                ax=(body.velocity.x - previous.vx) * fps,
                ay=(body.velocity.y - previous.vy) * fps,
                angle=body.angle,
            )
        )
        if not all(math.isfinite(value) for value in (body.position.x, body.position.y, body.velocity.x, body.velocity.y)):
            raise ValueError("Trace left its finite numerical domain")
        if body.position.y + board.ball_r >= board.height:
            landed = True
            break
    return Trace(tuple(states), tuple(collisions), fps, landed, maximum_steps, acceleration_noise, seed)
