"""
Trace a finite ball with candidate continuous forces and rigid-body collisions on CPU.
"""

from __future__ import annotations

import math

import numpy as np
import pymunk
from attrs import frozen

from bouncemarket.board import Board
from bouncemarket.trajectories import Trajectory, ephemerides

__all__ = ["BallState", "Collision", "PhysicsParameters", "Trace", "prefix_state", "trace_ball"]


@frozen
class PhysicsParameters:
    """
    Declare candidate forces and material responses with explicit pixel/second units.

    Attributes:
        gravity (float): Downward acceleration in pixels/second squared.
        horizontal_acceleration (float): Constant horizontal acceleration in pixels/second squared.
        linear_drag (float): Wind-relative linear velocity loss in inverse seconds.
        quadratic_drag (float): Wind-relative speed-times-velocity loss in inverse pixels.
        wind_x (float): Horizontal air velocity in pixels/second.
        wind_y (float): Vertical air velocity in pixels/second.
        pin_restitution (float): Normal pin collision restitution.
        wall_restitution (float): Normal wall and bucket-divider restitution.
        friction (float): Coulomb contact friction; permits angular momentum exchange.
        magnus (float): Spin-times-relative-velocity lift coefficient.
    """

    gravity: float = 400.0
    horizontal_acceleration: float = 0.0
    linear_drag: float = 0.0
    quadratic_drag: float = 0.0
    wind_x: float = 0.0
    wind_y: float = 0.0
    pin_restitution: float = 0.8
    wall_restitution: float = 0.8
    friction: float = 0.0
    magnus: float = 0.0

    def __attrs_post_init__(self) -> None:
        """
        Bound the supported numerical parameter domain before simulation.

        Returns:
            None: Validates finite force and material inputs.

        Raises:
            ValueError: If parameters are nonfinite or outside the supported domain.
        """
        values = (
            self.gravity,
            self.horizontal_acceleration,
            self.linear_drag,
            self.quadratic_drag,
            self.wind_x,
            self.wind_y,
            self.pin_restitution,
            self.wall_restitution,
            self.friction,
            self.magnus,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Physics parameters must be finite")
        if (
            not 0 <= self.gravity <= 10000
            or abs(self.horizontal_acceleration) > 10000
            or not 0 <= self.linear_drag <= 20
            or not 0 <= self.quadratic_drag <= 0.1
            or max(abs(self.wind_x), abs(self.wind_y)) > 10000
            or not 0 <= self.pin_restitution <= 1
            or not 0 <= self.wall_restitution <= 1
            or not 0 <= self.friction <= 2
            or abs(self.magnus) > 1
        ):
            raise ValueError("Physics parameters exceed their supported bounds")


@frozen
class BallState:
    """
    Retain linear and angular state for a finite-radius ball.

    Attributes:
        x (float): Horizontal center position in pixels.
        y (float): Vertical center position in pixels.
        vx (float): Horizontal velocity in pixels/second.
        vy (float): Vertical velocity in pixels/second.
        spin (float): Angular velocity in radians/second.
        ax (float | None): Prefix-derived or frame-averaged horizontal acceleration; None when initially unobserved.
        ay (float | None): Prefix-derived or frame-averaged vertical acceleration; None when initially unobserved.
    """

    x: float
    y: float
    vx: float
    vy: float
    spin: float = 0.0
    ax: float | None = None
    ay: float | None = None


@frozen
class Collision:
    """
    Retain a simulated contact identity and its normal.

    Attributes:
        seconds (float): Time since trace start.
        collider (str): Pin index, leaning wall, or bucket divider.
        x (float): Ball center at contact.
        y (float): Ball center at contact.
        normal_x (float): Horizontal contact-normal component.
        normal_y (float): Vertical contact-normal component.
    """

    seconds: float
    collider: str
    x: float
    y: float
    normal_x: float
    normal_y: float


@frozen
class Trace:
    """
    Own a predicted trajectory without inventing an observed market settlement.

    Attributes:
        states (tuple[BallState, ...]): Initial state and subsequent frame states.
        collisions (tuple[Collision, ...]): Predicted first-contact records.
        fps (float): Output frame rate.
        landed (bool): Whether the modeled ball reached the bottom within the horizon.
        substeps (int): Maximum integration steps used per output frame.
        acceleration_noise (float): Explicit synthetic acceleration-noise standard deviation per frame.
        seed (int): Explicit noise replay seed.
    """

    states: tuple[BallState, ...]
    collisions: tuple[Collision, ...]
    fps: float
    landed: bool
    substeps: int
    acceleration_noise: float = 0.0
    seed: int = 0


def prefix_state(trajectory: Trajectory, frame: int) -> BallState:
    """
    Estimate current velocity using only measurements at or before a forecast cutoff.

    Args:
        trajectory (Trajectory): One measured example, possibly containing later evaluation truth.
        frame (int): Last frame permitted as a model observation.

    Returns:
        BallState: Last observed position and backward finite-difference velocity; spin is unobserved and initialized to zero.

    Raises:
        ValueError: If fewer than three consecutive prefix positions are available.
    """
    samples = tuple(sample for sample in trajectory.samples if sample.frame <= frame)
    if len(samples) < 3:
        raise ValueError("A forecast requires at least three observed prefix frames")
    prefix = Trajectory(
        f"{trajectory.round_id[:80]}-prefix",
        trajectory.source,
        trajectory.board,
        samples[-3:],
        fps=trajectory.fps,
        incomplete_reason="Forecast prefix has no new settlement result",
    )
    motion = ephemerides(prefix)
    last = motion[-1]
    return BallState(float(last[1]), float(last[2]), float(last[3]), float(last[4]), ax=float(last[5]), ay=float(last[6]))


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
        or not all(math.isfinite(value) for value in (initial.x, initial.y, initial.vx, initial.vy, initial.spin))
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
            )
        )
        if not all(math.isfinite(value) for value in (body.position.x, body.position.y, body.velocity.x, body.velocity.y)):
            raise ValueError("Trace left its finite numerical domain")
        if body.position.y + board.ball_r >= board.height:
            landed = True
            break
    return Trace(tuple(states), tuple(collisions), fps, landed, maximum_steps, acceleration_noise, seed)
