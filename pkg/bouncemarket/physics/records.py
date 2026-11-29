"""
Retain immutable ball states, contacts, and bounded prediction traces.
"""

from __future__ import annotations

from attrs import frozen

__all__ = ["BallState", "Collision", "Trace"]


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
        angle (float): Orientation in radians; positive rotation appears clockwise on the downward-y board.
    """

    x: float
    y: float
    vx: float
    vy: float
    spin: float = 0.0
    ax: float | None = None
    ay: float | None = None
    angle: float = 0.0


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
