"""
Retain immutable ball states, contacts, and bounded prediction traces.
"""

from __future__ import annotations

from attrs import frozen

__all__ = ["BallState", "Collision", "Trace"]


@frozen
class BallState:
    """
    Retain the translational state of a finite-radius ball.

    Attributes:
        x (float): Horizontal center position in pixels.
        y (float): Vertical center position in pixels.
        vx (float): Horizontal velocity in pixels/second.
        vy (float): Vertical velocity in pixels/second.
        ax (float | None): Prefix-derived or frame-averaged horizontal acceleration; None when initially unobserved.
        ay (float | None): Prefix-derived or frame-averaged vertical acceleration; None when initially unobserved.
    """

    x: float
    y: float
    vx: float
    vy: float
    ax: float | None = None
    ay: float | None = None


@frozen
class Collision:
    """
    Retain a simulated contact identity and its normal.

    Attributes:
        seconds (float): Time since trace start.
        collider (str): Pin index, leaning wall, or bucket divider.
        normal_x (float): Horizontal contact-normal component.
        normal_y (float): Vertical contact-normal component.
    """

    seconds: float
    collider: str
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
        substeps (int): Fixed native integration steps per output frame.
        seed (int): Explicit upstream pin-nudge replay seed.
    """

    states: tuple[BallState, ...]
    collisions: tuple[Collision, ...]
    fps: float
    landed: bool
    substeps: int
    seed: int = 0
