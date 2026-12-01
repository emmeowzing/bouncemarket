"""
Retain fixed-step server assumptions, contact events, and terminal evidence.
"""

from __future__ import annotations

import math
from typing import Literal

from attrs import frozen

__all__ = ["ServerParameters", "ServerState", "ServerContact", "ServerTrace", "SOURCE_REVISION", "STOCHASTIC_SOURCE_REVISION"]

SOURCE_REVISION = "e62155467f5b45fc75ac37625268618169ffd6db"
STOCHASTIC_SOURCE_REVISION = "358d740e0eda35a06c280d2407e7735265223e81"


@frozen
class ServerParameters:
    """
    State the two configurable physical values in the published solver.

    Attributes:
        gravity (float): Downward acceleration in pixels per second squared.
        restitution (float): Fraction retained by the reflected normal velocity.
    """

    gravity: float = 400.0
    restitution: float = 0.85

    def __attrs_post_init__(self) -> None:
        """
        Keep the bounded local solver within its supported physical domain.

        Returns:
            None: Validates explicit coefficients without adding hidden forces.

        Raises:
            ValueError: If gravity or restitution is invalid.
        """
        if (
            not math.isfinite(self.gravity)
            or not 0 < self.gravity <= 10000
            or not math.isfinite(self.restitution)
            or not 0 <= self.restitution <= 1
        ):
            raise ValueError("Use positive finite gravity and zero-to-one restitution")


@frozen
class ServerState:
    """
    Retain the published solver's translational state.

    Attributes:
        x (float): Horizontal center position in pixels.
        y (float): Downward center position in pixels.
        vx (float): Horizontal velocity in pixels per second.
        vy (float): Downward velocity in pixels per second.
    """

    x: float
    y: float
    vx: float
    vy: float


@frozen
class ServerContact:
    """
    Identify a discrete contact in a candidate server trajectory.

    Attributes:
        step (int): One-based 240 Hz physics step at which correction occurred.
        collider (str): Ordered pin, side wall, or divider identity.
        normal_angle (float): Contact-normal angle in radians; positive turns clockwise on the downward-y board.
    """

    step: int
    collider: str
    normal_angle: float


@frozen
class ServerTrace:
    """
    Preserve published-frame states and distinguish them from the terminal floor crossing.

    Attributes:
        start_x (float): Fifteen-significant-digit initial x actually simulated.
        states (tuple[ServerState, ...]): States at requested native-step boundaries, excluding the terminal crossing; default 60 Hz.
        contacts (tuple[ServerContact, ...]): Discrete corrections in execution order.
        landed (bool): Whether the candidate reached the floor within its budget.
        floor_x (float | None): Center x at the terminal physics step, absent when unlanded.
        outcome (Literal["left", "right"] | None): Terminal side, absent when unlanded.
        close_frame (int | None): Published 60 Hz close crossing projected onto the retained sample clock.
        steps (int): Actual physics steps performed, retaining sub-frame contact timing.
    """

    start_x: float
    states: tuple[ServerState, ...]
    contacts: tuple[ServerContact, ...]
    landed: bool
    floor_x: float | None
    outcome: Literal["left", "right"] | None
    close_frame: int | None
    steps: int
