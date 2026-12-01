"""
Validate only the physical inputs implemented by the upstream game.
"""

from __future__ import annotations

import math

from attrs import frozen

from bouncemarket.physics.server.records import ServerParameters

__all__ = ["PhysicsParameters"]


@frozen
class PhysicsParameters:
    """
    Declare gravity, one shared bounce coefficient and the upstream pin-direction nudge.

    Attributes:
        gravity (float): Downward acceleration in pixels/second squared.
        restitution (float): Shared normal-speed reflection coefficient for pins, walls and divider.
        nudge (float): Pin-direction standard deviation in radians; zero selects a deterministic control.
    """

    gravity: float = 400.0
    restitution: float = 0.85
    nudge: float = 0.003

    def __attrs_post_init__(self) -> None:
        """
        Bound explicit upstream coefficients before running any simulation.

        Returns:
            None: Validates finite supported values without adding force channels.

        Raises:
            ValueError: If gravity, restitution or nudge is outside the supported domain.
        """
        ServerParameters(self.gravity, self.restitution)
        if not math.isfinite(self.nudge) or not 0 <= self.nudge <= 1:
            raise ValueError("Use a finite pin-direction nudge between zero and one radian")
