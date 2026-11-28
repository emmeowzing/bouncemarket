"""
Validate candidate continuous forces and material coefficients.
"""

from __future__ import annotations

import math

from attrs import frozen

__all__ = ["PhysicsParameters"]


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
