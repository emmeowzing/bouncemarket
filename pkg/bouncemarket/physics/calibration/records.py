"""
Retain measured contact evidence and fitted force provenance.
"""

from __future__ import annotations

from attrs import frozen

from bouncemarket.physics.parameters import PhysicsParameters

__all__ = ["Impact", "Calibration"]


@frozen
class Impact:
    """
    Describe a geometry-supported observed contact candidate.

    Attributes:
        frame (int): Candidate contact frame, within the stated sampling uncertainty.
        collider (str): Pin index, leaning wall, or bucket divider.
        normal_x (float): Candidate outward-normal x component.
        normal_y (float): Candidate outward-normal y component.
        restitution (float | None): Estimated normal speed ratio when pre/post samples support it.
        tangential_ratio (float | None): Observed tangent speed ratio; does not independently identify friction or spin.
        frame_uncertainty (int): Contact-time uncertainty in sampled frames.
    """

    frame: int
    collider: str
    normal_x: float
    normal_y: float
    restitution: float | None = None
    tangential_ratio: float | None = None
    frame_uncertainty: int = 1


@frozen
class Calibration:
    """
    Retain fitted coefficients together with observability and residual limits.

    Attributes:
        parameters (PhysicsParameters): Fitted flight coefficients and contact medians, with explicit defaults for unsupported terms.
        flight_windows (int): Independent local polynomial windows contributing to the fit.
        design_rank (int): Numerical rank of the four-coefficient flight design.
        condition_number (float | None): Design conditioning; None denotes a singular fit.
        acceleration_rmse (float): In-sample flight acceleration error in pixels/second squared.
        pin_impacts (int): Contacts supporting the pin coefficient.
        wall_impacts (int): Contacts supporting the wall coefficient.
        unidentified (tuple[str, ...]): Terms not uniquely established by the measurements.
        training_rounds (tuple[str, ...]): Exact examples used for fitting.
    """

    parameters: PhysicsParameters
    flight_windows: int
    design_rank: int
    condition_number: float | None
    acceleration_rmse: float
    pin_impacts: int
    wall_impacts: int
    unidentified: tuple[str, ...]
    training_rounds: tuple[str, ...]
