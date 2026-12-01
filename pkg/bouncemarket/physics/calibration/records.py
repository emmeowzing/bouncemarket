"""
Retain measured contact evidence and fitted force provenance.
"""

from __future__ import annotations

from attrs import frozen

from bouncemarket.physics.parameters import PhysicsParameters

__all__ = ["Impact", "Calibration", "upstream_defaults"]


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
        tangential_ratio (float | None): Observed tangent speed ratio, retaining finite-frame measurement uncertainty.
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
        parameters (PhysicsParameters): Fitted gravity and shared bounce proxy, with the fixed upstream nudge default.
        flight_windows (int): Independent local polynomial windows contributing to the fit.
        design_rank (int): Rank of the single-gravity flight design.
        condition_number (float | None): Design conditioning; None denotes a singular fit.
        acceleration_rmse (float | None): In-sample acceleration error; None when fixed upstream defaults were selected.
        pin_impacts (int): Pin contacts supporting the shared bounce coefficient.
        wall_impacts (int): Wall contacts supporting the same shared bounce coefficient.
        unidentified (tuple[str, ...]): Terms not uniquely established by the measurements.
        training_rounds (tuple[str, ...]): Exact examples used for fitting.
    """

    parameters: PhysicsParameters
    flight_windows: int
    design_rank: int
    condition_number: float | None
    acceleration_rmse: float | None
    pin_impacts: int
    wall_impacts: int
    unidentified: tuple[str, ...]
    training_rounds: tuple[str, ...]


def upstream_defaults() -> Calibration:
    """
    Select the reviewed upstream defaults without claiming a fitted measurement.

    Returns:
        Calibration: Fixed gravity, shared bounce and pin nudge, with empty fitting evidence.
    """
    return Calibration(PhysicsParameters(), 0, 0, None, None, 0, 0, ("Fixed upstream defaults; no fitting occurred",), ())
