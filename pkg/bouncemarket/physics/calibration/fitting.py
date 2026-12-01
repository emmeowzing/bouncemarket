"""
Estimate upstream gravity and one shared bounce coefficient from independent recorded drops.
"""

from __future__ import annotations

import numpy as np

from bouncemarket.physics.calibration.diagnostics import _flight_windows
from bouncemarket.physics.calibration.impacts import infer_impacts
from bouncemarket.physics.calibration.records import Calibration
from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.trajectories.records import Trajectory

__all__ = ["calibrate"]


def calibrate(trajectories: tuple[Trajectory, ...]) -> Calibration:
    """
    Fit constant downward gravity and a shared normal-speed ratio without extra force channels.

    Args:
        trajectories (tuple[Trajectory, ...]): Unique complete independent training drops.

    Returns:
        Calibration: Gravity, one bounce proxy, the fixed upstream nudge default and explicit measurement limits.

    Raises:
        ValueError: If examples are incomplete, duplicated or lack enough collision-free motion.
    """
    if (
        not trajectories
        or any(not trajectory.complete for trajectory in trajectories)
        or len({trajectory.round_id for trajectory in trajectories}) != len(trajectories)
    ):
        raise ValueError("Calibration requires unique complete training rounds")
    acceleration = np.concatenate([_flight_windows(trajectory)[1] for trajectory in trajectories], axis=0)
    if len(acceleration) < 4:
        raise ValueError("Not enough collision-free motion to fit upstream gravity")

    # The game has one downward acceleration and one shared bounce value for every collider.
    gravity = float(np.clip(np.mean(acceleration[:, 1]), np.finfo(np.float64).eps, 10000))
    impacts = [impact for trajectory in trajectories for impact in infer_impacts(trajectory)]
    pins = [impact.restitution for impact in impacts if impact.collider.startswith("pin:") and impact.restitution is not None]
    walls = [impact.restitution for impact in impacts if not impact.collider.startswith("pin:") and impact.restitution is not None]
    values = [*pins, *walls]
    defaults = PhysicsParameters()
    parameters = PhysicsParameters(
        gravity=gravity,
        restitution=float(np.clip(np.median(values), 0, 1)) if values else defaults.restitution,
        nudge=defaults.nudge,
    )
    unidentified = [
        "pin-direction nudge is not fitted from rounded positions; upstream default retained",
        "finite-frame contact timing and coordinate rounding",
    ]
    if not values:
        unidentified.append("shared restitution; upstream default retained without supported contacts")
    if any(value > 1 for value in values):
        unidentified.append("apparent contact energy gain; observed speed ratio exceeds passive bounce law")
    error = acceleration - np.asarray((0.0, gravity))
    return Calibration(
        parameters,
        len(acceleration),
        1,
        1.0,
        float(np.sqrt(np.mean(error**2))),
        len(pins),
        len(walls),
        tuple(unidentified),
        tuple(trajectory.round_id for trajectory in trajectories),
    )
