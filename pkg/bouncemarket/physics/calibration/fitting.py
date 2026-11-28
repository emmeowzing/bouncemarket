"""
Fit bounded candidate forces from independent collision-free observations.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

from bouncemarket.physics.calibration.diagnostics import _flight_windows
from bouncemarket.physics.calibration.impacts import infer_impacts
from bouncemarket.physics.calibration.records import Calibration
from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.trajectories.records import Trajectory

__all__ = ["calibrate"]


def calibrate(trajectories: tuple[Trajectory, ...]) -> Calibration:
    """
    Fit constant acceleration and linear/quadratic atmospheric drag from complete training rounds.

    Args:
        trajectories (tuple[Trajectory, ...]): Explicit independent training examples with complete lifecycle evidence.

    Returns:
        Calibration: Supported fit coefficients and explicit unidentifiable force channels.

    Raises:
        ValueError: If training examples are incomplete, duplicate, or lack enough collision-free motion.
    """
    if (
        not trajectories
        or any(not trajectory.complete for trajectory in trajectories)
        or len({trajectory.round_id for trajectory in trajectories}) != len(trajectories)
    ):
        raise ValueError("Calibration requires unique complete training rounds")
    windows = [_flight_windows(trajectory) for trajectory in trajectories]
    velocity = np.concatenate([window[0] for window in windows], axis=0)
    acceleration = np.concatenate([window[1] for window in windows], axis=0)
    if len(velocity) < 4:
        raise ValueError("Not enough collision-free motion to fit candidate flight forces")
    speed = np.linalg.norm(velocity, axis=1)
    design = np.zeros((2 * len(velocity), 4), dtype=np.float64)
    design[0::2, 0] = 1
    design[1::2, 1] = 1
    design[0::2, 2] = -velocity[:, 0]
    design[1::2, 2] = -velocity[:, 1]
    design[0::2, 3] = -speed * velocity[:, 0]
    design[1::2, 3] = -speed * velocity[:, 1]
    target = acceleration.reshape(-1)
    scale = np.maximum(np.linalg.norm(design, axis=0), 1.0)
    fit = lsq_linear(
        design / scale,
        target,
        bounds=(np.asarray([-10000, 0, 0, 0]) * scale, np.asarray([10000, 10000, 20, 0.1]) * scale),
    )
    values = fit.x / scale
    singular = np.linalg.svd(design / scale, compute_uv=False)
    rank = int(np.linalg.matrix_rank(design / scale))
    condition = float(singular[0] / singular[-1]) if singular[-1] > 1e-12 else None
    impacts = [impact for trajectory in trajectories for impact in infer_impacts(trajectory)]
    pins = [impact.restitution for impact in impacts if impact.collider.startswith("pin:") and impact.restitution is not None]
    walls = [impact.restitution for impact in impacts if not impact.collider.startswith("pin:") and impact.restitution is not None]
    unidentified = [
        "wind versus constant acceleration",
        "friction versus unobserved spin",
        "Magnus lift versus unobserved spin",
        "unknown server integrator",
        "measurement noise versus process noise",
    ]
    if rank < 4 or condition is None or condition > 1e4:
        unidentified.append("separate linear and quadratic drag coefficients")
    if not pins:
        unidentified.append("pin restitution; candidate default retained")
    if not walls:
        unidentified.append("wall restitution; candidate default retained")
    if any(value > 1 for value in [*pins, *walls]):
        unidentified.append("apparent contact energy gain; restitution estimate exceeds passive model")
    parameters = PhysicsParameters(
        gravity=float(values[1]),
        horizontal_acceleration=float(values[0]),
        linear_drag=float(values[2]),
        quadratic_drag=float(values[3]),
        pin_restitution=float(np.clip(np.median(pins), 0, 1)) if pins else 0.8,
        wall_restitution=float(np.clip(np.median(walls), 0, 1)) if walls else 0.8,
    )
    error = design @ values - target
    return Calibration(
        parameters,
        len(velocity),
        rank,
        condition,
        float(np.sqrt(np.mean(error**2))),
        len(pins),
        len(walls),
        tuple(unidentified),
        tuple(trajectory.round_id for trajectory in trajectories),
    )
