"""
Measure collision-free flight residuals and identifiable arrival timing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.trajectories.kinematics import ephemerides
from bouncemarket.trajectories.records import Trajectory

if TYPE_CHECKING:
    from numpy.typing import NDArray

from bouncemarket.physics.calibration.geometry import _clear_flight
from bouncemarket.physics.calibration.impacts import infer_impacts

__all__ = ["flight_residuals", "timing_summary"]


def _flight_windows(trajectory: Trajectory) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Estimate velocity and acceleration from collision-free seven-frame polynomial windows.

    Args:
        trajectory (Trajectory): One contiguous measured path.

    Returns:
        tuple[NDArray[np.float64], NDArray[np.float64]]: Center velocities and accelerations in pixel/second units.
    """
    motion = ephemerides(trajectory)
    impacts = infer_impacts(trajectory)
    blocked = {frame for impact in impacts for frame in range(impact.frame - 4, impact.frame + 5)}
    times = np.arange(-3, 4, dtype=np.float64) / trajectory.fps
    velocities: list[NDArray[np.float64]] = []
    accelerations: list[NDArray[np.float64]] = []
    # Nonoverlapping windows reduce the false sample count from correlated derivative estimates.
    for index in range(3, len(motion) - 3, 7):
        if any(trajectory.samples[point].frame in blocked for point in range(index - 3, index + 4)):
            continue
        positions = motion[index - 3 : index + 4, 1:3]
        if not _clear_flight(positions, trajectory.board):
            continue
        coefficients = np.polynomial.polynomial.polyfit(times, positions, 2)
        reconstructed = np.polynomial.polynomial.polyval(times, coefficients).T
        if float(np.max(np.linalg.norm(reconstructed - positions, axis=1))) > 0.15:
            continue
        velocities.append(coefficients[1])
        accelerations.append(2 * coefficients[2])
    return np.asarray(velocities, dtype=np.float64).reshape(-1, 2), np.asarray(accelerations, dtype=np.float64).reshape(-1, 2)


def flight_residuals(trajectory: Trajectory, parameters: PhysicsParameters) -> NDArray[np.float64]:
    """
    Compare collision-free one-step positions with the fitted candidate flight law.

    Args:
        trajectory (Trajectory): One measured example, evaluated independently of any model fitting.
        parameters (PhysicsParameters): Previously selected model coefficients.

    Returns:
        NDArray[np.float64]: Rows of frame, horizontal residual, and vertical residual in pixels.
    """
    motion = ephemerides(trajectory)
    blocked = {frame for impact in infer_impacts(trajectory) for frame in range(impact.frame - 2, impact.frame + 3)}
    result: list[tuple[float, float, float]] = []
    dt = 1 / trajectory.fps
    for index in range(1, len(motion) - 1, 3):
        frame = trajectory.samples[index].frame
        if any(point in blocked for point in (frame - 1, frame, frame + 1)):
            continue
        if not _clear_flight(motion[index - 1 : index + 2, 1:3], trajectory.board):
            continue
        previous, current, following = motion[index - 1, 1:3], motion[index, 1:3], motion[index + 1, 1:3]
        velocity = (current - previous) / dt
        relative = velocity - np.asarray((parameters.wind_x, parameters.wind_y))
        drag = parameters.linear_drag + parameters.quadratic_drag * float(np.linalg.norm(relative))
        acceleration = np.asarray((parameters.horizontal_acceleration, parameters.gravity)) - drag * relative
        residual = following - (2 * current - previous + acceleration * dt * dt)
        result.append((float(frame), float(residual[0]), float(residual[1])))
    return np.asarray(result, dtype=np.float64).reshape(-1, 3)


def timing_summary(trajectory: Trajectory) -> dict[str, object]:
    """
    Separate observed receipt cadence, relative jitter, and buffered lookahead from unknown absolute delay.

    Args:
        trajectory (Trajectory): One example with optional live receipt observations.

    Returns:
        dict[str, object]: Timing metrics with missing and nonidentifiable values explicit.
    """
    if len(trajectory.arrivals) < 2:
        return {
            "observations": len(trajectory.arrivals),
            "absolute_delay_identifiable": False,
            "reason": "No live receipt timing for this path",
        }
    received = np.asarray([arrival.received_seconds for arrival in trajectory.arrivals])
    frames = np.asarray([arrival.server_frame for arrival in trajectory.arrivals]) / trajectory.fps
    offset = received - frames
    jitter = offset - offset.min()
    lookahead = np.asarray(
        [
            max(0, arrival.first_position + arrival.positions_count - 1 - arrival.server_frame) / trajectory.fps
            for arrival in trajectory.arrivals
        ]
    )
    return {
        "observations": len(received),
        "absolute_delay_identifiable": False,
        "receipt_interval_median_seconds": float(np.median(np.diff(received))),
        "relative_jitter_p95_seconds": float(np.quantile(jitter, 0.95)),
        "buffer_lookahead_median_seconds": float(np.median(lookahead)),
        "reason": "Server-frame origin and one-way clock offset are not synchronized",
    }
