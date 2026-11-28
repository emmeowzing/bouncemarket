"""
Fit candidate flight forces, identify contact evidence, and diagnose unexplained motion.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from attrs import frozen
from scipy.optimize import lsq_linear

from bouncemarket.physics import PhysicsParameters
from bouncemarket.trajectories import Trajectory, ephemerides

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bouncemarket.board import Board

__all__ = ["Calibration", "Impact", "calibrate", "flight_residuals", "infer_impacts", "timing_summary"]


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


def _closest(point: NDArray[np.float64], start: NDArray[np.float64], end: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Project a point onto a closed geometric segment.

    Args:
        point (NDArray[np.float64]): Two-dimensional query coordinate.
        start (NDArray[np.float64]): First segment endpoint.
        end (NDArray[np.float64]): Second segment endpoint.

    Returns:
        NDArray[np.float64]: Closest coordinate on the segment.
    """
    delta = end - start
    square = float(delta @ delta)
    fraction = 0.0 if square == 0 else float(np.clip((point - start) @ delta / square, 0.0, 1.0))
    return start + fraction * delta


def infer_impacts(trajectory: Trajectory, *, tolerance: float = 0.25) -> tuple[Impact, ...]:
    """
    Associate near-contact motion segments with the actual board's pins and walls.

    Args:
        trajectory (Trajectory): One contiguous measured round.
        tolerance (float): Geometric tolerance in pixels, including coordinate quantization.

    Returns:
        tuple[Impact, ...]: Geometry-supported contact candidates with optional local speed ratios.

    Raises:
        ValueError: If the tolerance is invalid or the path lacks differentiable data.
    """
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 10:
        raise ValueError("Use a finite contact tolerance from zero to ten pixels")
    motion = ephemerides(trajectory)
    positions = motion[:, 1:3]
    board = trajectory.board
    if len(positions) * len(board.pins) > 20000000:
        raise ValueError("Contact inference exceeds twenty million frame/pin comparisons")
    centers = np.asarray(board.pins, dtype=np.float64).reshape(-1, 2)
    slope = board.wall_slant / board.height
    scale = math.sqrt(1 + slope * slope)
    candidates: list[Impact] = []
    previous_contact: dict[str, int] = {}
    for index in range(1, len(positions)):
        start, end = positions[index - 1], positions[index]
        displacement = end - start
        travel = max(float(np.linalg.norm(displacement)), float(np.linalg.norm(start - positions[max(0, index - 2)])))
        reach = tolerance + travel / 2
        contacts: list[tuple[str, NDArray[np.float64]]] = []
        if len(centers):
            square = float(displacement @ displacement)
            fractions = np.zeros(len(centers)) if square == 0 else np.clip(((centers - start) @ displacement) / square, 0, 1)
            closest = start + fractions[:, None] * displacement
            distance = np.linalg.norm(closest - centers, axis=1)
            for pin_index in np.flatnonzero(distance <= board.ball_r + board.pin_r + reach):
                # The closest-point normal is perpendicular to a swept segment and loses approach direction.
                # Use the incoming radial direction; uncertainty remains explicit for sub-frame contacts.
                radial = start - centers[pin_index]
                radius = float(np.linalg.norm(radial))
                if radius > 0:
                    contacts.append((f"pin:{pin_index}", radial / radius))
        left_normal = np.asarray((1.0, -slope), dtype=np.float64) / scale
        right_normal = np.asarray((-1.0, -slope), dtype=np.float64) / scale
        if min(float(start @ left_normal), float(end @ left_normal)) <= board.ball_r + reach:
            contacts.append(("wall:left", left_normal))
        if (
            min((board.width - start[0] - slope * start[1]) / scale, (board.width - end[0] - slope * end[1]) / scale)
            <= board.ball_r + reach
        ):
            contacts.append(("wall:right", right_normal))
        divider_start = np.asarray((board.width / 2, board.last_row_y), dtype=np.float64)
        divider_end = np.asarray((board.width / 2, board.height), dtype=np.float64)
        radial = end - _closest(end, divider_start, divider_end)
        distance = float(np.linalg.norm(radial))
        if 0 < distance <= board.ball_r + reach:
            contacts.append(("divider", radial / distance))

        for name, normal in contacts:
            # Separate repeated contact samples from new impacts; grazing/outgoing segments are not fresh strikes.
            if float(displacement @ normal) >= 0 or index - previous_contact.get(name, -100) <= 3:
                continue
            previous_contact[name] = index
            restitution: float | None = None
            tangential: float | None = None
            if 3 <= index < len(positions) - 3:
                incoming = (positions[index - 1] - positions[index - 3]) * trajectory.fps / 2
                outgoing = (positions[index + 3] - positions[index + 1]) * trajectory.fps / 2
                normal_in, normal_out = float(incoming @ normal), float(outgoing @ normal)
                if normal_in < -1 and normal_out >= 0:
                    restitution = -normal_out / normal_in
                tangent = np.asarray((-normal[1], normal[0]), dtype=np.float64)
                tangent_in = float(incoming @ tangent)
                if abs(tangent_in) > 1:
                    tangential = float(outgoing @ tangent) / tangent_in
            candidates.append(Impact(trajectory.samples[index].frame, name, float(normal[0]), float(normal[1]), restitution, tangential))
    return tuple(candidates)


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


def _clear_flight(positions: NDArray[np.float64], board: Board) -> bool:
    """
    Exclude windows whose finite-frame travel could conceal a sub-frame contact.

    Args:
        positions (NDArray[np.float64]): Consecutive two-dimensional positions in one local window.
        board (Board): Known static geometry.

    Returns:
        bool: Whether pins, walls, divider, and floor remain beyond a conservative travel margin.
    """
    margin = 0.25 + 1.5 * float(np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
    if board.pins:
        centers = np.asarray(board.pins)
        separation = np.linalg.norm(positions[:, None, :] - centers[None, :, :], axis=2)
        if float(separation.min()) <= board.ball_r + board.pin_r + margin:
            return False
    slope = board.wall_slant / board.height
    scale = math.sqrt(1 + slope * slope)
    left = (positions[:, 0] - slope * positions[:, 1]) / scale
    right = (board.width - positions[:, 0] - slope * positions[:, 1]) / scale
    if float(min(left.min(), right.min())) <= board.ball_r + margin:
        return False
    if float(positions[:, 1].max()) + board.ball_r + margin >= board.height:
        return False
    near_divider = (positions[:, 1] >= board.last_row_y - board.ball_r - margin) & (
        np.abs(positions[:, 0] - board.width / 2) <= board.ball_r + margin
    )
    return not bool(near_divider.any())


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
