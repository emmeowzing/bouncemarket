"""
Infer contact normals and restitution with explicit frame uncertainty.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.trajectories.kinematics import ephemerides
from bouncemarket.trajectories.records import Trajectory

if TYPE_CHECKING:
    from numpy.typing import NDArray

from bouncemarket.physics.calibration.geometry import _closest
from bouncemarket.physics.calibration.records import Impact

__all__ = ["infer_impacts"]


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
