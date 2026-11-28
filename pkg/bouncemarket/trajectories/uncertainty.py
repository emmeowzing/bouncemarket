"""
Bound retrospective finite differences under an explicit per-coordinate rounding assumption.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bouncemarket.trajectories.records import Trajectory

__all__ = ["motion_rounding_radius"]


def motion_rounding_radius(trajectory: Trajectory, *, quantization: float = 0.1) -> NDArray[np.float64]:
    """
    Propagate a coordinate box through the same second-order finite differences as the stored ephemerides.

    Args:
        trajectory (Trajectory): One round with at least three contiguous measured samples.
        quantization (float): Full position-rounding step, greater than zero and at most ten pixels.

    Returns:
        NDArray[np.float64]: Owned nonnegative radii for columns t, x, y, vx, vy, ax and ay.
            Time is exact server-frame time here; unknown clock offset and hidden forces are outside these bounds.

    Raises:
        ValueError: If samples are not contiguous or the rounding assumption is invalid.
    """
    count = len(trajectory.samples)
    if (
        count < 3
        or any(right.frame != left.frame + 1 for left, right in zip(trajectory.samples, trajectory.samples[1:], strict=False))
        or not math.isfinite(quantization)
        or not 0 < quantization <= 10
    ):
        raise ValueError("Use at least three contiguous samples and a positive bounded coordinate-rounding step")
    half_rate = trajectory.fps / 2
    rows: list[dict[int, float]] = [{0: -3 * half_rate, 1: 4 * half_rate, 2: -half_rate}]
    rows.extend({index - 1: -half_rate, index + 1: half_rate} for index in range(1, count - 1))
    rows.append({count - 3: half_rate, count - 2: -4 * half_rate, count - 1: 3 * half_rate})
    radius = np.zeros((count, 7), dtype=np.float64)
    radius[:, 1:3] = quantization / 2

    # Compose sparse stencils before taking absolute values, preserving cancellation and keeping memory linear in samples.
    for index, row in enumerate(rows):
        second: dict[int, float] = {}
        for middle, weight in row.items():
            for source, coefficient in rows[middle].items():
                second[source] = second.get(source, 0.0) + weight * coefficient
        radius[index, 3:5] = quantization / 2 * math.fsum(abs(value) for value in row.values())
        radius[index, 5:7] = quantization / 2 * math.fsum(abs(value) for value in second.values())
    return radius
