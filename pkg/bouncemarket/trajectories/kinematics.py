"""
Derive retrospective motion within one contiguous independent round.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray
from bouncemarket.trajectories.records import Trajectory

__all__ = ["ephemerides"]


def ephemerides(trajectory: Trajectory) -> NDArray[np.float64]:
    """
    Derive time, velocity, and acceleration within one contiguous round.

    Args:
        trajectory (Trajectory): One round with at least three consecutive measured frames.

    Returns:
        NDArray[np.float64]: Columns t, x, y, vx, vy, ax, ay in seconds, pixels, pixels/second, and pixels/second squared.

    Raises:
        ValueError: If differentiation would cross a missing frame or lacks enough samples.
    """
    frames = np.asarray([sample.frame for sample in trajectory.samples], dtype=np.float64)
    if len(frames) < 3 or not np.all(np.diff(frames) == 1):
        raise ValueError("Ephemerides require at least three consecutive frames from one round")
    positions = np.asarray([(sample.x, sample.y) for sample in trajectory.samples], dtype=np.float64)
    times = frames / trajectory.fps
    velocity = np.gradient(positions, 1.0 / trajectory.fps, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, 1.0 / trajectory.fps, axis=0, edge_order=2)
    return np.column_stack((times, positions, velocity, acceleration))
