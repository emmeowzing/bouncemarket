"""
Estimate physical state from an explicitly bounded observed prefix.
"""

from __future__ import annotations

from bouncemarket.physics.records import BallState
from bouncemarket.trajectories.kinematics import ephemerides
from bouncemarket.trajectories.records import Trajectory

__all__ = ["prefix_state"]


def prefix_state(trajectory: Trajectory, frame: int) -> BallState:
    """
    Estimate current velocity using only measurements at or before a forecast cutoff.

    Args:
        trajectory (Trajectory): One measured example, possibly containing later evaluation truth.
        frame (int): Last frame permitted as a model observation.

    Returns:
        BallState: Last observed position and backward finite-difference velocity; spin is unobserved and initialized to zero.

    Raises:
        ValueError: If fewer than three consecutive prefix positions are available.
    """
    samples = tuple(sample for sample in trajectory.samples if sample.frame <= frame)
    if len(samples) < 3:
        raise ValueError("A forecast requires at least three observed prefix frames")
    prefix = Trajectory(
        f"{trajectory.round_id[:80]}-prefix",
        trajectory.source,
        trajectory.board,
        samples[-3:],
        fps=trajectory.fps,
        incomplete_reason="Forecast prefix has no new settlement result",
    )
    motion = ephemerides(prefix)
    last = motion[-1]
    return BallState(float(last[1]), float(last[2]), float(last[3]), float(last[4]), ax=float(last[5]), ay=float(last[6]))
