"""
Measure initial collision-free horizontal motion before selecting launch-force terms.
"""

from __future__ import annotations

import numpy as np
from attrs import frozen

from bouncemarket.trajectories.records import Trajectory

__all__ = ["LaunchEvidence", "launch_evidence"]


@frozen
class LaunchEvidence:
    """
    Retain measured launch drift without claiming sub-quantization force identification.

    Attributes:
        round_id (str): Independent recorded round identity.
        source (str): Acquisition source.
        frames (int): Consecutive positions before the earliest possible pin/floor contact.
        duration_seconds (float): Measured collision-free prefix duration.
        horizontal_span_pixels (float): Observed maximum minus minimum x.
        fitted_horizontal_acceleration (float): Quadratic position-fit estimate in pixels/second squared.
        stationary_launch (bool): Observed frame-zero launch with at least twelve constant-x measurements.
    """

    round_id: str
    source: str
    frames: int
    duration_seconds: float
    horizontal_span_pixels: float
    fitted_horizontal_acceleration: float
    stationary_launch: bool


def launch_evidence(trajectory: Trajectory) -> LaunchEvidence:
    """
    Inspect launch positions before any pin can reach the finite-radius ball.

    Args:
        trajectory (Trajectory): One contiguous recorded round, kept caller-owned.

    Returns:
        LaunchEvidence: Position-based estimate and a conservative stationary-launch selection flag.
    """
    board = trajectory.board
    cutoff = min((y for _, y in board.pins), default=board.height) - board.pin_r - board.ball_r
    prefix = []
    for sample in trajectory.samples:
        if sample.y >= cutoff:
            break
        prefix.append(sample)
    if len(prefix) < 3:
        return LaunchEvidence(trajectory.round_id, trajectory.source, len(prefix), 0, 0, 0, False)
    times = np.asarray([(sample.frame - prefix[0].frame) / trajectory.fps for sample in prefix])
    horizontal = np.asarray([sample.x - prefix[0].x for sample in prefix])
    acceleration = float(2 * np.polynomial.polynomial.polyfit(times, horizontal, 2)[2])
    span = float(np.ptp(horizontal))
    stationary = trajectory.start_observed and prefix[0].frame == 0 and len(prefix) >= 12 and span == 0
    return LaunchEvidence(trajectory.round_id, trajectory.source, len(prefix), float(times[-1]), span, acceleration, stationary)
