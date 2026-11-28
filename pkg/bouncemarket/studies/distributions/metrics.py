"""
Summarize one independent drop's contacts, landing, and speeds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from attrs import frozen

from bouncemarket.physics.calibration.impacts import infer_impacts
from bouncemarket.trajectories.kinematics import ephemerides

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["RoundSummary", "summarize_round"]


@frozen
class RoundSummary:
    """
    Retain one drop's measurements without confusing contact inference with exact impulses.

    Attributes:
        round_id (str): Stored independent example identifier.
        source (str): Live, historical, or synthetic acquisition category.
        bounces (int): Geometry-supported inferred contact candidates, with one-frame uncertainty.
        pin_bounces (int): Candidates associated with a pin.
        wall_bounces (int): Candidates associated with a wall or divider.
        landing_fraction (float): Final measured horizontal position divided by board width.
        outcome (str): Published left/right market result.
        minimum_speed (float): Minimum norm of per-frame estimated velocity in pixels/second.
        maximum_speed (float): Maximum norm of per-frame estimated velocity in pixels/second.
        maximum_acceleration (float): Maximum norm of estimated acceleration in pixels/second squared.
    """

    round_id: str
    source: str
    bounces: int
    pin_bounces: int
    wall_bounces: int
    landing_fraction: float
    outcome: str
    minimum_speed: float
    maximum_speed: float
    maximum_acceleration: float


def summarize_round(trajectory: Trajectory) -> RoundSummary:
    """
    Reduce a complete independent round to transparent distribution inputs.

    Args:
        trajectory (Trajectory): Complete contiguous launch-to-settlement evidence.

    Returns:
        RoundSummary: Contact counts, landing, and full-round velocity/acceleration extrema.

    Raises:
        ValueError: If an incomplete round is supplied.
    """
    if not trajectory.complete or trajectory.outcome is None:
        raise ValueError("Distribution inputs require complete independently settled rounds")
    impacts = infer_impacts(trajectory)
    motion = ephemerides(trajectory)
    speeds = np.linalg.norm(motion[:, 3:5], axis=1)
    return RoundSummary(
        trajectory.round_id,
        trajectory.source,
        len(impacts),
        sum(impact.collider.startswith("pin:") for impact in impacts),
        sum(not impact.collider.startswith("pin:") for impact in impacts),
        trajectory.samples[-1].x / trajectory.board.width,
        trajectory.outcome,
        float(speeds.min()),
        float(speeds.max()),
        float(np.linalg.norm(motion[:, 5:7], axis=1).max()),
    )
