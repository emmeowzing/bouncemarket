"""
Condition a frozen finite launch quadrature on successive causal prefixes without rerunning physics.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from attrs import frozen

from bouncemarket.physics.server.mesh_records import WeightedLanding

if TYPE_CHECKING:
    from bouncemarket.physics.server.mesh_records import MeshParticlePath
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["LaunchHistoryForecast", "launch_history_forecasts"]


@frozen
class LaunchHistoryForecast:
    """
    Keep finite launch-history samples separate from adaptive interval evidence and current-state simulations.

    Attributes:
        frame (int): Last causal measured frame admitted.
        samples (int): Number of frozen initial launch paths, including those later contradicted.
        matching (int): Frozen paths matching every measured position through this cutoff.
        landings (tuple[WeightedLanding, ...]): Terminal positions weighted conditionally on matching finite quadrature.
        unresolved_mass (float): Matching weight without a terminal endpoint; one when no finite path matches.
        probability_right (float | None): Right endpoint mass plus half unfinished mass; absent without a matching landed sample.
    """

    frame: int
    samples: int
    matching: int
    landings: tuple[WeightedLanding, ...]
    unresolved_mass: float
    probability_right: float | None


def launch_history_forecasts(
    paths: tuple[MeshParticlePath, ...], trajectory: Trajectory, frames: tuple[int, ...]
) -> tuple[LaunchHistoryForecast, ...]:
    """
    Filter all frozen launch paths by observed prefixes while preserving their original stratum weights.

    Args:
        paths (tuple[MeshParticlePath, ...]): Caller-owned initial quadrature, normalized before subsequent observations.
        trajectory (Trajectory): Original contiguous 60 Hz source; later positions never enter an earlier cutoff.
        frames (tuple[int, ...]): Strictly increasing causal display cutoffs beginning at frame two or later.

    Returns:
        tuple[LaunchHistoryForecast, ...]: Approximate finite-history endpoint evidence, distinct from continuous interval bounds.
            Each path is checked only until its first contradiction; no source, weight or native simulation is changed.

    Raises:
        ValueError: If source cadence, cutoff ownership or finite quadrature weights are invalid.
    """
    if (
        trajectory.fps != 60
        or tuple(sample.frame for sample in trajectory.samples) != tuple(range(len(trajectory.samples)))
        or not frames
        or frames != tuple(sorted(set(frames)))
        or any(type(frame) is not int or not 2 <= frame < len(trajectory.samples) for frame in frames)
        or len(paths) > 4096
        or any(not math.isfinite(path.weight) or path.weight <= 0 or not path.positions for path in paths)
        or any(path.floor_x is not None and not math.isfinite(path.floor_x) for path in paths)
        or paths
        and not math.isclose(math.fsum(path.weight for path in paths), 1, abs_tol=1e-10)
    ):
        raise ValueError("Launch history needs contiguous causal cutoffs and normalized finite initial quadrature")
    active = paths
    previous = -1
    forecasts = []
    for frame in frames:
        # A rejected path cannot regain whole-history support; only newly admitted observations require comparison.
        active = tuple(
            path
            for path in active
            if len(path.positions) > frame
            and all(
                path.positions[index] == (trajectory.samples[index].x, trajectory.samples[index].y)
                for index in range(previous + 1, frame + 1)
            )
        )
        previous = frame
        total = math.fsum(path.weight for path in active)
        landings = tuple(
            WeightedLanding(path.floor_x, path.weight / total, "right" if path.floor_x >= trajectory.board.width / 2 else "left")
            for path in active
            if path.floor_x is not None
        )
        unresolved = math.fsum(path.weight for path in active if path.floor_x is None) / total if total else 1.0
        right = (
            min(1.0, max(0.0, math.fsum(item.weight for item in landings if item.outcome == "right") + unresolved / 2))
            if landings
            else None
        )
        forecasts.append(LaunchHistoryForecast(frame, len(paths), len(active), landings, unresolved, right))
    return tuple(forecasts)
