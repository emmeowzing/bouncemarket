"""
Sample actual launch outcomes and finite-time separation without coloring unprobed intervals.
"""

from __future__ import annotations

import math
from itertools import zip_longest
from typing import TYPE_CHECKING

from bouncemarket.physics.server.prior import LaunchPrior
from bouncemarket.physics.server.solver import simulate_server
from bouncemarket.studies.boundary.records import BoundarySettings, LaunchMap, LaunchSample, Sensitivity

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.physics.server.records import ServerTrace
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["launch_maps"]


def launch_maps(
    rounds: tuple[Trajectory, ...], settings: BoundarySettings, *, clock: Callable[[], float], deadline: float
) -> tuple[tuple[LaunchMap, ...], tuple[Sensitivity, ...]]:
    """
    Zoom into adjacent opposite matching probes from the first declared validation drops only.

    Args:
        rounds (tuple[Trajectory, ...]): Validation illustrations in retained source order, with no test-selection feedback.
        settings (BoundarySettings): Fixed prefix, strata, zoom and whole-study budgets.
        clock (Callable[[], float]): Explicit monotonic clock resolved by orchestration.
        deadline (float): Overall numerical-study deadline.

    Returns:
        tuple[tuple[LaunchMap, ...], tuple[Sensitivity, ...]]: Saved point maps and actual pre-landing separation traces.

    Raises:
        ValueError: If the bounded diagnostic work cannot finish within the whole-study allowance.
    """
    maps, sensitivity = [], []
    for trajectory in rounds[: settings.map_drops]:
        prior = LaunchPrior(trajectory.board.width)
        lower, upper = prior.condition(trajectory.samples[0].x)
        original_count = upper - lower
        frame = min(int(settings.map_seconds * trajectory.fps), len(trajectory.samples) - 1)
        traces: dict[float, ServerTrace] = {}
        for level in range(settings.map_levels):
            # Retain the bracketing endpoints so a boundary at an exact canonical start cannot vanish from the next zoom.
            keys = sorted({lower + (upper - lower - 1) * index // (settings.map_points - 1) for index in range(settings.map_points)})
            edges = [lower, *((left + right) // 2 + 1 for left, right in zip(keys, keys[1:], strict=False)), upper]
            samples = []
            for key, left, right in zip(keys, edges, edges[1:], strict=False):
                if clock() >= deadline:
                    raise ValueError("Boundary diagnostic budget expired; preserve partial numerical evidence")
                start = prior.start(key)
                if start not in traces:
                    traces[start] = simulate_server(trajectory.board, start, frames=1800)
                trace = traces[start]
                matching = len(trace.states) > frame and all(
                    (round(state.x, 1), round(state.y, 1)) == (sample.x, sample.y)
                    for state, sample in zip(trace.states[: frame + 1], trajectory.samples[: frame + 1], strict=False)
                )
                samples.append(
                    LaunchSample(
                        key,
                        start,
                        (right - left) / original_count,
                        matching,
                        trace.outcome,
                        tuple((contact.step, contact.collider) for contact in trace.contacts),
                    )
                )
            maps.append(LaunchMap(trajectory.round_id, level, frame, lower, upper, original_count, tuple(samples)))

            # Selection is diagnostic and uses validation only. Missing sampled opposition ends this zoom honestly.
            pair = next(
                (
                    (left, right)
                    for left, right in zip(samples, samples[1:], strict=False)
                    if left.matching
                    and right.matching
                    and left.outcome is not None
                    and right.outcome is not None
                    and left.outcome != right.outcome
                ),
                None,
            )
            if pair is None:
                break
            a, b = pair
            if level == 0:
                first, second = traces[a.start_x], traces[b.start_x]
                distances = tuple(math.hypot(sa.x - sb.x, sa.y - sb.y) for sa, sb in zip(first.states, second.states, strict=False))
                different = next(
                    (
                        min(contact.step for contact in (ca, cb) if contact is not None) / 240
                        for ca, cb in zip_longest(first.contacts, second.contacts)
                        if ca is None or cb is None or (ca.step, ca.collider) != (cb.step, cb.collider)
                    ),
                    None,
                )
                sensitivity.append(Sensitivity(trajectory.round_id, a.start_x, b.start_x, distances, different))
            lower, upper = a.key, b.key + 1
    return tuple(maps), tuple(sensitivity)
