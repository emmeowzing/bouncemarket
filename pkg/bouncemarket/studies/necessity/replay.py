"""
Replay frozen physics controls at common causal cutoffs with equal cooperative forecast budgets.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Literal

from attrs import evolve

from bouncemarket.physics.server.mesh import AdaptiveStartMesh
from bouncemarket.studies.necessity.records import CallObservation, MethodDefinition, NecessitySettings

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.trajectories.records import Trajectory

__all__ = ["hypothetical_call", "replay_methods"]

_LOGGER = logging.getLogger(__name__)


def hypothetical_call(lower: float | None, upper: float | None, *, cost: float, minimum_edge: float) -> Literal["left", "right"] | None:
    """
    Call a side only when its worst-case conditional probability exceeds the declared cost and edge.

    Args:
        lower (float | None): Conditional lower right probability; absent for inconsistent support.
        upper (float | None): Conditional upper right probability.
        cost (float): Hypothetical cost for one unit of either side.
        minimum_edge (float): Predeclared required positive lower-bound net value.

    Returns:
        Literal["left", "right"] | None: Robust conditional side or explicit abstention.

    Raises:
        ValueError: If bounds or decision inputs are invalid.
    """
    if (
        not math.isfinite(cost)
        or not 0 < cost < 1
        or not math.isfinite(minimum_edge)
        or not 0 <= minimum_edge < 1
        or (lower is None) != (upper is None)
        or lower is not None
        and upper is not None
        and (not math.isfinite(lower) or not math.isfinite(upper) or not 0 <= lower <= upper <= 1)
    ):
        raise ValueError("Use ordered zero-to-one probability bounds and finite hypothetical decision inputs")
    if lower is None or upper is None:
        return None
    right_edge, left_edge = lower - cost, 1 - upper - cost
    if max(right_edge, left_edge) <= minimum_edge:
        return None
    return "left" if left_edge > right_edge else "right"


def replay_methods(
    testing: tuple[Trajectory, ...],
    methods: tuple[MethodDefinition, ...],
    settings: NecessitySettings,
    *,
    clock: Callable[[], float],
    deadline: float,
    on_observation: Callable[[CallObservation], None],
) -> tuple[CallObservation, ...]:
    """
    Emit forecasts without waiting for every branch, retaining unresolved mass across successive cutoffs.

    Args:
        testing (tuple[Trajectory, ...]): Independent outer-test drops, unavailable to fitting and material selection.
        methods (tuple[MethodDefinition, ...]): Frozen physics ablations in declared order.
        settings (NecessitySettings): Common cutoff, compute and hypothetical-cost choices.
        clock (Callable[[], float]): Explicit monotonic timing source supplied at orchestration.
        deadline (float): Overall study deadline using the same clock.
        on_observation (Callable[[CallObservation], None]): Caller-owned append/flush sink preserving partial evidence.

    Returns:
        tuple[CallObservation, ...]: Every same-drop/method/cutoff observation, including unavailable and closed cases.

    Raises:
        ValueError: If a source is incomplete or the overall budget expires before the full comparison finishes.
    """
    observations = []
    for index, trajectory in enumerate(testing):
        if not trajectory.complete or trajectory.outcome not in {"left", "right"} or trajectory.fps != 60:
            raise ValueError("Necessity replay requires independent complete 60 Hz drops with retained settlement")
        close = next((sample.frame - 12 for sample in trajectory.samples if round(sample.y, 1) > trajectory.board.last_row_y), None)
        close = max(0, close) if close is not None else None
        meshes = {
            method.key: AdaptiveStartMesh(trajectory.board, config=settings.mesh, correction=method.correction)
            for method in methods
            if method.available
        }
        for seconds in settings.times:
            frame = int(seconds * trajectory.fps)
            present = frame < len(trajectory.samples)
            modeled_open = present and close is not None and frame < close
            for method in methods:
                probability = lower = upper = None
                unresolved, elapsed, started, consistent = 1.0, 0.0, 0, 0
                on_time = True
                pick: Literal["left", "right"] | None = None
                status = method.reason if not method.available else "Cutoff is after the retrospective published-rule close"
                if not present:
                    status = "Recorded motion ended before this predeclared cutoff"
                if method.available and modeled_open:
                    if deadline - clock() < settings.forecast_seconds + settings.deadline_slack_seconds:
                        raise ValueError("Necessity study budget expired; retained partial observations are not a complete comparison")
                    prefix = evolve(
                        trajectory,
                        samples=trajectory.samples[: frame + 1],
                        arrivals=(),
                        result_added=False,
                        outcome=None,
                        complete=False,
                        incomplete_reason="Retrospective causal cutoff without settlement or future positions",
                    )
                    before = clock()
                    forecast = meshes[method.key].update(prefix, frame, budget_seconds=settings.forecast_seconds, clock=clock)
                    elapsed = max(0.0, clock() - before)
                    on_time = elapsed <= settings.forecast_seconds + settings.deadline_slack_seconds
                    probability, lower, upper = (
                        forecast.probability_right,
                        forecast.probability_right_lower,
                        forecast.probability_right_upper,
                    )
                    unresolved, started, consistent = forecast.unresolved_mass, forecast.simulated_starts, forecast.consistent_starts
                    status = forecast.status
                    if on_time:
                        pick = hypothetical_call(lower, upper, cost=settings.call_cost, minimum_edge=settings.minimum_edge)
                    else:
                        status = "Late forecast retained as an abstention; " + status
                utility = float(pick == trajectory.outcome) - settings.call_cost if pick is not None else 0.0
                observation = CallObservation(
                    method.key,
                    trajectory.round_id,
                    seconds,
                    frame if present else None,
                    modeled_open,
                    elapsed,
                    on_time,
                    probability,
                    lower,
                    upper,
                    unresolved,
                    started,
                    consistent,
                    pick,
                    utility,
                    trajectory.outcome,
                    status,
                )
                on_observation(observation)
                observations.append(observation)
        _LOGGER.info("Replayed frozen controls on %d/%d independent test drops; no orders were submitted", index + 1, len(testing))
    return tuple(observations)
