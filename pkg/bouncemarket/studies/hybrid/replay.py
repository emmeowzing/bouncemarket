"""
Replay fixed native contact laws at common causal cutoffs and identical per-call compute caps.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from attrs import evolve

from bouncemarket.physics.server.mesh import AdaptiveStartMesh
from bouncemarket.physics.server.mesh_records import MeshConfig
from bouncemarket.studies.hybrid.predictor import HybridArtifact, HybridPredictor
from bouncemarket.studies.hybrid.records import HybridObservation

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.studies.hybrid.records import HybridMethod, HybridSettings
    from bouncemarket.studies.live.predictors import ForecastMethod
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["replay_hybrids"]

_LOGGER = logging.getLogger(__name__)


def replay_hybrids(
    rounds: tuple[Trajectory, ...],
    methods: tuple[HybridMethod, ...],
    settings: HybridSettings,
    *,
    phase: str,
    direct: ForecastMethod,
    source_revision: str,
    clock: Callable[[], float],
    on_observation: Callable[[HybridObservation], None],
    deadline: float | None = None,
) -> tuple[HybridObservation, ...]:
    """
    Emit frozen outcome forecasts from causal prefixes, preserving late, closed, unsupported and unfinished evidence.

    Args:
        rounds (tuple[Trajectory, ...]): Assigned independent source drops with later complete settlement.
        methods (tuple[HybridMethod, ...]): Frozen laws and explicitly named neutral/direct/launch-mesh controls.
        settings (HybridSettings): Shared causal cutoffs, finite state assumptions and full compute cap.
        phase (str): Explicit selection, calibration, test or sensitivity identity.
        direct (ForecastMethod): Previously frozen packaged direct-classification control.
        source_revision (str): Source commit bound before fitting.
        clock (Callable[[], float]): Explicit monotonic orchestration clock.
        on_observation (Callable[[HybridObservation], None]): Append/flush evidence sink owned by the caller.
        deadline (float | None): Optional overall run deadline on the same explicit clock.

    Returns:
        tuple[HybridObservation, ...]: One causal forecast per requested method/drop/cutoff, with no orders or network access.

    Raises:
        ValueError: If a source is not complete, contiguous 60 Hz evidence or overlaps the direct control's training IDs.
    """
    observations = []
    for index, trajectory in enumerate(rounds):
        if not trajectory.complete or trajectory.fps != 60 or trajectory.outcome is None:
            raise ValueError("Hybrid replay requires complete independent 60 Hz drops with retained settlement")
        if any(method.key == "direct-default" for method in methods) and trajectory.round_id in direct.training_ids:
            raise ValueError("The frozen direct control cannot be evaluated on one of its own training drops")
        close_frame = next(
            (max(0, sample.frame - 12) for sample in trajectory.samples if round(sample.y, 1) > trajectory.board.last_row_y), None
        )
        predictors = {
            method.key: HybridPredictor(
                HybridArtifact(
                    "hybrid-contact-v1",
                    method.key,
                    method.correction,
                    settings.hypotheses,
                    settings.forecast_seconds,
                    1.0,
                    (),
                    (),
                    "not-fitted-at-inference",
                    source_revision,
                ),
                clock,
            )
            for method in methods
            if method.key not in {"neutral-half", "direct-default", "launch-mesh"}
        }
        mesh = AdaptiveStartMesh(
            trajectory.board, config=MeshConfig(initial_cells=1, max_points=256, max_cells=48, horizon=settings.hypotheses.horizon)
        )
        for seconds in settings.times:
            frame = round(seconds * 60)
            present = frame < len(trajectory.samples)
            modeled_open = present and close_frame is not None and frame < close_frame
            prefix = evolve(
                trajectory,
                samples=trajectory.samples[: min(frame + 1, len(trajectory.samples))],
                arrivals=(),
                result_added=False,
                outcome=None,
                complete=False,
                incomplete_reason="Causal hybrid replay without future motion or settlement",
            )
            for method in methods:
                if deadline is not None and clock() >= deadline:
                    raise ValueError("Hybrid study deadline expired; retained partial forecasts are not a completed comparison")
                probability = lower = upper = None
                elapsed, unresolved, compatible, anchor = 0.0, 1.0, 0, None
                on_time = True
                status = "Cutoff is unavailable or after the retrospective published-rule market close"
                if modeled_open:
                    before = clock()
                    if method.key == "neutral-half":
                        probability, unresolved, status = 0.5, 0.0, "Fixed neutral control"
                    elif method.key == "direct-default":
                        value = direct.predict(prefix, frame)
                        probability, unresolved, status = (
                            value.probability_right,
                            0.0,
                            "Frozen direct position classifier; no history state",
                        )
                    elif method.key == "launch-mesh":
                        forecast = mesh.update(prefix, frame, budget_seconds=settings.forecast_seconds, clock=clock)
                        probability, lower, upper = (
                            forecast.probability_right,
                            forecast.probability_right_lower,
                            forecast.probability_right_upper,
                        )
                        unresolved, compatible, status = forecast.unresolved_mass, forecast.consistent_starts, forecast.status
                        anchor = 0
                    else:
                        value = predictors[method.key](prefix, frame)
                        probability, lower, upper = value.probability_right, value.lower, value.upper
                        if value.hypotheses is not None:
                            native = value.hypotheses
                            unresolved, compatible, anchor = native.unresolved_mass, native.compatible, native.anchor_frame
                            status = native.status if probability is not None else value.unavailable_reason
                    elapsed = max(0.0, clock() - before)
                    on_time = elapsed <= settings.forecast_seconds + 0.005
                    if not on_time:
                        probability = None
                        status = "Late forecast retained as an abstention"
                observation = HybridObservation(
                    phase,
                    method.key,
                    trajectory.round_id,
                    seconds,
                    modeled_open,
                    probability,
                    lower,
                    upper,
                    unresolved,
                    elapsed,
                    on_time,
                    compatible,
                    anchor,
                    trajectory.outcome == "right",
                    status,
                )
                on_observation(observation)
                observations.append(observation)
        _LOGGER.info("Replayed %s forecasts on %d/%d independent drops with %d frozen methods", phase, index + 1, len(rounds), len(methods))
    return tuple(observations)
