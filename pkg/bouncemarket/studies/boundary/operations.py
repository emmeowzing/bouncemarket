"""
Own bounded retrospective boundary replay and retain each measured posterior before plotting.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import platform
from typing import TYPE_CHECKING, Literal

import cattrs
from attrs import evolve

from bouncemarket.game.layout import require_canonical_layout
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.storage import publish_bytes
from bouncemarket.studies.boundary.diagnostics import launch_maps
from bouncemarket.studies.boundary.records import BoundaryObservation, BoundaryReport, BoundarySettings
from bouncemarket.studies.boundary.scoring import conclusion, paired_gains, score_observations
from bouncemarket.studies.live.boundary import BoundaryStrategy, strategy_mesh
from bouncemarket.studies.matrix.storage import study_path
from bouncemarket.studies.necessity.storage import read_report as read_cohort
from bouncemarket.studies.necessity.storage import write_record
from bouncemarket.trajectories.serialization import load_trajectory
from bouncemarket.visualization.provenance import source_digests

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from bouncemarket.trajectories.records import Trajectory

__all__ = ["replay", "run_study", "runtime_digests"]

_LOGGER = logging.getLogger(__name__)
_POLICIES: tuple[Literal["uniform", "boundary"], ...] = ("uniform", "boundary")


def runtime_digests() -> dict[str, str]:
    """
    Bind actual strategy, solver, evidence, and scoring implementations.

    Returns:
        dict[str, str]: Package-relative source digests without private local paths.
    """
    paths = tuple(
        f"physics/server/{name}.py" for name in ("records", "solver", "prior", "bounds", "contact", "enclosure", "mesh", "mesh_records")
    )
    paths += tuple(f"studies/boundary/{name}.py" for name in ("records", "scoring", "diagnostics", "operations", "storage"))
    return source_digests(
        (
            *paths,
            "studies/live/boundary.py",
            "studies/necessity/statistics.py",
            "studies/necessity/storage.py",
            "trajectories/serialization.py",
        )
    )


def replay(
    rounds: tuple[Trajectory, ...],
    settings: BoundarySettings,
    *,
    clock: Callable[[], float],
    deadline: float,
    retain: Callable[[BoundaryObservation], None],
) -> tuple[BoundaryObservation, ...]:
    """
    Compare two equal-budget posteriors and derive both readouts from each without duplicate integration.

    Args:
        rounds (tuple[Trajectory, ...]): Whole-drop test cohort with retained retrospective labels.
        settings (BoundarySettings): Choices fixed before replay.
        clock (Callable[[], float]): Explicit monotonic timing source.
        deadline (float): Whole-study completion deadline.
        retain (Callable[[BoundaryObservation], None]): Caller-owned flushed partial-evidence sink.

    Returns:
        tuple[BoundaryObservation, ...]: Full cutoff/runtime/policy grid, including ineligible and late cases.

    Raises:
        ValueError: If the source contract or numerical-study budget is violated.
    """
    observations = []
    for index, trajectory in enumerate(rounds):
        if not trajectory.complete or trajectory.outcome not in ("left", "right") or trajectory.fps != 60:
            raise ValueError("Boundary replay requires complete independent 60 Hz drops with later settlement")
        close = next((sample.frame - 12 for sample in trajectory.samples if round(sample.y, 1) > trajectory.board.last_row_y), None)
        for budget in settings.budgets:
            meshes = {policy: strategy_mesh(trajectory, BoundaryStrategy(policy, "mass", budget)) for policy in _POLICIES}
            for seconds in settings.times:
                frame = int(seconds * trajectory.fps)
                completion_frame = frame + math.ceil((budget + settings.slack_seconds) * trajectory.fps)
                eligible = frame < len(trajectory.samples) and close is not None and completion_frame < close
                prefix = evolve(
                    trajectory,
                    samples=trajectory.samples[: frame + 1],
                    arrivals=(),
                    outcome=None,
                    result_added=False,
                    complete=False,
                    incomplete_reason="Retrospective causal prefix, with future positions and settlement removed",
                )
                # Alternate work order by drop to reduce consistent first/second policy timing bias.
                for policy in _POLICIES if index % 2 == 0 else tuple(reversed(_POLICIES)):
                    forecast = readout = None
                    elapsed, on_time = 0.0, False
                    if eligible:
                        if deadline - clock() < budget + settings.slack_seconds:
                            raise ValueError("Boundary study budget expired; retained partial observations are incomplete")
                        before = clock()
                        forecast = meshes[policy].update(prefix, frame, budget_seconds=budget, clock=clock)
                        readout = meshes[policy].readout()
                        elapsed = max(0.0, clock() - before)
                        on_time = (
                            elapsed <= budget + settings.slack_seconds and close is not None and frame + elapsed * trajectory.fps < close
                        )
                    observation = BoundaryObservation(
                        trajectory.round_id, seconds, budget, policy, eligible, on_time, elapsed, forecast, readout, trajectory.outcome
                    )
                    retain(observation)
                    observations.append(observation)
        _LOGGER.info("Compared equal-budget boundary strategies on %d/%d retained test drops", index + 1, len(rounds))
    return tuple(observations)


def run_study(
    cohort_report: Path,
    output: Path,
    settings: BoundarySettings,
    *,
    source_revision: str,
    clock: Callable[[], float],
    timestamp: Callable[[], str],
) -> BoundaryReport:
    """
    Reuse the earlier declared test partition and separate validation illustrations without collecting or fitting.

    Args:
        cohort_report (Path): Earlier necessity report with frozen whole-drop assignments and adjacent retained rounds.
        output (Path): New study root; existing evidence is never overwritten.
        settings (BoundarySettings): Predeclared factorial, primary, and illustration choices.
        source_revision (str): Actual committed source revision resolved by the command boundary.
        clock (Callable[[], float]): Explicit monotonic source for all work budgets.
        timestamp (Callable[[], str]): Actual UTC recording-time provider.

    Returns:
        BoundaryReport: Complete retained measurements ready for simulation-free rendering.

    Raises:
        ValueError: If cohort/source bindings, destination ownership, real-data admission or total budget fails.
    """
    deadline = clock() + settings.total_seconds
    source = runtime_digests()
    cohort = read_cohort(cohort_report)
    bindings = tuple(item for item in cohort.specification.sources if item.partition == "test")
    bindings += tuple(item for item in cohort.specification.sources if item.partition == "validation")[: settings.map_drops]
    if (
        output.exists()
        or output.is_symlink()
        or len(bindings) > 10000
        or not any(item.partition == "test" for item in bindings)
        or any(item.source == "synthetic" for item in bindings)
        or len(source_revision) != 40
        or any(value not in "0123456789abcdef" for value in source_revision)
    ):
        raise ValueError("Use an earlier real whole-drop cohort, a committed source revision and a new boundary-study destination")
    rounds = []
    raw = []
    source_bytes = 0
    for binding in bindings:
        path = study_path(cohort_report.parent, f"rounds/round-{binding.round_id}.json")
        source_bytes += path.stat().st_size
        if clock() >= deadline or source_bytes > 256 * 1024**2:
            raise ValueError("Boundary cohort exceeded its total-time or 256-MiB source-byte bound")
        trajectory = load_trajectory(path)
        data = path.read_bytes()
        require_canonical_layout(trajectory.board)
        if (
            hashlib.sha256(data).hexdigest() != binding.record_sha256
            or motion_fingerprint(trajectory) != binding.motion_sha256
            or trajectory.round_id != binding.round_id
            or trajectory.source != binding.source
        ):
            raise ValueError("A retained boundary cohort record differs from its earlier frozen binding")
        rounds.append(trajectory)
        raw.append(data)
    output.mkdir(parents=True, exist_ok=False)
    data_root = output / "data"
    data_root.mkdir()
    for binding, data in zip(bindings, raw, strict=True):
        path = study_path(data_root, f"rounds/round-{binding.round_id}.json")
        path.parent.mkdir(exist_ok=True)
        publish_bytes(data, path)
    cohort_sha = hashlib.sha256(cohort_report.read_bytes()).hexdigest()
    created = timestamp()
    write_record(
        {
            "settings": settings,
            "sources": bindings,
            "source_revision": source_revision,
            "source_digests": source,
            "cohort_report_sha256": cohort_sha,
            "created_utc": created,
        },
        data_root / "specification.json",
    )
    _LOGGER.info(
        "Starting retrospective four-arm boundary study on %d reused test drops; primary %.3fs / %.3fs",
        sum(item.partition == "test" for item in bindings),
        settings.primary_seconds,
        settings.primary_budget,
    )
    size = 0
    with (data_root / "observations.jsonl").open("x", encoding="utf-8") as stream:

        def retain(observation: BoundaryObservation) -> None:
            """
            Flush each complete posterior measurement before advancing to another cutoff.

            Args:
                observation (BoundaryObservation): Sanitized source-bound evidence without credentials or local paths.

            Returns:
                None: Preserves partial numerical work independently of rendering.

            Raises:
                ValueError: If the retained forecast stream exceeds its explicit byte bound.
            """
            nonlocal size
            line = json.dumps(cattrs.unstructure(observation), allow_nan=False) + "\n"
            size += len(line.encode())
            if size > 64 * 1024**2:
                raise ValueError("Boundary observations reached their 64-MiB evidence bound")
            stream.write(line)
            stream.flush()

        testing = tuple(trajectory for trajectory, binding in zip(rounds, bindings, strict=True) if binding.partition == "test")
        observations = replay(testing, settings, clock=clock, deadline=deadline, retain=retain)
    metrics, gains = score_observations(observations, settings), paired_gains(observations, settings)
    validation = tuple(trajectory for trajectory, binding in zip(rounds, bindings, strict=True) if binding.partition == "validation")
    maps, sensitivity = launch_maps(validation, settings, clock=clock, deadline=deadline)
    if clock() >= deadline or runtime_digests() != source:
        raise ValueError("Boundary source changed or study budget expired; retained observations are not a complete study")
    report = BoundaryReport(
        settings,
        created,
        source_revision,
        source,
        {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system()},
        cohort_sha,
        bindings,
        observations,
        metrics,
        gains,
        maps,
        sensitivity,
        conclusion(gains, settings),
    )
    write_record(report, data_root / "boundary-report.json")
    _LOGGER.info("Completed stored-drop boundary comparison: %s", report.conclusion)
    return report
