"""
Own the bounded offline physics-first study, retained source copies and pre-test model freeze.
"""

from __future__ import annotations

import json
import logging
import platform
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import torch

from bouncemarket.game.layout import require_canonical_layout
from bouncemarket.learning.datasets import split_rounds
from bouncemarket.learning.devices import execution_metadata
from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.studies.necessity.fitting import contact_examples, contact_losses, fit_controls
from bouncemarket.studies.necessity.records import CallObservation, NecessityReport, NecessitySettings, SourceBinding, StudySpecification
from bouncemarket.studies.necessity.replay import replay_methods
from bouncemarket.studies.necessity.scoring import paired_gains, score_observations, study_conclusion
from bouncemarket.studies.necessity.storage import write_record
from bouncemarket.trajectories.serialization import save_trajectory
from bouncemarket.visualization.provenance import source_digests

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    from bouncemarket.trajectories.records import Trajectory

__all__ = ["run_study", "runtime_digests"]

_LOGGER = logging.getLogger(__name__)


def runtime_digests() -> dict[str, str]:
    """
    Bind the study's source, physical transitions, pruning and numerical observations explicitly.

    Returns:
        dict[str, str]: Package-relative SHA-256 bindings without local filesystem paths.
    """
    return source_digests(
        (
            "studies/necessity/records.py",
            "studies/necessity/fitting.py",
            "studies/necessity/statistics.py",
            "studies/necessity/operations.py",
            "studies/necessity/replay.py",
            "studies/necessity/scoring.py",
            "studies/necessity/storage.py",
            "physics/server/contact.py",
            "physics/server/solver.py",
            "physics/server/enclosure.py",
            "physics/server/bounds.py",
            "physics/server/mesh.py",
            "physics/server/mesh_records.py",
            "physics/server/prior.py",
            "physics/server/records.py",
            "physics/calibration/impacts.py",
            "physics/calibration/geometry.py",
            "physics/calibration/records.py",
            "trajectories/kinematics.py",
            "trajectories/records.py",
            "trajectories/serialization.py",
            "learning/datasets.py",
            "learning/devices.py",
            "learning/fingerprints.py",
            "game/board.py",
            "game/layout.py",
            "storage.py",
        )
    )


def run_study(
    rounds: tuple[Trajectory, ...],
    output: Path,
    settings: NecessitySettings,
    *,
    source_revision: str,
    clock: Callable[[], float],
    timestamp: Callable[[], str],
    allow_synthetic: bool = False,
) -> NecessityReport:
    """
    Fit on whole development drops, freeze controls, and replay a separate common outer-test cohort.

    Args:
        rounds (tuple[Trajectory, ...]): Retained complete independent real drops, or a separately declared synthetic control.
        output (Path): New owned study generation; existing evidence is never overwritten.
        settings (NecessitySettings): Choices fixed before partitioning or fitting.
        source_revision (str): Actual checkout commit selected by the command boundary.
        clock (Callable[[], float]): Explicit monotonic timing source for total and per-forecast budgets.
        timestamp (Callable[[], str]): Actual UTC timestamp source, read only at orchestration boundaries.
        allow_synthetic (bool): Explicit admission for an all-synthetic control; mixing real and synthetic drops remains invalid.

    Returns:
        NecessityReport: Complete frozen controls, paired evidence and bounded conclusions; plots are a separate saved-data operation.

    Raises:
        ValueError: If input provenance, source identity, output ownership or the total study budget fails.
    """
    deadline = clock() + settings.total_seconds
    source = runtime_digests()
    synthetic = any(item.source == "synthetic" for item in rounds)
    if (
        not 8 <= len(rounds) <= 10000
        or any(not item.complete or item.fps != 60 for item in rounds)
        or synthetic
        and (not allow_synthetic or any(item.source != "synthetic" for item in rounds))
        or len(source_revision) != 40
        or any(value not in "0123456789abcdef" for value in source_revision)
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError(
            "Select eight or more independent 60 Hz drops, an explicit source commit and a new study; keep synthetic controls separate"
        )
    for trajectory in rounds:
        require_canonical_layout(trajectory.board)
    development, testing = split_rounds(rounds, settings.seed)
    training, validation = split_rounds(development, (settings.seed + 1) % 2**32)
    membership: dict[str, Literal["training", "validation", "test"]] = {item.round_id: "training" for item in training}
    membership.update({item.round_id: "validation" for item in validation})
    membership.update({item.round_id: "test" for item in testing})
    output.mkdir(parents=True, exist_ok=False)
    data = output / "data"
    retained = data / "rounds"
    retained.mkdir(parents=True)
    bindings = []
    _LOGGER.info(
        "Starting offline necessity study: %d training, %d inner validation and %d outer test drops",
        len(training),
        len(validation),
        len(testing),
    )
    for trajectory in rounds:
        if clock() >= deadline:
            raise ValueError("Necessity budget expired while retaining source copies; earlier evidence remains available")
        digest = save_trajectory(trajectory, retained / f"round-{trajectory.round_id}.json")
        bindings.append(
            SourceBinding(trajectory.round_id, trajectory.source, membership[trajectory.round_id], motion_fingerprint(trajectory), digest)
        )
    specification = StudySpecification(
        timestamp(),
        settings,
        source_revision,
        source,
        {
            "python": platform.python_version(),
            "torch": version("torch"),
            "numpy": version("numpy"),
            **execution_metadata(),
            "torch_threads": str(torch.get_num_threads()),
        },
        dataset_fingerprint(rounds),
        tuple(bindings),
    )
    write_record(specification, data / "specification.json")
    fit = fit_controls(training, validation, settings, timestamp=timestamp)
    if clock() >= deadline or runtime_digests() != source:
        raise ValueError("Study source changed or its budget expired during fitting; no outer-test replay was started")
    write_record(fit, data / "frozen-controls.json")
    size = 0
    with (data / "observations.jsonl").open("x", encoding="utf-8") as stream:

        def retain(observation: CallObservation) -> None:
            """
            Flush a complete sanitized forecast before processing another cutoff or settlement label.

            Args:
                observation (CallObservation): Owned replay evidence, without observer or local-path data.

            Returns:
                None: Preserves partial work if the bounded study is interrupted.

            Raises:
                ValueError: If the forecast audit reaches its explicit aggregate byte bound.
            """
            nonlocal size
            line = json.dumps(cattrs.unstructure(observation), allow_nan=False) + "\n"
            size += len(line.encode())
            if size > 64 * 1024**2:
                raise ValueError("Necessity forecast audit reached its 64-MiB bound; preserve the existing partial evidence")
            stream.write(line)
            stream.flush()

        observations = replay_methods(testing, fit.methods, settings, clock=clock, deadline=deadline, on_observation=retain)
    metrics = score_observations(observations, fit.methods, settings)
    gains = paired_gains(observations, settings)
    conclusion = study_conclusion(gains, metrics, fit.methods, settings)
    if synthetic:
        conclusion += " This is a synthetic control and does not establish generalization on real drops."
    losses = contact_losses(contact_examples(testing), fit.methods)
    if clock() >= deadline or runtime_digests() != source:
        raise ValueError(
            "Study source changed or its total budget expired; partial observations remain and no complete report was published"
        )
    report = NecessityReport(
        specification,
        fit,
        observations,
        metrics,
        gains,
        losses,
        conclusion,
        "Retrospective causal-prefix replay, not a committed live forecast or actual betting admission. "
        "Open cutoffs use the published close rule and full recorded geometry only for retrospective eligibility; "
        "future motion and settlement are removed from predictor inputs. A declared fixed contract cost yields "
        "hypothetical utility, not realized profit or market calibration. Contact ratios are geometry-supported "
        "finite-frame estimates with one-frame timing uncertainty; they can absorb quantization, gravity and normal-estimation error "
        "and do not uniquely identify microscopic restitution. All corrected probability bounds remain conditional "
        "on the fitted local law, "
        "exact board, resting launch and uniform 53-bit prior. Timed refinement is cooperative, with one small quantum "
        "and summary overhead measured explicitly; it is not a hard real-time guarantee. Missing/late forecasts abstain. "
        "Per-cutoff intervals are exploratory; only the predeclared primary cutoff governs the conclusion. A positive result needs a new "
        "untouched real confirmation cohort before generalizing or changing the default decision policy. "
        "No orders or default-model replacement.",
    )
    write_record(report, data / "necessity-report.json")
    _LOGGER.info("Completed offline zero-weight/scalar/shared-contact comparison: %s", conclusion)
    return report
