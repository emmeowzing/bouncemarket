"""
Commit complete observed-open batches and score one shared causal cutoff per independent drop.
"""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import TYPE_CHECKING
from uuid import uuid4

import cattrs
from attrs import define, field

from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.studies.live.comparison import ComparisonRecorder
from bouncemarket.studies.matrix.acquisition import collect_cohort, inventory, utc_now
from bouncemarket.studies.matrix.fitting import load_methods
from bouncemarket.studies.matrix.records import DropPrediction, ForecastBatch, FrozenMatrix, MatrixManifest, MatrixReport, MethodScore
from bouncemarket.studies.matrix.storage import audit_segments, save_record, study_path
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from bouncemarket.game.models import GameState, PlayerConfig
    from bouncemarket.studies.live.comparison import AuditStream
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["MatrixRecorder", "collect_test", "decisions_from_batches", "score_decisions", "score_matrix"]


def _utc(value: str) -> datetime:
    """
    Admit an explicitly zoned evidence timestamp without inventing a timezone.

    Args:
        value (str): Retained ISO timestamp.

    Returns:
        datetime: The same instant normalized to UTC.

    Raises:
        ValueError: If the timestamp is malformed or lacks a timezone.
    """
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError("Matrix evidence needs an explicitly zoned ISO timestamp") from error
    if stamp.tzinfo is None:
        raise ValueError("Matrix evidence needs an explicitly zoned ISO timestamp")
    return stamp.astimezone(UTC)


@define
class MatrixRecorder:
    """
    Wrap the shared forecast recorder with an explicit complete open-market batch marker.

    Attributes:
        recorder (ComparisonRecorder): Owned fixed-method recorder whose consumed buffers are retained on disk.
        batches (AuditStream): Caller-owned common-batch audit stream, flushed before settlement.
        active_round (str | None): Single active round whose inference caches are still needed.
    """

    recorder: ComparisonRecorder
    batches: AuditStream
    active_round: str | None = field(default=None, init=False)

    def _release(self, round_id: str) -> None:
        """
        Release only the completed or abandoned round's cached inference state.

        Args:
            round_id (str): Previously active collector identity.

        Returns:
            None: Leaves model weights and already flushed evidence unchanged.
        """
        for method in self.recorder.methods:
            if method.release_round is not None:
                method.release_round(round_id)

    def observe(self, trajectory: Trajectory, frame: int, state: GameState) -> None:
        """
        Commit every method at the same received open-market prefix without using future truth.

        Args:
            trajectory (Trajectory): Current public snapshot with potentially buffered future positions.
            frame (int): Last announced frame permitted in every method's features.
            state (GameState): Same update's actual public betting admission state.

        Returns:
            None: Appends a batch only after every method has issued a probability or abstention.
        """
        if not state.betting_open:
            return
        if self.active_round != trajectory.round_id:
            if self.active_round is not None:
                self._release(self.active_round)
            self.active_round = trajectory.round_id
            self.recorder.last_frames.clear()
        before = self.recorder.last_frames.get(trajectory.round_id)
        started = time.monotonic()
        self.recorder.observe(trajectory, frame)
        if before == frame or self.recorder.last_frames.get(trajectory.round_id) != frame:
            return
        probabilities: dict[str, float | None] = {}
        for method in self.recorder.methods:
            observations = self.recorder.predictions[method.key]
            latest = observations[-1] if observations else None
            probabilities[method.key] = (
                latest.point.probability_right
                if latest is not None and latest.round_id == trajectory.round_id and latest.point.frame == frame
                else None
            )
        batch = ForecastBatch(trajectory.round_id, frame, True, utc_now(), time.monotonic() - started, probabilities)
        self.batches.write(json.dumps(cattrs.unstructure(batch), allow_nan=False) + "\n")
        self.batches.flush()
        # The durable batch marker now owns these probabilities; retain at most one batch in memory.
        for observations in self.recorder.predictions.values():
            observations.clear()

    def settle(self, trajectory: Trajectory) -> None:
        """
        Flush settlement and release completed round state after its raw record is durable.

        Args:
            trajectory (Trajectory): Complete independently saved test round.

        Returns:
            None: Keeps only active inference state; final scoring reads the retained audit.
        """
        if self.active_round is not None and self.active_round != trajectory.round_id:
            self._release(self.active_round)
        self.recorder.settle(trajectory)
        self.recorder.completed.clear()
        self.recorder.last_frames.clear()
        self.active_round = None


def collect_test(
    config: PlayerConfig,
    root: Path,
    manifest: MatrixManifest,
    frozen: FrozenMatrix,
    training: tuple[Trajectory, ...],
    *,
    deadline: float,
) -> tuple[Trajectory, ...]:
    """
    Collect only later real drops after loading and verifying the complete frozen matrix.

    Args:
        config (PlayerConfig): Existing observer, resolved once and never serialized.
        root (Path): Owned study root.
        manifest (MatrixManifest): Predeclared acquisition and model settings.
        frozen (FrozenMatrix): Artifacts sealed before this test cohort.
        training (tuple[Trajectory, ...]): Exact earlier training examples.
        deadline (float): Overall monotonic execution deadline.

    Returns:
        tuple[Trajectory, ...]: Exact independent later test cohort, with forecasts already committed.
    """
    methods = load_methods(root, frozen, training)
    directory = study_path(root, frozen.test_directory)
    current = inventory(directory, max_bytes=manifest.settings.dataset_byte_budget, excluded_motion=frozen.training_motion)
    if len(current) == manifest.settings.test_rounds:
        return current
    segment = uuid4().hex
    events, batches = root / "data/live-events", root / "data/live-batches"
    with (
        audit_segments(events, segment) as audit,
        audit_segments(batches, segment, maximum_total_bytes=512 * 1024**2) as common,
    ):
        recorder = ComparisonRecorder(methods, audit, manifest.settings.prediction_stride)
        observer = MatrixRecorder(recorder, common)
        return collect_cohort(
            config,
            directory,
            root,
            target=manifest.settings.test_rounds,
            settings=manifest.settings,
            deadline=deadline,
            phase="live-test",
            excluded_motion=frozen.training_motion,
            on_market=observer.observe,
            on_round=observer.settle,
        )


def decisions_from_batches(root: Path, frozen: FrozenMatrix, testing: tuple[Trajectory, ...]) -> tuple[DropPrediction, ...]:
    """
    Select the latest complete common observed-open prefix for every accepted test drop.

    Args:
        root (Path): Owned study with retained common-batch JSONL segments.
        frozen (FrozenMatrix): Complete pre-test method keys and training exclusion evidence.
        testing (tuple[Trajectory, ...]): Independent complete test rounds.

    Returns:
        tuple[DropPrediction, ...]: One decision boundary per drop, including explicitly missing batches.

    Raises:
        ValueError: If batch admission, byte budgets, keys, timestamps or training separation fail.
    """
    methods = {method.key for method in frozen.methods}
    if (
        len({item.round_id for item in testing}) != len(testing)
        or len({motion_fingerprint(item) for item in testing}) != len(testing)
        or any(item.round_id in frozen.training_ids or motion_fingerprint(item) in frozen.training_motion for item in testing)
    ):
        raise ValueError("Live matrix scoring requires independent drops disjoint from every training record")
    paths = sorted((root / "data/live-batches").glob("connection-*.jsonl"))
    if sum(path.stat().st_size for path in paths) > 512 * 1024**2 or any(path.is_symlink() for path in paths):
        raise ValueError("Matrix batch audit exceeds its regular-file or aggregate byte budget")
    latest: dict[str, ForecastBatch] = {}
    admitted = {item.round_id: item for item in testing}
    converter = record_converter()
    frozen_at = _utc(frozen.frozen_utc)
    for path in paths:
        with path.open("rb") as stream:
            while line := stream.readline(128 * 1024 + 1):
                if len(line) > 128 * 1024:
                    raise ValueError("Matrix forecast batch exceeds its line budget")
                try:
                    batch = converter.structure(json.loads(line), ForecastBatch)
                except (ValueError, TypeError, cattrs.ClassValidationError) as error:
                    raise ValueError("Incomplete or malformed matrix batch audit; preserve it before explicit recovery") from error
                if set(batch.probabilities) != methods or _utc(batch.committed_utc) < frozen_at:
                    raise ValueError("Matrix batch does not belong to the complete frozen pre-test method set")
                if batch.round_id not in admitted:
                    continue
                trajectory = admitted[batch.round_id]
                if not any(sample.frame == batch.frame for sample in trajectory.samples):
                    raise ValueError("Committed matrix cutoff is absent from its settled test trajectory")
                previous = latest.get(batch.round_id)
                if previous is None or batch.frame > previous.frame:
                    latest[batch.round_id] = batch
    decisions = []
    for trajectory in testing:
        if not trajectory.complete or trajectory.outcome not in {"left", "right"}:
            raise ValueError("Matrix scoring requires complete later settlement evidence")
        selected_batch = latest.get(trajectory.round_id)
        decisions.append(
            DropPrediction(
                trajectory.round_id,
                selected_batch.frame if selected_batch is not None else None,
                trajectory.outcome,
                selected_batch.probabilities if selected_batch is not None else dict.fromkeys(sorted(methods)),
            )
        )
    return tuple(decisions)


def score_decisions(decisions: tuple[DropPrediction, ...], keys: tuple[str, ...]) -> tuple[MethodScore, ...]:
    """
    Calculate categorical accuracy, Wilson intervals, coverage and probability error per method.

    Args:
        decisions (tuple[DropPrediction, ...]): One common-cutoff record per independent drop.
        keys (tuple[str, ...]): Complete stable method order.

    Returns:
        tuple[MethodScore, ...]: Independent-drop metrics; absent predictions remain unavailable rather than zero.
    """
    scores = []
    z = NormalDist().inv_cdf(0.975)
    for key in keys:
        points = [(item.probabilities[key], item.outcome == "right") for item in decisions if item.probabilities[key] is not None]
        values = [(value, truth) for value, truth in points if value is not None]
        count = len(values)
        correct = sum((probability >= 0.5) == truth for probability, truth in values)
        accuracy = correct / count if count else None
        interval = None
        if accuracy is not None:
            center = (accuracy + z**2 / (2 * count)) / (1 + z**2 / count)
            radius = z * math.sqrt(accuracy * (1 - accuracy) / count + z**2 / (4 * count**2)) / (1 + z**2 / count)
            interval = (max(0.0, center - radius), min(1.0, center + radius))
        scores.append(
            MethodScore(
                key,
                count,
                len(decisions),
                accuracy,
                interval,
                sum((probability - truth) ** 2 for probability, truth in values) / count if count else None,
                count / len(decisions) if decisions else 0.0,
            )
        )
    return tuple(scores)


def score_matrix(root: Path, manifest: MatrixManifest, frozen: FrozenMatrix, testing: tuple[Trajectory, ...]) -> MatrixReport:
    """
    Save complete method and same-drop score tables without refitting or selecting a model.

    Args:
        root (Path): Owned study root.
        manifest (MatrixManifest): Predeclared experiment settings.
        frozen (FrozenMatrix): Fixed models and training membership.
        testing (tuple[Trajectory, ...]): Exact later independent test cohort.

    Returns:
        MatrixReport: Replayable scores for every variation and reference.

    Raises:
        ValueError: If the requested later cohort was not completed.
    """
    if len(testing) != manifest.settings.test_rounds:
        raise ValueError("Matrix results remain pending until the complete later test target is reached")
    decisions = decisions_from_batches(root, frozen, testing)
    keys = tuple(method.key for method in frozen.methods)
    common = tuple(item for item in decisions if all(value is not None for value in item.probabilities.values()))
    report = MatrixReport(
        manifest,
        frozen,
        utc_now(),
        dataset_fingerprint(testing),
        decisions,
        score_decisions(decisions, keys),
        tuple(item.round_id for item in common),
        score_decisions(common, keys),
        "One latest complete common observed-open batch per independent later drop; all methods frozen before test collection. "
        "Detailed events retain synchronous compute delay, not order execution latency. Coverage and abstentions remain explicit. "
        "Initialization replicates share the same test drops and are not independent additional test samples. "
        "Architecture comparison is exploratory; choosing a winner needs another untouched confirmation cohort. No orders placed.",
    )
    save_record(report, root / "data/matrix-report.json")
    return report
