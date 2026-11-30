"""
Own fixed-cohort neural fitting and independent native future replays through one bounded experiment lifecycle.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cattrs
from attrs import fields, frozen
from bouncemarket_collector.generation import GenerationSettings, generation_namespace
from bouncemarket_collector.upstream import SourceLock, verify_source

from bouncemarket.learning.datasets import split_rounds
from bouncemarket.learning.features import FeatureSpec, prefix_features
from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.studies.stochastic.cache import ReplayCache
from bouncemarket.studies.stochastic.models import fit_models, forecast_partition, methods
from bouncemarket.studies.stochastic.provenance import mechanical_sources, study_sources
from bouncemarket.studies.stochastic.records import (
    Estimate,
    NoiseOffScore,
    ParentReplay,
    ReplaySettings,
    StudyPlan,
    StudyReport,
    VelocityScore,
)
from bouncemarket.studies.stochastic.simulation import ReplayTask, simulate_parent, validate_parent
from bouncemarket.studies.stochastic.statistics import (
    ceiling_scores,
    contact_scores,
    convergence_scores,
    estimate,
    expected_scores,
    paired_input_gains,
    partition_scores,
)
from bouncemarket.studies.stochastic.storage import MAX_STUDY_BYTES, write_record
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["archive_origin", "build_plan", "run_experiment"]

_LOGGER = logging.getLogger(__name__)


@frozen
class ArchiveOrigin:
    """
    Project only generation receipt fields consumed by the mechanical reconstruction boundary.

    Attributes:
        source (Literal["synthetic"]): Explicit native-generated origin, distinct from observed live records.
        upstream (SourceLock): Exact archived source and observation contract.
        settings (GenerationSettings): Original launch/physics settings.
        network_during_generation (bool): Whether per-drop generation used networking; required false.
    """

    source: Literal["synthetic"]
    upstream: SourceLock
    settings: GenerationSettings
    network_during_generation: bool


def archive_origin(dataset: Path, definition: SourceLock) -> tuple[GenerationSettings, dict[str, str]]:
    """
    Verify selected generation provenance without acquiring data or trusting unconsumed metadata fields.

    Args:
        dataset (Path): Existing generated archive root with manifest and complete generation receipt.
        definition (SourceLock): Current explicit reviewed native source contract.

    Returns:
        tuple[GenerationSettings, dict[str, str]]: Typed consumed generation settings and digests of both complete original metadata files.

    Raises:
        ValueError: If metadata is missing, linked, oversized, malformed or describes another source/acquisition contract.
    """
    receipt = dataset / "generation.json"
    manifest = dataset / "manifest.json"
    if any(not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_STUDY_BYTES for path in (receipt, manifest)):
        raise ValueError("Replay studies require a retained generated-archive manifest and generation receipt")
    payload: object = json.loads(receipt.read_bytes())
    names = tuple(field.name for field in fields(ArchiveOrigin))
    if not isinstance(payload, dict) or any(name not in payload for name in names):
        raise ValueError("Generated archive receipt lacks consumed source/settings provenance")
    projection: dict[str, object] = {name: payload[name] for name in names}
    origin = record_converter().structure(projection, ArchiveOrigin)
    if origin.upstream != definition or origin.network_during_generation or origin.settings.nudge <= 0:
        raise ValueError("Use the exact pinned native-generated noisy archive; live acquisition and another source law are unsupported")
    return origin.settings, {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (receipt, manifest)}


def build_plan(
    rounds: tuple[Trajectory, ...],
    *,
    generation: GenerationSettings,
    definition: SourceLock,
    settings: ReplaySettings,
    source_revision: str,
    recorded_at: str,
    source_hashes: dict[str, str],
    archive_sha256: dict[str, str],
    dataset_reference: str,
) -> StudyPlan:
    """
    Partition whole original drops and choose replay parents without reading any model score.

    Args:
        rounds (tuple[Trajectory, ...]): Complete unique original noisy archive records.
        generation (GenerationSettings): Exact original synthetic launch/physics inputs.
        definition (SourceLock): Source and observation contract retained by the archive.
        settings (ReplaySettings): Predeclared simulation/fitting controls.
        source_revision (str): Clean committed implementation identity from the CLI boundary.
        recorded_at (str): Actual UTC start supplied by orchestration.
        source_hashes (dict[str, str]): Exact owned runtime resource bindings.
        archive_sha256 (dict[str, str]): Complete manifest/generation receipt digests.
        dataset_reference (str): Repository-relative original generated-archive root.

    Returns:
        StudyPlan: Fixed fitting/validation/test ownership and outcome-independent replay subset.

    Raises:
        ValueError: If records, source namespace, dataset reference or replay subset are invalid.
    """
    prefix = generation_namespace(generation, definition.revision) + "-"
    reference = Path(dataset_reference)
    if (
        len(rounds) < 8
        or len({item.round_id for item in rounds}) != len(rounds)
        or len({motion_fingerprint(item) for item in rounds}) != len(rounds)
        or any(
            not item.complete or item.outcome is None or item.source != "synthetic" or not item.round_id.startswith(prefix)
            for item in rounds
        )
        or reference.is_absolute()
        or ".." in reference.parts
        or not dataset_reference
    ):
        raise ValueError("Use unique complete source-bound generated drops and a repository-relative dataset reference")
    development, testing = split_rounds(rounds, 7)
    training, validation = split_rounds(development, 19)
    if settings.snapshot_drops > len(testing):
        raise ValueError("Replay parent target exceeds the fixed whole-drop outer-test cohort")

    # Selection consumes only stable parent identities, never labels, model confidence or replay outcomes.
    selected = sorted(testing, key=lambda item: hashlib.sha256(f"stochastic-parents-v1:{settings.seed}:{item.round_id}".encode()).digest())
    return StudyPlan(
        version=1,
        source_revision=source_revision,
        recorded_at=recorded_at,
        source_hashes=dict(source_hashes),
        upstream=definition,
        generation=generation,
        settings=settings,
        input_sha256=dataset_fingerprint(rounds),
        dataset_reference=dataset_reference,
        archive_sha256=dict(archive_sha256),
        training_ids=tuple(item.round_id for item in training),
        validation_ids=tuple(item.round_id for item in validation),
        test_ids=tuple(item.round_id for item in testing),
        replay_ids=tuple(item.round_id for item in selected[: settings.snapshot_drops]),
        methods=methods(settings.history_frames),
    )


def _rmse(values: tuple[float, ...], plan: StudyPlan) -> Estimate:
    """
    Transform a parent-bootstrap mean-square interval monotonically into physical velocity units.

    Args:
        values (tuple[float, ...]): One squared velocity error per independent parent.
        plan (StudyPlan): Explicit bootstrap controls.

    Returns:
        Estimate: RMSE and transformed pointwise whole-parent interval, preserving unavailable support.
    """
    result = estimate(values, seed=plan.settings.seed, samples=plan.settings.bootstrap_samples)
    return Estimate(
        math.sqrt(result.value) if result.value is not None else None,
        math.sqrt(result.lower) if result.lower is not None else None,
        math.sqrt(result.upper) if result.upper is not None else None,
        result.parent_drops,
        "sqrt of whole-parent-drop mean-square percentile-bootstrap-95",
    )


def _velocity_scores(parents: tuple[ParentReplay, ...], rounds: tuple[Trajectory, ...], plan: StudyPlan) -> tuple[VelocityScore, ...]:
    """
    Diagnose trailing observed derivatives only after model fitting and forecasts have frozen.

    Args:
        parents (tuple[ParentReplay, ...]): Original exact mechanical snapshots.
        rounds (tuple[Trajectory, ...]): Same original observed records used by the classifiers.
        plan (StudyPlan): Explicit fixed checkpoint and uncertainty controls.

    Returns:
        tuple[VelocityScore, ...]: Physical vx/vy RMSE intervals with recent-pin support counts.
    """
    records = {item.round_id: item for item in rounds}
    result = []
    stride = plan.upstream.physics_hz // plan.upstream.served_hz
    for depth in plan.settings.checkpoints:
        horizontal = []
        vertical = []
        near_pin = 0
        for parent in parents:
            snapshot = next(item.snapshot for item in parent.snapshots if item.snapshot.depth == depth)
            observed = records[parent.parent_id]
            features = prefix_features(observed, snapshot.frame, FeatureSpec("velocity", 3))
            horizontal.append((float(features[2]) * observed.board.width - snapshot.state.vx) ** 2)
            vertical.append((float(features[3]) * observed.board.height - snapshot.state.vy) ** 2)
            near_pin += snapshot.last_pin_step is not None and snapshot.last_pin_step > snapshot.state.step - 2 * stride
        result.append(VelocityScore(depth, len(parents), _rmse(tuple(horizontal), plan), _rmse(tuple(vertical), plan), near_pin))
    return tuple(result)


def _cache_binding(plan: StudyPlan) -> dict[str, object]:
    """
    Bind cached mechanical work only to inputs it actually consumes.

    Args:
        plan (StudyPlan): Complete current study declaration.

    Returns:
        dict[str, object]: Explicit source/physics/future-draw projection, independent of worker count, fit seeds and plotting.
    """
    return {
        "version": 1,
        "sources": mechanical_sources(plan.source_hashes),
        "upstream": cattrs.unstructure(plan.upstream),
        "generation": cattrs.unstructure(plan.generation),
        "checkpoints": plan.settings.checkpoints,
        "replays": plan.settings.replays,
        "contact_pairs": plan.settings.contact_pairs,
        "seed": plan.settings.seed,
    }


def run_experiment(
    rounds: tuple[Trajectory, ...],
    plan: StudyPlan,
    output: Path,
    *,
    source: Path,
    cache_root: Path,
    device: str,
    clock: Callable[[], float],
    cancelled: Callable[[], bool] | None = None,
    begin_cleanup: Callable[[], None] | None = None,
) -> StudyReport:
    """
    Start independent CPU replays and Metal/CPU fitting from one immutable predeclared input boundary.

    Args:
        rounds (tuple[Trajectory, ...]): Exact complete original archive records.
        plan (StudyPlan): Frozen whole-drop, source, model and simulation declarations.
        output (Path): New exclusive study root.
        source (Path): Existing verified native source cache.
        cache_root (Path): Explicit ignored resumable mechanical cache root.
        device (str): Explicit fitting backend, separate from CPU native mechanics.
        clock (Callable[[], float]): Monotonic fit measurement supplied by orchestration.
        cancelled (Callable[[], bool] | None): Optional runtime cancellation state.
        begin_cleanup (Callable[[], None] | None): Main-thread repeated-signal deferral before owned process/resource drain.

    Returns:
        StudyReport: Complete frozen-model comparison, raw counterfactual receipts and distinct uncertainty summaries.

    Raises:
        ValueError: If source, input ownership or any declared result contract changes.
        InterruptedError: If cooperative runtime cancellation prevents a complete study.
    """
    from bouncemarket.learning.devices import resolve_device

    resolve_device(device)
    records = {item.round_id: item for item in rounds}
    if (
        dataset_fingerprint(rounds) != plan.input_sha256
        or len(records) != len(rounds)
        or set(records) != set((*plan.training_ids, *plan.validation_ids, *plan.test_ids))
    ):
        raise ValueError("Stochastic study records differ from the predeclared original input inventory")
    verify_source(source, definition=plan.upstream)
    if study_sources() != plan.source_hashes:
        raise ValueError("Stochastic study implementation changed after plan admission")
    output.mkdir(parents=True, exist_ok=False)
    (output / "data").mkdir()
    plan_digest = write_record(plan, output / "data/study-plan.json", pretty=True)
    tasks = tuple(
        ReplayTask(parent, motion_fingerprint(records[parent]), records[parent].outcome == "right", len(records[parent].samples))
        for parent in plan.replay_ids
    )
    collected: dict[str, ParentReplay] = {}
    task_by_parent = {task.parent_id: task for task in tasks}
    pool: ProcessPoolExecutor | None = None
    futures: dict[str, Future[ParentReplay]] = {}
    completed = False
    with ReplayCache(cache_root, _cache_binding(plan), plan.settings) as stored:
        try:
            for task in tasks:
                cached = stored.load(task)
                if cached is not None:
                    collected[task.parent_id] = cached
            missing = tuple(task for task in tasks if task.parent_id not in collected)
            _LOGGER.info(
                "Restored %d/%d complete mechanical parent receipts; starting %d CPU workers",
                len(collected),
                len(tasks),
                plan.settings.workers,
            )
            if missing:
                # Only bounded task descriptors/results are queued; no full observed paths or model tensors enter a mechanical worker.
                pool = ProcessPoolExecutor(max_workers=plan.settings.workers, mp_context=get_context("spawn"))
                futures = {
                    task.parent_id: pool.submit(simulate_parent, source, plan.upstream, plan.generation, plan.settings, task)
                    for task in missing
                }
            training = tuple(records[parent] for parent in plan.training_ids)
            runs = fit_models(training, plan, output, device=device, clock=clock, cancelled=cancelled)

            # Every model artifact and its digest list exist before any held-out model forecast or counterfactual score is read.
            for task in missing:
                if cancelled is not None and cancelled():
                    raise InterruptedError("Stochastic replay study cancelled")
                result = futures[task.parent_id].result(timeout=600)
                validate_parent(result, task, plan.settings)
                stored.save(task, result)
                collected[task.parent_id] = result
                _LOGGER.info("Completed and cached %d/%d independent mechanical parents", len(collected), len(tasks))
            parents = tuple(collected[parent] for parent in plan.replay_ids)
            files = {"data/frozen-models.json": hashlib.sha256((output / "data/frozen-models.json").read_bytes()).hexdigest()}
            files["data/mechanical-replays.json"] = write_record(parents, output / "data/mechanical-replays.json")
            validation = forecast_partition(tuple(records[parent] for parent in plan.validation_ids), plan, runs, output)
            testing = forecast_partition(tuple(records[parent] for parent in plan.test_ids), plan, runs, output)
            files["data/validation-forecasts.json"] = write_record(validation, output / "data/validation-forecasts.json")
            files["data/test-forecasts.json"] = write_record(testing, output / "data/test-forecasts.json")
            controls = tuple(
                NoiseOffScore(
                    depth,
                    len(parents),
                    sum(item.future_noise_off_equal for parent in parents for item in parent.snapshots if item.snapshot.depth == depth),
                    sum(item.exact_equal for parent in parents for item in parent.noise_off if item.depth == depth),
                    1.0,
                    0.0,
                )
                for depth in plan.settings.checkpoints
            )
            report = StudyReport(
                version=1,
                source_revision=plan.source_revision,
                plan_sha256=plan_digest,
                input_sha256=plan.input_sha256,
                cache_scope=stored.scope,
                models=runs,
                files=files,
                partition_scores=(*partition_scores(validation, plan, "validation"), *partition_scores(testing, plan, "test")),
                paired_gains=paired_input_gains(testing, plan),
                ceilings=ceiling_scores(parents, plan),
                expected_scores=expected_scores(parents, testing, plan),
                contacts=contact_scores(parents, plan),
                noise_off=controls,
                convergence=convergence_scores(parents, plan),
                velocity=_velocity_scores(parents, rounds, plan),
                noise_off_launch_flips=sum(parent.original_right != parent.noise_off_right for parent in parents),
                scope=(
                    "Exploratory reuse of a retained admitted synthetic distribution. Whole-drop fitting/validation/test "
                    "partitions remain disjoint; all model seeds freeze before evaluation. Mechanical state excludes hidden "
                    "PRNG state and conditions on fresh future pin uniforms under the pinned source law. Plugin accuracy "
                    "ceiling has finite-ensemble upward bias; variance floor is unbiased but finite estimates are unclipped. "
                    "Colored score intervals resample whole parents conditional on fixed fits and retained futures. Exact "
                    "Bonferroni MC envelopes cover the finite retained-state mean at each checkpoint, separately from parent "
                    "sampling; no joint coverage across checkpoints or models. Zero-future-reflection states are "
                    "source-deterministic. One-contact flip sensitivity is not the fraction of neural errors caused by "
                    "randomness. Noise-off is a control, not a live-game ceiling. No orders, default promotion or live "
                    "performance claim."
                ),
            )
            verify_source(source, definition=plan.upstream)
            if study_sources() != plan.source_hashes:
                raise ValueError("Stochastic study source changed while executing; retained cache evidence requires review")
            write_record(report, output / "data/study-report.json", pretty=True)
            completed = True
            _LOGGER.info("Completed fixed stochastic replay and all causal input comparisons")
            return report
        finally:
            # Retain finished parents on cancellation, then terminate/reap every owned worker before releasing cache ownership.
            try:
                if begin_cleanup is not None:
                    begin_cleanup()
                for parent, future in futures.items():
                    if parent not in collected and future.done() and not future.cancelled() and future.exception() is None:
                        stored.save(task_by_parent[parent], future.result())
            finally:
                # Cache publication can fail too; its exception must never skip owned process termination/reaping.
                if pool is not None:
                    if completed:
                        pool.shutdown(wait=True, cancel_futures=True)
                    else:
                        pool.terminate_workers()
