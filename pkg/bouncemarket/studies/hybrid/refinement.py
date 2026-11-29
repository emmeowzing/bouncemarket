"""
Refine frozen contact inference on separate recorded cohorts and qualify untouched confirmation without placing orders.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import platform
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import cattrs
import torch
from attrs import evolve, frozen

from bouncemarket.game.layout import require_canonical_layout
from bouncemarket.learning.datasets import combine_datasets
from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, motion_fingerprint
from bouncemarket.studies.hybrid.operations import runtime_digests
from bouncemarket.studies.hybrid.predictor import HybridArtifact, HybridPredictor, read_hybrid_artifact
from bouncemarket.studies.hybrid.records import (
    HybridObservation,
    HybridReport,
    RefinementCutoff,
    RefinementDecision,
    RefinementReport,
    RefinementSettings,
)
from bouncemarket.studies.hybrid.scoring import score_hybrid
from bouncemarket.studies.hybrid.storage import read_hybrid_report
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue, neural_method
from bouncemarket.studies.necessity.statistics import paired_interval
from bouncemarket.studies.necessity.storage import write_record
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.trajectories.serialization import load_trajectory, record_converter
from bouncemarket.visualization.provenance import source_digests

__all__ = ["export_refinement", "refine_contact_methods", "qualify_refinement", "read_refinement_report"]

_LOGGER = logging.getLogger(__name__)


def export_refinement(
    output: Path,
    source: Path,
    directories: tuple[Path, ...],
    events: tuple[Path, ...],
    destination: Path,
    *,
    max_bytes: int = 256 * 1024**2,
) -> dict[str, str]:
    """
    Export a completed comparison, public motion and minimal announcements while excluding all account and order payloads.

    Args:
        output (Path): Existing completed refinement experiment.
        source (Path): Original frozen-law report with its retained rounds.
        directories (tuple[Path, ...]): Exact capture directories admitted by the experiment, in original order.
        events (tuple[Path, ...]): Exact original automation streams; only public frame/admission projections are exported.
        destination (Path): Owning study with an unused data/refinement directory and confirmation plot filename.
        max_bytes (int): Aggregate bounded source-byte allowance.

    Returns:
        dict[str, str]: Exact exported artifact digests relative to the owning study.

    Raises:
        ValueError: If evidence differs, sources are unsafe, or the destination already contains this export.
    """
    from bouncemarket.trajectories.serialization import save_trajectory
    from bouncemarket.visualization.summaries import render_refinement_summary

    report = read_refinement_report(output / "refinement-report.json")
    inputs = _admit(source, directories, events, max_bytes=max_bytes)
    expected = dict(report.inputs_sha256)
    aliases = {}
    if len(events) == 1 and "market-events" in expected and "market-events-0" not in expected:
        expected["market-events-0"] = expected.pop("market-events")
        aliases["market-events"] = "market-events-0"
    if inputs.hashes != expected:
        raise ValueError("Refinement export requires the original exact experiment inputs")
    target = destination / "data/refinement"
    if target.exists() or (destination / "refinement-confirmation.png").exists():
        raise ValueError("Choose an unused refinement export destination")
    names = ("specification.json", "selection.json", "selection-forecasts.json", "candidate.json", "refinement-report.json")
    paths = {name: output / name for name in names}
    hashes = _input_hashes(paths, max_bytes)
    _LOGGER.info("Exporting completed refinement evidence for %d independent public drops", len(inputs.fresh))
    target.mkdir(parents=True)
    (target / "rounds").mkdir()
    artifacts = {}
    for name, path in paths.items():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[name]:
            raise ValueError("A refinement result changed during export")
        (target / name).write_bytes(data)
        artifacts[str((target / name).relative_to(destination))] = hashes[name]
    for trajectory in inputs.fresh:
        path = target / "rounds" / f"round-{trajectory.round_id}.json"
        save_trajectory(trajectory, path)
        artifacts[str(path.relative_to(destination))] = hashlib.sha256(path.read_bytes()).hexdigest()

    # The original stream can contain private account state. Rebuild only the admitted public announcement fields.
    announcements = target / "market-announcements.jsonl"
    with announcements.open("x", encoding="utf-8") as stream:
        for trajectory in inputs.fresh:
            for frame, opened in inputs.frames[trajectory.round_id]:
                json.dump(
                    {"event": "quote_forecast", "quote": {"round_id": trajectory.round_id, "frame": frame, "betting_open": opened}},
                    stream,
                    allow_nan=False,
                )
                stream.write("\n")
    artifacts[str(announcements.relative_to(destination))] = hashlib.sha256(announcements.read_bytes()).hexdigest()
    artifacts.update(render_refinement_summary(report, destination))
    write_record(
        {
            "artifacts": artifacts,
            "original_results_sha256": hashes,
            "source_revision": report.source_revision,
            "public_announcements": "round_id, frame, betting_open only",
            "input_label_aliases": aliases,
            "recomputed": False,
        },
        target / "export-index.json",
    )
    if _input_hashes(paths, max_bytes) != hashes or _input_hashes(inputs.paths, max_bytes) != inputs.hashes:
        raise ValueError("Refinement source bytes changed during export")
    _LOGGER.info("Exported %d source-bound refinement artifacts without account or order payloads", len(artifacts))
    return artifacts


@frozen
class _Inputs:
    """
    Own validated source snapshots and exact bytes without retaining account-event payloads.

    Attributes:
        prior (HybridReport): Existing frozen contact laws and original whole-drop ownership.
        original (tuple[Trajectory, ...]): Original retained motion, excluded from all new cohorts.
        fresh (tuple[Trajectory, ...]): Unique new complete real drops in deterministic capture order.
        frames (dict[str, tuple[tuple[int, bool], ...]]): Public frame/admission projections in stream order.
        paths (dict[str, Path]): Explicit local input paths, never exported in the report.
        hashes (dict[str, str]): Corresponding portable input labels and exact byte digests.
    """

    prior: HybridReport
    original: tuple[Trajectory, ...]
    fresh: tuple[Trajectory, ...]
    frames: dict[str, tuple[tuple[int, bool], ...]]
    paths: dict[str, Path]
    hashes: dict[str, str]


@frozen
class _IssuedForecast:
    """
    Retain the already issued result and measured full-call duration at one actual stream announcement.

    Attributes:
        value (ForecastValue): Immutable predictor output, including physical support and explicit abstention.
        elapsed_seconds (float): Full prediction-call wall time on the injected monotonic clock.
    """

    value: ForecastValue
    elapsed_seconds: float


def _input_hashes(paths: dict[str, Path], max_bytes: int) -> dict[str, str]:
    """
    Bind explicit source bytes with bounded streaming reads, including files that grow during inspection.

    Args:
        paths (dict[str, Path]): Portable input labels mapped to caller-selected regular local files.
        max_bytes (int): Aggregate actual bytes permitted across the complete input inventory.

    Returns:
        dict[str, str]: Exact SHA-256 digests without retaining source payloads in memory.

    Raises:
        ValueError: If a source is not a regular file or the actual aggregate read exceeds its allowance.
    """
    total = 0
    result = {}
    for key, path in paths.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Refinement inputs must be regular files without symbolic links")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("Refinement inputs exceed the aggregate actual byte allowance")
                digest.update(chunk)
        result[key] = digest.hexdigest()
    return result


def _admit(source: Path, directories: tuple[Path, ...], events: Path | tuple[Path, ...], *, max_bytes: int) -> _Inputs:
    """
    Load exact original/new motion and only public frame/admission fields from the retained automation stream.

    Args:
        source (Path): Existing completed hybrid report beside its owned rounds directory.
        directories (tuple[Path, ...]): New capture directories, in explicit capture chronology.
        events (Path | tuple[Path, ...]): Existing automation JSONL streams containing only public quote projections for replay.
        max_bytes (int): Aggregate input-byte allowance including the report, motion and event stream.

    Returns:
        _Inputs: Validated immutable evidence, independent new motion and bounded public event projections.

    Raises:
        ValueError: If files are unsafe/oversized, evidence conflicts, fresh motion overlaps development, or admission is malformed.
    """
    if not directories or not 1 <= max_bytes <= 2 * 1024**3:
        raise ValueError("Select new capture directories and a positive bounded refinement input allowance")
    event_paths = (events,) if isinstance(events, Path) else events
    if not event_paths:
        raise ValueError("Select the recorded market event stream for every capture directory")
    prior = read_hybrid_report(source)
    original_ids = {key for values in prior.partitions.values() for key in values}
    paths = {"prior-report": source, **{f"market-events-{index}": path for index, path in enumerate(event_paths)}}
    paths.update({f"prior-round:{key}": source.parent / "rounds" / f"round-{key}.json" for key in sorted(original_ids)})
    for index, directory in enumerate(directories):
        paths.update({f"capture-{index}:{path.name}": path for path in sorted(directory.glob("round-*.json"))})
    hashes = _input_hashes(paths, max_bytes)
    original = tuple(load_trajectory(paths[f"prior-round:{key}"]) for key in sorted(original_ids))
    fresh = combine_datasets(directories, max_bytes=max_bytes)
    old_motion = {motion_fingerprint(item) for item in original}
    if {item.round_id for item in original} != original_ids or len(old_motion) != len(original):
        raise ValueError("Original refinement motion must uniquely match the prior report's owned partitions")
    if any(item.round_id in original_ids or motion_fingerprint(item) in old_motion for item in fresh):
        raise ValueError("Fresh refinement cohorts must not reuse original contact development or test motion")
    direct = neural_method(None, key="direct-default")
    if any(item.round_id in direct.training_ids or motion_fingerprint(item) in direct.training_fingerprints for item in fresh):
        raise ValueError("Fresh refinement cohorts overlap the direct control's training motion")
    for item in (*original, *fresh):
        require_canonical_layout(item.board)
        if item.source not in {"live", "historical"} or not item.complete or item.fps != 60:
            raise ValueError("Refinement needs complete independent real 60 Hz trajectories")

    # Discard account/bet projections after event filtering. Only public announcement and admission fields enter replay.
    frames: dict[str, list[tuple[int, bool]]] = {}
    for event_path in event_paths:
        with event_path.open("rb") as stream:
            while line := stream.readline(128 * 1024 + 1):
                if len(line) > 128 * 1024:
                    raise ValueError("A refinement stream event exceeds its 128-KiB line allowance")
                event = json.loads(line)
                if not isinstance(event, dict) or event.get("event") != "quote_forecast":
                    continue
                quote = event.get("quote")
                if not isinstance(quote, dict):
                    raise ValueError("Recorded refinement quotes require a public object projection")
                identity, frame, opened = (quote.get(key) for key in ("round_id", "frame", "betting_open"))
                if not isinstance(identity, str) or type(frame) is not int or frame < 0 or type(opened) is not bool:
                    raise ValueError("Recorded refinement quotes need an identity, nonnegative frame and actual boolean admission")
                group = frames.setdefault(identity, [])
                if group and frame < group[-1][0]:
                    raise ValueError("Recorded refinement announcements must advance within their independent drop")
                group.append((frame, opened))
    if not all(item.round_id in frames for item in fresh):
        raise ValueError("Every new refinement trajectory requires recorded public market announcements")
    if _input_hashes(paths, max_bytes) != hashes:
        raise ValueError("A refinement input changed during admission")
    return _Inputs(prior, original, fresh, {key: tuple(value) for key, value in frames.items()}, paths, hashes)


def _cutoffs(inputs: _Inputs, settings: RefinementSettings) -> tuple[RefinementCutoff, ...]:
    """
    Select the last actual announcement at or before each nominal motion cutoff without borrowing buffered future coordinates.

    Args:
        inputs (_Inputs): Validated complete trajectories and public stream fields.
        settings (RefinementSettings): Ordered nominal cutoffs frozen before replay.

    Returns:
        tuple[RefinementCutoff, ...]: Explicit actual admission, with absent or post-trajectory cutoffs excluded.
    """
    result = []
    for item in inputs.fresh:
        for seconds in settings.times:
            candidates = tuple((frame, opened) for frame, opened in inputs.frames[item.round_id] if frame <= round(seconds * item.fps))
            frame, opened = candidates[-1] if candidates else (None, False)
            present = round(seconds * item.fps) < len(item.samples) and frame is not None and frame < len(item.samples)
            result.append(RefinementCutoff(item.round_id, seconds, frame if present else None, opened and present))
    return tuple(result)


def _replay(
    rounds: tuple[Trajectory, ...],
    artifacts: dict[str, HybridArtifact],
    cutoffs: tuple[RefinementCutoff, ...],
    announcements: dict[str, tuple[tuple[int, bool], ...]],
    *,
    phase: str,
    direct: ForecastMethod,
    settings: RefinementSettings,
    clock: Callable[[], float],
    deadline: float,
) -> tuple[HybridObservation, ...]:
    """
    Replay every actual announcement, then score frozen methods at identical observed-open causal cutoffs.

    Args:
        rounds (tuple[Trajectory, ...]): One independently assigned whole-drop cohort.
        artifacts (dict[str, HybridArtifact]): Frozen contact laws, anchor policy and calibration choices.
        cutoffs (tuple[RefinementCutoff, ...]): Explicit actual stream announcements for the selected source.
        announcements (dict[str, tuple[tuple[int, bool], ...]]): Complete per-drop frame/admission sequence, including intermediate updates.
        phase (str): Selection, calibration or untouched confirmation identity.
        direct (ForecastMethod): Current packaged default, unchanged throughout the comparison.
        settings (RefinementSettings): Common timing and cutoff contract.
        clock (Callable[[], float]): Explicit monotonic orchestration clock.
        deadline (float): Absolute overall run deadline on that same clock.

    Returns:
        tuple[HybridObservation, ...]: Committed independent forecasts, including missing/late support and neutral-fallback eligibility.

    Raises:
        ValueError: If the total replay allowance expires.
    """
    observations = []
    cases = {(item.round_id, item.seconds): item for item in cutoffs}
    for index, trajectory in enumerate(rounds):
        predictors = {key: HybridPredictor(artifact, clock) for key, artifact in artifacts.items()}
        updates = announcements[trajectory.round_id]
        update_index, last_frame = 0, -1
        issued: dict[str, _IssuedForecast] = {}
        for seconds in settings.times:
            case = cases[trajectory.round_id, seconds]

            # Stateful predictors must receive the same intermediate announcements as live capture. Sparse scoring cutoffs
            # are readouts, not permission to skip prior conditioning, cooperative compute, support loss or reanchoring.
            while case.frame is not None and update_index < len(updates) and updates[update_index][0] <= case.frame:
                frame, _ = updates[update_index]
                update_index += 1
                if frame <= last_frame:
                    continue
                prefix = evolve(
                    trajectory,
                    samples=trajectory.samples[: frame + 1],
                    arrivals=(),
                    outcome=None,
                    result_added=False,
                    complete=False,
                    incomplete_reason="Continuous causal announcement replay without future motion or settlement",
                )
                for key in (*artifacts, "direct-default"):
                    if clock() >= deadline:
                        raise ValueError("Refinement deadline expired; partial evidence is not a qualified confirmation")
                    before = clock()
                    value = direct.predict(prefix, frame) if key == "direct-default" else predictors[key](prefix, frame)
                    elapsed = clock() - before
                    if not math.isfinite(elapsed) or elapsed < 0:
                        raise ValueError("Refinement timing requires a finite monotonically advancing clock")
                    issued[key] = _IssuedForecast(value, elapsed)
                last_frame = frame
            for key in (*artifacts, "direct-default"):
                if clock() >= deadline:
                    raise ValueError("Refinement deadline expired; partial evidence is not a qualified confirmation")
                probability = lower = upper = None
                elapsed, unresolved, compatible, anchor = 0.0, 1.0, 0, None
                on_time = True
                status = "No actually observed open-market announcement at this cutoff"
                if case.betting_open and case.frame is not None:
                    timed = issued[key]
                    value, elapsed = timed.value, timed.elapsed_seconds
                    probability, lower, upper = value.probability_right, value.lower, value.upper
                    on_time = elapsed <= settings.forecast_seconds + 0.005
                    status = value.unavailable_reason if probability is None else "Frozen forecast at an actual open-market announcement"
                    if value.hypotheses is not None:
                        native = value.hypotheses
                        unresolved, compatible, anchor = native.unresolved_mass, native.compatible, native.anchor_frame
                    else:
                        unresolved = 0.0
                    if not on_time:
                        probability, status = None, "Late full-call forecast retained as an abstention"
                observations.append(
                    HybridObservation(
                        phase,
                        key,
                        trajectory.round_id,
                        seconds,
                        case.betting_open,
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
                )
        _LOGGER.info(
            "Refinement %s: replayed %d/%d independent drops with %d contact candidates", phase, index + 1, len(rounds), len(artifacts)
        )
    return tuple(observations)


def _calibrate(
    observations: tuple[HybridObservation, ...], *, scale: float, pseudocount: float, method: str
) -> tuple[HybridObservation, ...]:
    """
    Apply explicit point-estimate regularization without narrowing the raw finite physical support envelope.

    Args:
        observations (tuple[HybridObservation, ...]): One frozen method's observations, retained caller-owned.
        scale (float): Zero-through-one shrinkage fixed from calibration outcomes.
        pseudocount (float): Explicit neutral support regularization, never treated as physical state mass.
        method (str): Output method identity.

    Returns:
        tuple[HybridObservation, ...]: New observations preserving absence, lateness and the operational range.
    """
    result = []
    for item in observations:
        support_scale = item.compatible / (item.compatible + pseudocount) if pseudocount else 1.0
        probability = 0.5 + scale * support_scale * (item.probability_right - 0.5) if item.probability_right is not None else None
        result.append(
            evolve(
                item,
                method=method,
                probability_right=probability,
                lower=min(item.lower, probability) if item.lower is not None and probability is not None else item.lower,
                upper=max(item.upper, probability) if item.upper is not None and probability is not None else item.upper,
            )
        )
    return tuple(result)


def qualify_refinement(observations: tuple[HybridObservation, ...], settings: RefinementSettings) -> RefinementDecision:
    """
    Apply the predeclared independent-drop score, accuracy, coverage and timing gates to untouched confirmation.

    Args:
        observations (tuple[HybridObservation, ...]): Frozen candidate and direct-control confirmation observations.
        settings (RefinementSettings): Predeclared primary cutoff, minimum cohort and bootstrap allowance.

    Returns:
        RefinementDecision: Evidence and unmet gates; this function performs no promotion or external mutation.

    Raises:
        ValueError: If candidate/control identities, eligibility or truths disagree.
    """
    selected = tuple(item for item in observations if item.phase == "confirmation" and item.seconds == settings.primary_seconds)
    scores = {item.method: item for item in score_hybrid(selected)}
    if set(scores) != {"candidate", "direct-default"}:
        raise ValueError("Qualification requires exactly the frozen candidate and current direct control")
    candidate, control = scores["candidate"], scores["direct-default"]
    baseline = {item.round_id: item for item in selected if item.method == "direct-default"}
    differences = []
    for item in selected:
        if item.method != "candidate":
            continue
        reference = baseline.get(item.round_id)
        if reference is None or (reference.modeled_open, reference.outcome_right) != (item.modeled_open, item.outcome_right):
            raise ValueError("Qualification needs matching same-cutoff independent-drop truth and admission")
        if item.modeled_open:
            probability = item.probability_right if item.probability_right is not None and item.deadline_met else 0.5
            direct = reference.probability_right if reference.probability_right is not None and reference.deadline_met else 0.5
            differences.append((direct - item.outcome_right) ** 2 - (probability - item.outcome_right) ** 2)
    if len(baseline) != len(selected) // 2 or candidate.eligible != control.eligible:
        raise ValueError("Qualification cannot compare different independent-drop cohorts")
    gain = math.fsum(differences) / len(differences) if differences else None
    interval = paired_interval(tuple(differences), seed=7, samples=settings.bootstrap_samples)
    reasons = []
    if candidate.eligible < settings.minimum_confirmation:
        reasons.append("Too few eligible independent confirmation drops")
    if gain is None or gain <= 1e-6 or interval is None or interval[0] <= 0:
        reasons.append("No positive paired 95-percent Brier improvement over the current default")
    if candidate.accuracy is None or control.accuracy is None or candidate.accuracy < control.accuracy:
        reasons.append("Confirmation accuracy is below the current default or unavailable")
    if candidate.available < math.ceil(0.95 * control.available):
        reasons.append("On-time forecast availability is below 95 percent of the current default")
    if candidate.elapsed_p95 is None or candidate.elapsed_p95 > settings.forecast_seconds + 0.005:
        reasons.append("Confirmation full-call latency exceeds the declared allowance")
    return RefinementDecision(candidate.eligible, gain, interval, not reasons, tuple(reasons))


def refine_contact_methods(
    source: Path,
    directories: tuple[Path, ...],
    events: Path | tuple[Path, ...],
    output: Path,
    settings: RefinementSettings,
    *,
    source_revision: str,
    timestamp: Callable[[], str],
    clock: Callable[[], float],
    max_bytes: int = 256 * 1024**2,
) -> RefinementReport:
    """
    Compare a bounded frozen-law inference grid, reserve calibration, then confirm once without orders.

    Args:
        source (Path): Existing completed hybrid report with unchanged frozen laws and owned source motion.
        directories (tuple[Path, ...]): New real captures in explicit chronological precedence order.
        events (Path | tuple[Path, ...]): Matching retained public market announcements within one or more automation event streams.
        output (Path): New exclusive local evidence destination; earlier attempts are never overwritten.
        settings (RefinementSettings): Choices fixed before selection, calibration and untouched confirmation.
        source_revision (str): Committed implementation identity selected by the CLI.
        timestamp (Callable[[], str]): Actual UTC orchestration clock.
        clock (Callable[[], float]): Explicit monotonic budget clock.
        max_bytes (int): Aggregate source-byte allowance.

    Returns:
        RefinementReport: Complete numerical evidence and qualification decision, without changing the packaged default.

    Raises:
        ValueError: If source/cohort admission, numerical budgets, runtime immutability or independent confirmation fails.
    """
    if output.exists():
        raise ValueError("Choose a new refinement output directory; previous evidence remains immutable")
    deadline = clock() + settings.total_seconds
    inputs = _admit(source, directories, events, max_bytes=max_bytes)
    count = settings.selection_rounds + settings.calibration_rounds
    if len(inputs.fresh) < count + settings.minimum_confirmation:
        raise ValueError("Fresh refinement data cannot fill the separate selection, calibration and confirmation cohorts")
    groups = {
        "selection": inputs.fresh[: settings.selection_rounds],
        "calibration": inputs.fresh[settings.selection_rounds : count],
        "confirmation": inputs.fresh[count:],
    }
    ownership = {key: tuple(item.round_id for item in values) for key, values in groups.items()}
    cutoffs = _cutoffs(inputs, settings)
    bundle = {**runtime_digests(), **source_digests(("studies/hybrid/refinement.py",))}
    versions = {
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "torch_threads": str(torch.get_num_threads()),
        **{name: version(name) for name in ("numpy", "scipy", "torch")},
    }
    output.mkdir(parents=True, mode=0o700)
    methods = {item.key: item for item in inputs.prior.methods}
    keys = tuple(dict.fromkeys(inputs.prior.selected if key == "selected" else key for key in settings.methods))
    if not set(keys) <= set(methods):
        raise ValueError("The prior report does not contain every selected frozen contact law")
    populations = settings.candidate_counts or (inputs.prior.settings.hypotheses.candidates,)
    windows = settings.history_windows or (inputs.prior.settings.hypotheses.history_frames,)
    development = (*inputs.original, *groups["selection"], *groups["calibration"])
    artifacts = {}
    for key in keys:
        for population in populations:
            for window in windows:
                for policy in settings.anchor_policies:
                    identity = f"{key}-{policy}"
                    if settings.candidate_counts or settings.history_windows:
                        identity = f"{key}-n{population}-h{window}-{policy}"
                    hypotheses = evolve(
                        inputs.prior.settings.hypotheses,
                        candidates=population,
                        history_frames=window,
                        anchor_strategy="latest" if policy == "recent-recovery" else "earliest",
                        recover_on_empty=policy == "recent-recovery",
                    )
                    artifacts[identity] = HybridArtifact(
                        "hybrid-contact-v1",
                        identity,
                        methods[key].correction,
                        hypotheses,
                        settings.forecast_seconds,
                        1.0,
                        tuple(item.round_id for item in development),
                        tuple(motion_fingerprint(item) for item in development),
                        MOTION_FINGERPRINT_CONTRACT,
                        source_revision,
                    )
    write_record(
        {
            "settings": settings,
            "source_revision": source_revision,
            "runtime_sha256": bundle,
            "runtime_versions": versions,
            "inputs_sha256": inputs.hashes,
            "partitions": ownership,
            "cutoffs": cutoffs,
            "candidate_methods": tuple(artifacts),
            "admission": "Actual recorded market-open announcements; no retrospective close model",
            "cadence": "Every intermediate announcement is replayed; scoring reads the already issued forecast at its cutoff",
            "promotion": "Positive paired Brier interval, nondecreasing accuracy, at least 95-percent relative on-time availability",
        },
        output / "specification.json",
    )
    direct = neural_method(None, key="direct-default")
    selection = _replay(
        groups["selection"],
        artifacts,
        cutoffs,
        inputs.frames,
        phase="selection",
        direct=direct,
        settings=settings,
        clock=clock,
        deadline=deadline,
    )
    write_record(selection, output / "selection-forecasts.json")
    scores = {item.method: item for item in score_hybrid(selection) if item.seconds == settings.primary_seconds}
    if scores["direct-default"].eligible < 2:
        raise ValueError("Refinement selection has fewer than two actually open primary-cutoff drops")
    chosen = min(artifacts, key=lambda key: (scores[key].brier if scores[key].brier is not None else math.inf, -scores[key].available, key))
    calibration = _replay(
        groups["calibration"],
        {chosen: artifacts[chosen]},
        cutoffs,
        inputs.frames,
        phase="calibration",
        direct=direct,
        settings=settings,
        clock=clock,
        deadline=deadline,
    )
    raw = tuple(item for item in calibration if item.method == chosen)
    if sum(item.modeled_open and item.seconds == settings.primary_seconds for item in raw) < 2:
        raise ValueError("Refinement calibration has fewer than two actually open primary-cutoff drops")

    # The whole calibration grid is fixed before execution and uses its own cohort. Confirmation cannot choose these values.
    def calibration_loss(choice: tuple[float, float]) -> tuple[float, float, float]:
        """
        Rank a declared point-calibration pair using only reserved calibration truth.

        Args:
            choice (tuple[float, float]): Global scale followed by neutral support pseudocount.

        Returns:
            tuple[float, float, float]: Primary Brier, then stronger shrinkage and larger support regularization on ties.
        """
        scale, pseudocount = choice
        metrics = score_hybrid(_calibrate(raw, scale=scale, pseudocount=pseudocount, method="candidate"))
        score = next(item.brier for item in metrics if item.seconds == settings.primary_seconds)
        return (score if score is not None else math.inf, scale, -pseudocount)

    scale, pseudocount = min(((index / 4, value) for index in range(5) for value in settings.support_pseudocounts), key=calibration_loss)
    candidate = evolve(artifacts[chosen], calibration_scale=scale, support_pseudocount=pseudocount)
    frozen = timestamp()
    candidate_sha = write_record(candidate, output / "candidate.json")
    write_record(
        {"selected": chosen, "scale": scale, "support_pseudocount": pseudocount, "frozen_utc": frozen, "confirmation_outcomes_used": False},
        output / "selection.json",
    )
    _LOGGER.info(
        "Froze refinement candidate and calibration before confirmation: method=%s scale=%g support=%g", chosen, scale, pseudocount
    )
    confirmation = _replay(
        groups["confirmation"],
        {"candidate": candidate},
        cutoffs,
        inputs.frames,
        phase="confirmation",
        direct=direct,
        settings=settings,
        clock=clock,
        deadline=deadline,
    )
    observations = (*selection, *calibration, *confirmation)
    decision = qualify_refinement(confirmation, settings)
    if (
        bundle != {**runtime_digests(), **source_digests(("studies/hybrid/refinement.py",))}
        or _input_hashes(inputs.paths, max_bytes) != inputs.hashes
    ):
        raise ValueError("Refinement source or evidence changed during execution; no qualified result is published")
    report = RefinementReport(
        settings,
        source_revision,
        bundle,
        versions,
        inputs.hashes,
        ownership,
        cutoffs,
        chosen,
        tuple(artifacts),
        scale,
        pseudocount,
        frozen,
        candidate_sha,
        observations,
        score_hybrid(observations),
        decision,
    )
    write_record(report, output / "refinement-report.json")
    _LOGGER.info(
        "Refinement complete: confirmation_drops=%d qualified=%s; packaged default unchanged", decision.eligible, decision.qualifies
    )
    return report


def read_refinement_report(path: Path) -> RefinementReport:
    """
    Read bounded saved refinement evidence and recompute its metrics, confirmation gates and frozen-artifact binding.

    Args:
        path (Path): Existing refinement-report.json beside its original candidate.json.

    Returns:
        RefinementReport: Validated saved evidence without replay, training, source refresh or default mutation.

    Raises:
        ValueError: If record bytes, cohort ownership, scores, qualification or frozen artifact disagree.
    """
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024**2:
        raise ValueError("Refinement reports must be regular files within the 64-MiB allowance")
    try:
        report = record_converter().structure(json.loads(path.read_bytes()), RefinementReport)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed refinement report") from error
    identities = [key for values in report.partitions.values() for key in values]
    candidate_path = path.parent / "candidate.json"
    candidate = read_hybrid_artifact(candidate_path)
    cases = {(item.round_id, item.seconds): item for item in report.cutoffs}
    methods = {
        "selection": (*report.candidate_methods, "direct-default"),
        "calibration": (report.selected, "direct-default"),
        "confirmation": ("candidate", "direct-default"),
    }
    expected = {
        (phase, method, identity, seconds)
        for phase, identities in report.partitions.items()
        for method in methods.get(phase, ())
        for identity in identities
        for seconds in report.settings.times
    }
    actual = {(item.phase, item.method, item.round_id, item.seconds) for item in report.observations}
    if (
        set(report.partitions) != {"selection", "calibration", "confirmation"}
        or len(set(identities)) != len(identities)
        or len(cases) != len(identities) * len(report.settings.times)
        or len(cases) != len(report.cutoffs)
        or actual != expected
        or len(actual) != len(report.observations)
        or candidate.method != report.selected
        or candidate.source_revision != report.source_revision
        or candidate.calibration_scale != report.calibration_scale
        or candidate.support_pseudocount != report.support_pseudocount
        or hashlib.sha256(candidate_path.read_bytes()).hexdigest() != report.candidate_sha256
        or score_hybrid(report.observations) != report.metrics
        or qualify_refinement(report.observations, report.settings) != report.decision
        or any(
            item.round_id not in report.partitions.get(item.phase, ())
            or (item.round_id, item.seconds) not in cases
            or item.modeled_open != cases[item.round_id, item.seconds].betting_open
            for item in report.observations
        )
    ):
        raise ValueError("Refinement ownership, recomputed evidence or frozen candidate binding differs")
    return report
