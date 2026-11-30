"""
Admit exact public evidence, freeze development-only policy choices and retain a separately scored later cohort.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import platform
from collections import defaultdict
from collections.abc import Callable
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING

import cattrs
import torch
from attrs import evolve, frozen

from bouncemarket.game.layout import require_canonical_layout
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, motion_fingerprint
from bouncemarket.learning.uncertainty import rounding_probability_bounds
from bouncemarket.storage import publish_bytes
from bouncemarket.studies.opportunity.analysis import (
    calibrate,
    evaluate_policy,
    policy_grid,
    priorities,
    qualify,
    select_policy,
)
from bouncemarket.studies.opportunity.records import (
    Entry,
    OpportunityReport,
    OpportunitySettings,
    PolicyArtifact,
    PolicySpec,
    PriceCell,
    PublicQuote,
)
from bouncemarket.trajectories.serialization import load_trajectory, record_converter, save_trajectory
from bouncemarket.visualization.provenance import source_digests

if TYPE_CHECKING:
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["run_opportunity_study", "read_opportunity_report", "study_status"]

_LOGGER = logging.getLogger(__name__)
_RUNTIME = (
    "studies/opportunity/records.py",
    "studies/opportunity/analysis.py",
    "studies/opportunity/operations.py",
    "learning/artifacts.py",
    "learning/features.py",
    "learning/inference.py",
    "learning/network.py",
    "learning/kernels.py",
    "learning/uncertainty.py",
    "learning/fingerprints.py",
    "trajectories/serialization.py",
    "game/layout.py",
    "studies/necessity/statistics.py",
)


@frozen
class _Inputs:
    """
    Own admitted complete public motion and minimal quotes without retaining private event payloads.

    Attributes:
        rounds (tuple[Trajectory, ...]): Calibration, selection and later confirmation in explicit capture order.
        partitions (dict[str, tuple[str, ...]]): Disjoint independent-drop identities.
        quotes (dict[str, tuple[PublicQuote, ...]]): Original public announcement order per drop.
        paths (dict[str, Path]): Original local file inventory, never serialized in a public report.
        hashes (dict[str, str]): Portable source labels bound to exact bytes.
        partial (int): Incomplete source records excluded before cohort assignment.
    """

    rounds: tuple[Trajectory, ...]
    partitions: dict[str, tuple[str, ...]]
    quotes: dict[str, tuple[PublicQuote, ...]]
    paths: dict[str, Path]
    hashes: dict[str, str]
    partial: int


def _save(value: object, path: Path) -> str:
    """
    Exclusively publish one strict JSON record with its complete immutable bytes.

    Args:
        value (object): Named record or supported dynamic inventory.
        path (Path): Unused destination beneath an existing or new owned data directory.

    Returns:
        str: Exact written SHA-256 digest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    return publish_bytes((json.dumps(cattrs.unstructure(value), indent=2, allow_nan=False) + "\n").encode(), path)


def _hashes(paths: dict[str, Path], maximum: int) -> dict[str, str]:
    """
    Hash bounded actual input bytes, refusing symbolic files and aggregate growth.

    Args:
        paths (dict[str, Path]): Portable labels and explicit original files.
        maximum (int): Aggregate actual byte budget.

    Returns:
        dict[str, str]: Complete exact byte identities.

    Raises:
        ValueError: If files are unsafe or exceed the aggregate allowance.
    """
    total = 0
    result = {}
    for key, path in paths.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Opportunity sources must be regular files without symbolic links")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while data := stream.read(1024 * 1024):
                total += len(data)
                if total > maximum:
                    raise ValueError("Opportunity inputs exceed the aggregate actual byte allowance")
                digest.update(data)
        result[key] = digest.hexdigest()
    return result


def _model_bytes(path: Path | None) -> bytes:
    """
    Read exact portable NN bytes at the model ownership boundary.

    Args:
        path (Path | None): Selected model or the unchanged packaged default.

    Returns:
        bytes: Original non-executable JSON, at most one MiB.

    Raises:
        ValueError: If a selected model is unsafe or oversized.
    """
    if path is not None:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024**2:
            raise ValueError("Select a regular portable model no larger than one MiB")
        return path.read_bytes()
    return files("bouncemarket").joinpath("assets/default-model.json").read_bytes()


def _admit(
    development: tuple[Path, ...],
    confirmation: tuple[Path, ...],
    events: tuple[Path, ...],
    settings: OpportunitySettings,
    model: PathClassifier,
    training: tuple[str, ...],
    maximum: int,
) -> _Inputs:
    """
    Admit separately supplied cohorts and only their public price projections, preserving every source binding.

    Args:
        development (tuple[Path, ...]): Earlier capture directories in explicit chronological order.
        confirmation (tuple[Path, ...]): Later separately reserved capture directories.
        events (tuple[Path, ...]): Original streams; private event types and extra quote fields are discarded.
        settings (OpportunitySettings): Fixed calibration/selection ownership.
        model (PathClassifier): Frozen CPU classifier with current motion provenance.
        training (tuple[str, ...]): Original model training identities.
        maximum (int): Aggregate original input-byte budget.

    Returns:
        _Inputs: Unique complete real trajectories and actual public price/admission announcements.

    Raises:
        ValueError: If ownership, overlap, source shape, event chronology, geometry or byte bounds are invalid.
    """
    if (
        not development
        or not confirmation
        or not events
        or not 1 <= maximum <= 2 * 1024**3
        or model.training_fingerprint_contract != MOTION_FINGERPRINT_CONTRACT
        or not training
        or len(model.training_fingerprints) != len(training)
        or model.specification.kind != "position"
    ):
        raise ValueError("Use separate real cohorts and a position NN with complete current training-motion provenance")
    paths = {f"events-{index}": path for index, path in enumerate(events)}
    buckets: dict[str, list[Trajectory]] = {"development": [], "confirmation": []}
    inventory: list[tuple[str, Path]] = []
    for phase, directories in (("development", development), ("confirmation", confirmation)):
        for index, directory in enumerate(directories):
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError("Capture cohorts must be existing regular directories")
            selected = tuple(sorted(directory.glob("round-*.json")))
            if not selected:
                raise ValueError("Each opportunity cohort directory must contain recorded rounds")
            for path in selected:
                paths[f"{phase}-{index}:{path.name}"] = path
                inventory.append((phase, path))
    hashes = _hashes(paths, maximum)
    seen_ids: set[str] = set()
    seen_motion: set[str] = set()
    partial = 0
    for phase, path in inventory:
        trajectory = load_trajectory(path)
        if not trajectory.complete:
            partial += 1
            continue
        require_canonical_layout(trajectory.board)
        fingerprint = motion_fingerprint(trajectory)
        if (
            trajectory.source not in {"live", "historical"}
            or trajectory.fps != 60
            or tuple(item.frame for item in trajectory.samples) != tuple(range(len(trajectory.samples)))
            or trajectory.outcome not in {"left", "right"}
            or trajectory.round_id in seen_ids
            or fingerprint in seen_motion
            or trajectory.round_id in training
            or fingerprint in model.training_fingerprints
        ):
            raise ValueError("Opportunity cohorts must be unique complete real 60-Hz drops independent of NN training motion")
        seen_ids.add(trajectory.round_id)
        seen_motion.add(fingerprint)
        buckets[phase].append(trajectory)
    if (
        len(buckets["development"]) != settings.calibration_rounds + settings.selection_rounds
        or len(buckets["confirmation"]) < settings.minimum_confirmation
        or len(buckets["confirmation"]) > 1000
    ):
        raise ValueError("Development must exactly fill calibration/selection; later confirmation must meet its declared count")

    # Only named public fields survive this boundary, even when the original stream contains account/order events.
    quotes: dict[str, list[PublicQuote]] = defaultdict(list)
    converter = record_converter()
    for path in events:
        with path.open("rb") as stream:
            while line := stream.readline(128 * 1024 + 1):
                if len(line) > 128 * 1024:
                    raise ValueError("Opportunity stream events must fit the 128-KiB line allowance")
                value = json.loads(line)
                if not isinstance(value, dict) or value.get("event") != "quote_forecast":
                    continue
                raw = value.get("quote")
                if not isinstance(raw, dict):
                    raise ValueError("Opportunity quote events require a public quote object")
                if raw.get("round_id") not in seen_ids:
                    continue
                projected = {
                    name: raw.get(name)
                    for name in (
                        "round_id",
                        "frame",
                        "left_price",
                        "right_price",
                        "left_cost",
                        "right_cost",
                        "betting_open",
                    )
                }
                try:
                    quote = converter.structure(projected, PublicQuote)
                except (TypeError, ValueError, cattrs.ClassValidationError) as error:
                    raise ValueError("A selected public opportunity quote is malformed") from error
                group = quotes[quote.round_id]
                if group and quote.frame < group[-1].frame:
                    raise ValueError("Public quote announcements must advance within each independent drop")
                group.append(quote)
    if seen_ids != set(quotes):
        raise ValueError("Every admitted opportunity drop requires its original public quote stream")
    partitions = {
        "calibration": tuple(item.round_id for item in buckets["development"][: settings.calibration_rounds]),
        "selection": tuple(item.round_id for item in buckets["development"][settings.calibration_rounds :]),
        "confirmation": tuple(item.round_id for item in buckets["confirmation"]),
    }
    if _hashes(paths, maximum) != hashes:
        raise ValueError("An opportunity source changed during admission")
    return _Inputs(
        (*buckets["development"], *buckets["confirmation"]),
        partitions,
        {key: tuple(value) for key, value in quotes.items()},
        paths,
        hashes,
        partial,
    )


def _entries(inputs: _Inputs, settings: OpportunitySettings, model: PathClassifier) -> tuple[Entry, ...]:
    """
    Replay only the causal first crossing of each predeclared entry time.

    Args:
        inputs (_Inputs): Admitted immutable public motion and prices.
        settings (OpportunitySettings): Nominal entry times and maximum announcement delay.
        model (PathClassifier): Frozen basic NN, never trained or mutated here.

    Returns:
        tuple[Entry, ...]: Every independent drop/cutoff, including missing and actually closed states.
    """
    phases = {key: phase for phase, identifiers in inputs.partitions.items() for key in identifiers}
    result = []
    for trajectory in inputs.rounds:
        for seconds in settings.times:
            quote = next((item for item in inputs.quotes[trajectory.round_id] if item.frame >= seconds * trajectory.fps), None)
            frame = quote.frame if quote is not None else None
            sample = trajectory.samples[frame] if frame is not None and frame < len(trajectory.samples) else None
            reason = (
                "No crossing announcement"
                if quote is None
                else "Announcement outside retained motion"
                if sample is None
                else "Crossing announcement exceeded maximum delay"
                if quote.frame / trajectory.fps - seconds > settings.maximum_delay + 1e-12
                else "Observed market closed"
                if not quote.betting_open
                else "Executable one-share costs unavailable"
                if quote.left_cost is None or quote.right_cost is None
                else "Observed open first-crossing entry"
            )
            eligible = reason == "Observed open first-crossing entry"
            probability = lower = upper = None
            if eligible and frame is not None:
                # Remove all later samples and every settlement field before asking the unchanged classifier for a forecast.
                prefix = evolve(
                    trajectory,
                    samples=trajectory.samples[: frame + 1],
                    arrivals=(),
                    complete=False,
                    outcome=None,
                    result_added=False,
                    incomplete_reason="Causal first-crossing opportunity replay without future motion or outcome",
                )
                bounds = rounding_probability_bounds(model, prefix, frame)
                probability, lower, upper = bounds.probability_right, bounds.lower, bounds.upper
            result.append(
                Entry(
                    trajectory.round_id,
                    phases[trajectory.round_id],
                    seconds,
                    frame,
                    sample.x if sample is not None else None,
                    sample.y if sample is not None else None,
                    eligible,
                    reason,
                    probability,
                    lower,
                    upper,
                    quote.left_cost if quote is not None else None,
                    quote.right_cost if quote is not None else None,
                    trajectory.outcome == "right",
                )
            )
    return tuple(result)


def _prices(inputs: _Inputs, settings: OpportunitySettings) -> tuple[PriceCell, ...]:
    """
    Average the first observed open visit per development drop and cell without consulting any outcome.

    Args:
        inputs (_Inputs): Exact source motion and minimal quotes.
        settings (OpportunitySettings): Fine descriptive map geometry.

    Returns:
        tuple[PriceCell, ...]: Supported cells with explicit independent cost coverage.
    """
    groups: dict[tuple[int, int], list[PublicQuote]] = defaultdict(list)
    development = {*inputs.partitions["calibration"], *inputs.partitions["selection"]}
    for trajectory in inputs.rounds:
        if trajectory.round_id not in development:
            continue
        seen: set[tuple[int, int]] = set()
        for quote in inputs.quotes[trajectory.round_id]:
            if not quote.betting_open or quote.frame >= len(trajectory.samples):
                continue
            position = trajectory.samples[quote.frame]
            column = min(settings.map_columns - 1, max(0, int(position.x / trajectory.board.width * settings.map_columns)))
            row = min(settings.map_rows - 1, max(0, int(position.y / trajectory.board.height * settings.map_rows)))
            if (column, row) not in seen:
                seen.add((column, row))
                groups[column, row].append(quote)
    result = []
    for (column, row), quotes in sorted(groups.items()):
        costs = tuple(item for item in quotes if item.left_cost is not None and item.right_cost is not None)
        result.append(
            PriceCell(
                column,
                row,
                len(quotes),
                fmean(item.left_price for item in quotes),
                fmean(item.right_price for item in quotes),
                fmean(item.left_cost for item in costs if item.left_cost is not None) if costs else None,
                fmean(item.right_cost for item in costs if item.right_cost is not None) if costs else None,
                len(costs),
            )
        )
    return tuple(result)


def run_opportunity_study(
    development: tuple[Path, ...],
    confirmation: tuple[Path, ...],
    events: tuple[Path, ...],
    output: Path,
    settings: OpportunitySettings,
    *,
    source_revision: str,
    timestamp: Callable[[], str],
    model_path: Path | None = None,
    max_bytes: int = 256 * 1024**2,
) -> OpportunityReport:
    """
    Procure an offline source-bound comparison and public data export without acquisition, fitting, orders or default mutation.

    Args:
        development (tuple[Path, ...]): Earlier capture directories in actual order.
        confirmation (tuple[Path, ...]): Separately reserved later capture directories.
        events (tuple[Path, ...]): Original public/private mixed streams, projected to named public fields.
        output (Path): New named-study destination.
        settings (OpportunitySettings): Complete experiment declared before confirmation evaluation.
        source_revision (str): Exact committed source selected by the CLI boundary.
        timestamp (Callable[[], str]): Explicit UTC recording clock used only at policy freeze.
        model_path (Path | None): Frozen basic NN; None preserves the packaged default.
        max_bytes (int): Aggregate original data-byte allowance.

    Returns:
        OpportunityReport: Full numerical comparison with exact exported data bindings.

    Raises:
        ValueError: If evidence is unsafe, overlapping, mutable, unsupported or already published at the destination.
    """
    if (
        output.exists()
        or output.is_symlink()
        or len(source_revision) != 40
        or any(char not in "0123456789abcdef" for char in source_revision)
    ):
        raise ValueError("Choose an unused opportunity study destination and exact committed source")
    original_model = _model_bytes(model_path)
    model_sha = hashlib.sha256(original_model).hexdigest()
    model, training = load_model(model_path, device="cpu")
    if _model_bytes(model_path) != original_model:
        raise ValueError("The portable NN changed during loading")
    inputs = _admit(development, confirmation, events, settings, model, training, max_bytes)
    bundle = {**source_digests(_RUNTIME), "portable-model": model_sha}
    output.mkdir(parents=True)
    specification_sha = _save(
        {
            "settings": settings,
            "source_revision": source_revision,
            "runtime_sha256": bundle,
            "inputs_sha256": inputs.hashes,
            "partitions": inputs.partitions,
            "entry_rule": "First actual announcement at or after nominal time, within maximum_delay; no retrospective last-before choice",
            "selection_rule": "Maximum log terminal/start cash; ties: lower drawdown, more trades, stable key. Support/drawdown gate.",
            "uncertainty_target": "Calibration-cohort outcome frequencies; neither interval is a per-frame probability guarantee",
            "execution_scope": "One share per drop at recorded quotes. Fills, counterfactual market impact and live profit unassessed.",
        },
        output / "data/specification.json",
    )
    data_hashes = {"data/specification.json": specification_sha}
    (output / "data").mkdir(exist_ok=True)
    data_hashes["data/model.json"] = publish_bytes(original_model, output / "data/model.json")
    for trajectory in inputs.rounds:
        phase = next(name for name, identities in inputs.partitions.items() if trajectory.round_id in identities)
        path = output / "data" / phase / "rounds" / f"round-{trajectory.round_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        data_hashes[str(path.relative_to(output))] = save_trajectory(trajectory, path)
    public_events = "".join(
        json.dumps({"event": "quote_forecast", "quote": cattrs.unstructure(quote)}, allow_nan=False) + "\n"
        for trajectory in inputs.rounds
        for quote in inputs.quotes[trajectory.round_id]
    ).encode()
    data_hashes["data/public-quotes.jsonl"] = publish_bytes(public_events, output / "data/public-quotes.jsonl")
    entries = _entries(inputs, settings, model)
    data_hashes["data/entries.json"] = _save(entries, output / "data/entries.json")
    calibration_entries = tuple(item for item in entries if item.phase == "calibration")
    board = inputs.rounds[0].board
    calibration = calibrate(calibration_entries, settings, board.width, board.height)
    selection_entries = tuple(item for item in entries if item.phase == "selection" and item.seconds == settings.primary_seconds)
    selection = tuple(
        evaluate_policy(selection_entries, policy, calibration, settings, board.width, board.height) for policy in policy_grid(settings)
    )
    chosen, selection_eligible = select_policy(selection, settings)
    development_entries = tuple(item for item in entries if item.phase != "confirmation")
    development_sha = hashlib.sha256(
        json.dumps(cattrs.unstructure(development_entries), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    artifact = PolicyArtifact(
        "opportunity-policy-v1",
        settings,
        chosen,
        calibration,
        model_sha,
        development_sha,
        source_revision,
        timestamp(),
        selection_eligible,
    )

    # This exclusive publication happens before any confirmation-policy settlement is evaluated.
    policy_sha = _save(artifact, output / "data/policy.json")
    data_hashes["data/policy.json"] = policy_sha
    _LOGGER.info(
        "Froze development-only opportunity policy before confirmation: %s; selection qualified=%s", chosen.key, selection_eligible
    )
    targets = priorities(
        tuple(item for item in calibration_entries if item.seconds == settings.primary_seconds),
        chosen,
        calibration,
        settings,
        board.width,
        board.height,
    )
    target_csv = io.StringIO()
    writer = csv.writer(target_csv)
    writer.writerow(("column", "row", "independent_drops", "supported_drops", "decision_sensitivity_proxy", "reason"))
    writer.writerows((item.column, item.row, item.drops, item.supported_drops, item.sensitivity, item.reason) for item in targets)
    data_hashes["data/training-priorities.csv"] = publish_bytes(target_csv.getvalue().encode(), output / "data/training-priorities.csv")
    controls = (
        PolicySpec("current-nn", "raw", "pointwise", 0.0, 1.0),
        PolicySpec("risk-matched-nn", "raw", "pointwise", 0.0, chosen.exposure_fraction),
        chosen,
    )
    confirmed = tuple(
        evaluate_policy(
            tuple(item for item in entries if item.phase == "confirmation" and item.seconds == seconds),
            policy,
            calibration,
            settings,
            board.width,
            board.height,
        )
        for seconds in settings.times
        for policy in controls
    )
    current = next(item for item in confirmed if item.policy.key == "current-nn" and item.seconds == settings.primary_seconds)
    candidate = next(item for item in confirmed if item.policy == chosen and item.seconds == settings.primary_seconds)
    gain, interval, bounded, reasons = qualify(candidate, current, selection_eligible, settings)
    report = OpportunityReport(
        "opportunity-study-v1",
        settings,
        source_revision,
        bundle,
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "machine": platform.machine(),
            "torch_threads": str(torch.get_num_threads()),
        },
        inputs.hashes,
        inputs.partitions,
        inputs.partial,
        entries,
        calibration,
        selection,
        confirmed,
        chosen,
        policy_sha,
        selection_eligible,
        gain,
        interval,
        bounded,
        not reasons,
        reasons,
        _prices(inputs, settings),
        targets,
        data_hashes,
    )
    if (
        _hashes(inputs.paths, max_bytes) != inputs.hashes
        or _model_bytes(model_path) != original_model
        or source_digests(_RUNTIME) != {key: value for key, value in bundle.items() if key != "portable-model"}
    ):
        raise ValueError("Opportunity source or model changed during execution; no final report is accepted")
    _save(report, output / "data/opportunity-report.json")
    _LOGGER.info(
        "Completed opportunity confirmation: %d independent drops, %d open entries, %d candidate trades; qualified=%s",
        candidate.rounds,
        candidate.eligible,
        candidate.trades,
        report.qualifies,
    )
    return report


def read_opportunity_report(root: Path) -> OpportunityReport:
    """
    Restore and independently recompute numerical policy evidence without inference, fitting or source refresh.

    Args:
        root (Path): Existing named-study root.

    Returns:
        OpportunityReport: Validated full report and unchanged frozen policy/data inventory.

    Raises:
        ValueError: If data bytes, ownership, counts, source references or recomputed decisions differ.
    """
    path = root / "data/opportunity-report.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024**2:
        raise ValueError("Select a regular bounded opportunity report")
    try:
        report = record_converter().structure(json.loads(path.read_bytes()), OpportunityReport)
    except (TypeError, ValueError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed opportunity report") from error
    settings = report.settings
    expected = {
        (identity, seconds, phase)
        for phase, identities in report.partitions.items()
        for identity in identities
        for seconds in settings.times
    }
    actual = {(item.round_id, item.seconds, item.phase) for item in report.entries}
    identities = tuple(identity for group in report.partitions.values() for identity in group)
    required_data = {
        "data/specification.json",
        "data/model.json",
        "data/policy.json",
        "data/entries.json",
        "data/public-quotes.jsonl",
        "data/training-priorities.csv",
        *(f"data/{phase}/rounds/round-{identity}.json" for phase, group in report.partitions.items() for identity in group),
    }
    if (
        root.is_symlink()
        or set(report.data_sha256) != required_data
        or report.format != "opportunity-study-v1"
        or set(report.partitions) != {"calibration", "selection", "confirmation"}
        or len(identities) != len(set(identities))
        or actual != expected
        or len(actual) != len(report.entries)
        or len(report.partitions["calibration"]) != settings.calibration_rounds
        or len(report.partitions["selection"]) != settings.selection_rounds
        or len(report.partitions["confirmation"]) < settings.minimum_confirmation
    ):
        raise ValueError("Opportunity report lost whole-drop ownership or complete entry coverage")
    paths = {}
    for name in report.data_sha256:
        selected = root / name
        if not selected.resolve().is_relative_to(root.resolve()) or any(
            part.is_symlink() for part in (selected, *selected.parents) if part.is_relative_to(root)
        ):
            raise ValueError("Opportunity data references must remain inside their regular study boundary")
        paths[name] = selected
    if _hashes(paths, 512 * 1024**2) != report.data_sha256 or report.data_sha256.get("data/policy.json") != report.policy_sha256:
        raise ValueError("Opportunity numerical evidence changed after publication")
    exported_entries = record_converter().structure(json.loads((root / "data/entries.json").read_bytes()), tuple[Entry, ...])
    if exported_entries != report.entries:
        raise ValueError("Opportunity report differs from its independently retained entries")
    try:
        artifact = record_converter().structure(json.loads((root / "data/policy.json").read_bytes()), PolicyArtifact)
    except (TypeError, ValueError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed opportunity policy artifact") from error
    if (
        artifact.format != "opportunity-policy-v1"
        or not artifact.advisory_only
        or artifact.policy != report.selected
        or artifact.settings != settings
        or artifact.source_revision != report.source_revision
        or artifact.model_sha256 != report.runtime_sha256.get("portable-model")
        or report.data_sha256.get("data/model.json") != artifact.model_sha256
    ):
        raise ValueError("Opportunity report differs from its pre-confirmation policy")
    # Canonical geometry is independently checked against every source round during admission; use the exported first round here.
    first_id = report.partitions["calibration"][0]
    board = load_trajectory(root / "data/calibration/rounds" / f"round-{first_id}.json").board
    require_canonical_layout(board)
    calibration_entries = tuple(item for item in report.entries if item.phase == "calibration")
    calibration = calibrate(calibration_entries, settings, board.width, board.height)
    selection_entries = tuple(item for item in report.entries if item.phase == "selection" and item.seconds == settings.primary_seconds)
    selection = tuple(
        evaluate_policy(selection_entries, item, calibration, settings, board.width, board.height) for item in policy_grid(settings)
    )
    chosen, selection_eligible = select_policy(selection, settings)
    controls = (
        PolicySpec("current-nn", "raw", "pointwise", 0.0, 1.0),
        PolicySpec("risk-matched-nn", "raw", "pointwise", 0.0, chosen.exposure_fraction),
        chosen,
    )
    confirmed = tuple(
        evaluate_policy(
            tuple(item for item in report.entries if item.phase == "confirmation" and item.seconds == seconds),
            policy,
            calibration,
            settings,
            board.width,
            board.height,
        )
        for seconds in settings.times
        for policy in controls
    )
    candidate = next(item for item in confirmed if item.policy == chosen and item.seconds == settings.primary_seconds)
    current = next(item for item in confirmed if item.policy.key == "current-nn" and item.seconds == settings.primary_seconds)
    gain, interval, bounded, reasons = qualify(candidate, current, selection_eligible, settings)
    targets = priorities(
        tuple(item for item in calibration_entries if item.seconds == settings.primary_seconds),
        chosen,
        calibration,
        settings,
        board.width,
        board.height,
    )
    development = tuple(item for item in report.entries if item.phase != "confirmation")
    development_sha = hashlib.sha256(json.dumps(cattrs.unstructure(development), sort_keys=True, allow_nan=False).encode()).hexdigest()
    if (
        calibration != report.calibration
        or calibration != artifact.calibration
        or selection != report.selection
        or chosen != report.selected
        or selection_eligible != report.selection_eligible
        or selection_eligible != artifact.selection_eligible
        or confirmed != report.confirmation
        or targets != report.priorities
        or artifact.development_sha256 != development_sha
        or gain != report.paired_gain
        or interval != report.paired_interval
        or bounded != report.bounded_gain_interval
        or reasons != report.reasons
        or report.qualifies != (not reasons)
    ):
        raise ValueError("Opportunity reported metrics, intervals or qualification do not match frozen evidence")
    return report


def study_status(root: Path) -> dict[str, object]:
    """
    Report retained phase state without starting or refreshing an experiment.

    Args:
        root (Path): Selected study destination.

    Returns:
        dict[str, object]: Bounded absence, interrupted-stage or completed-summary status.
    """
    if (root / "data/opportunity-report.json").is_file():
        report = read_opportunity_report(root)
        return {
            "state": "complete",
            "partitions": {key: len(value) for key, value in report.partitions.items()},
            "selected": report.selected.key,
            "qualified": report.qualifies,
            "reasons": report.reasons,
        }
    return {
        "state": "policy-frozen"
        if (root / "data/policy.json").is_file()
        else "admitted"
        if (root / "data/specification.json").is_file()
        else "absent"
    }
