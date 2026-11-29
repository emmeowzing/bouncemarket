"""
Restore owned retained partitions and strictly recomputable hybrid reports without starting work from read-only queries.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

from bouncemarket.game.layout import require_canonical_layout
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.studies.hybrid.records import HybridReport
from bouncemarket.studies.hybrid.scoring import score_hybrid
from bouncemarket.studies.necessity.storage import read_report
from bouncemarket.trajectories.serialization import load_trajectory, record_converter

if TYPE_CHECKING:
    from bouncemarket.studies.necessity.records import NecessityReport
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["retained_partitions", "read_hybrid_report", "hybrid_status"]


def _diagnostic_number(value: object, target: object) -> float | int:
    """
    Discriminate actual JSON integer counts from finite floating-point diagnostic losses.

    Args:
        value (object): Decoded JSON number, retained caller-owned.
        target (object): Requested numeric union supplied by the converter.

    Returns:
        float | int: Original finite numeric type, without boolean or string coercion.

    Raises:
        ValueError: If the diagnostic is not an actual finite JSON number.
    """
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("Hybrid diagnostic values must be finite JSON integers or floats")


def retained_partitions(source: Path, *, max_bytes: int) -> tuple[NecessityReport, dict[str, tuple[Trajectory, ...]]]:
    """
    Reuse exact original whole-drop ownership and byte/motion bindings without acquisition or repartitioning.

    Args:
        source (Path): Original necessity-report.json beside its owned rounds directory.
        max_bytes (int): Aggregate raw-source byte budget.

    Returns:
        tuple[NecessityReport, dict[str, tuple[Trajectory, ...]]]: Validated prior evidence and original training/validation/test drops.

    Raises:
        ValueError: If source identity, visibility domain, geometry, completeness or aggregate byte bounds changed.
    """
    prior = read_report(source)
    if not 1 <= max_bytes <= 2 * 1024**3 or not 12 <= len(prior.specification.sources) <= 1000:
        raise ValueError("Use a bounded retained source and explicit aggregate source-byte budget")
    root = source.parent / "rounds"
    partitions: dict[str, list[Trajectory]] = {"training": [], "validation": [], "test": []}
    total = 0
    for binding in prior.specification.sources:
        path = root / f"round-{binding.round_id}.json"
        if path.is_symlink() or not path.is_file() or path.resolve().parent != root.resolve():
            raise ValueError("Hybrid source records must be regular owned round files")
        if path.stat().st_size > min(8 * 1024**2, max_bytes - total):
            raise ValueError("Hybrid retained source exceeds its individual or aggregate read budget")
        data = path.read_bytes()
        total += len(data)
        if total > max_bytes or hashlib.sha256(data).hexdigest() != binding.record_sha256:
            raise ValueError("Hybrid retained source exceeded its budget or changed an exact record binding")
        trajectory = load_trajectory(path)
        if (
            trajectory.source not in {"live", "historical"}
            or trajectory.source != binding.source
            or trajectory.round_id != binding.round_id
            or trajectory.fps != 60
            or not trajectory.complete
            or motion_fingerprint(trajectory) != binding.motion_sha256
        ):
            raise ValueError("Hybrid research requires original complete real 60 Hz drops with exact motion bindings")
        require_canonical_layout(trajectory.board)
        partitions[binding.partition].append(trajectory)
    return prior, {key: tuple(sorted(values, key=lambda item: item.round_id)) for key, values in partitions.items()}


def read_hybrid_report(path: Path) -> HybridReport:
    """
    Load a strict bounded report and verify actual scalar counts, partition ownership and reproducible metric summaries.

    Args:
        path (Path): Existing data/hybrid-report.json.

    Returns:
        HybridReport: Validated retained evidence without simulation, fitting, collection or mutation.

    Raises:
        ValueError: If bytes, numerical types, method ownership, partitions or summaries are inconsistent.
    """
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024**2:
        raise ValueError("Hybrid reports must be regular files within the 64-MiB bound")
    with path.open("rb") as stream:
        data = stream.read(64 * 1024**2 + 1)
    try:
        converter = record_converter()
        converter.register_structure_hook(float | int, _diagnostic_number)
        report = converter.structure(json.loads(data), HybridReport)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed hybrid study report") from error
    identities = [key for group in report.partitions.values() for key in group]
    methods = {item.key for item in report.methods}
    if (
        len(data) > 64 * 1024**2
        or len(methods) != len(report.methods)
        or report.selected not in methods
        or len(set(identities)) != len(identities)
        or set(report.partitions) != {"training", "selection", "calibration", "test"}
        or not 0 <= report.calibration_scale <= 1
        or report.default_promoted
        or any(item.correction is not None and item.parameters != item.correction.parameter_count for item in report.methods)
        or score_hybrid(report.observations) != report.metrics
        or any(
            item.round_id not in report.partitions[item.phase]
            for item in report.observations
            if item.phase in {"selection", "calibration", "test"}
        )
    ):
        raise ValueError("Hybrid partitions, model ownership, exploratory status or recomputed scores violate the retained contract")
    return report


def hybrid_status(root: Path) -> dict[str, object]:
    """
    Query retained local phase evidence without inferring process liveness or resuming a run.

    Args:
        root (Path): Selected study root.

    Returns:
        dict[str, object]: Explicit saved-evidence phase and no-network/no-mutation query scope.
    """
    names = ("specification.json", "frozen-methods.json", "selected-model.json", "hybrid-report.json")
    existing = [name for name in names if (root / "data" / name).is_file()]
    phases = {
        "specification.json": "measurement-or-fitting-incomplete",
        "frozen-methods.json": "selection-or-calibration-incomplete",
        "selected-model.json": "outer-replay-or-report-incomplete",
        "hybrid-report.json": "complete",
    }
    return {"state": phases[existing[-1]] if existing else "not-started", "records": existing, "network_access": False, "resumed": False}
