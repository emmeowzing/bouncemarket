"""
Publish owned necessity evidence exclusively and restore bounded typed reports without execution.
"""

from __future__ import annotations

import json
from pathlib import Path

import cattrs

from bouncemarket.storage import publish_bytes
from bouncemarket.studies.necessity.records import NecessityReport
from bouncemarket.studies.necessity.scoring import score_observations
from bouncemarket.trajectories.serialization import record_converter

__all__ = ["write_record", "read_report", "study_status"]

_MAX_BYTES = 64 * 1024**2


def write_record(value: object, path: Path) -> str:
    """
    Exclusively publish a complete finite JSON record beneath the owned study.

    Args:
        value (object): Owned attrs evidence or ordinary JSON-compatible data.
        path (Path): New evidence destination.

    Returns:
        str: SHA-256 of the fsynced published bytes.

    Raises:
        ValueError: If encoded evidence exceeds the readable record budget.
    """
    data = json.dumps(cattrs.unstructure(value), indent=2, allow_nan=False).encode() + b"\n"
    if len(data) > _MAX_BYTES:
        raise ValueError("Necessity evidence exceeds the 64-MiB record budget")
    path.parent.mkdir(parents=True, exist_ok=True)
    return publish_bytes(data, path)


def read_report(path: Path) -> NecessityReport:
    """
    Restore a bounded typed report and validate its declared observation/scoring contract.

    Args:
        path (Path): Existing data/necessity-report.json file.

    Returns:
        NecessityReport: Validated saved evidence without fitting, simulation, collection or source refresh.

    Raises:
        ValueError: If bytes, scalar types, model counts or score evidence are invalid.
    """
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_BYTES:
        raise ValueError("Necessity reports must be regular files within the 64-MiB bound")
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    try:
        report = record_converter().structure(json.loads(data), NecessityReport)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed necessity study report") from error
    if (
        len(data) > _MAX_BYTES
        or {method.key for method in report.fit.methods} != {"published-physics", "calibrated-contact", "contact-nn"}
        or len(report.fit.methods) != 3
        or len({item.round_id for item in report.specification.sources}) != len(report.specification.sources)
        or len({item.motion_sha256 for item in report.specification.sources}) != len(report.specification.sources)
        or {item.round_id for item in report.observations}
        != {item.round_id for item in report.specification.sources if item.partition == "test"}
        or any(
            item.round_id not in {source.round_id for source in report.specification.sources if source.partition != "test"}
            for item in report.fit.observations
        )
        or any(
            method.learned_parameters != (method.correction.parameter_count if method.correction is not None else 0)
            for method in (*report.fit.methods, *report.fit.validation_models)
        )
        or score_observations(report.observations, report.fit.methods, report.specification.settings) != report.metrics
    ):
        raise ValueError("Saved necessity partitions, model counts or score evidence do not satisfy their declared contract")
    return report


def study_status(root: Path) -> dict[str, object]:
    """
    Query local evidence presence without guessing process liveness or resuming work.

    Args:
        root (Path): Selected study root, which may not exist yet.

    Returns:
        dict[str, object]: Bounded file-state summary with completed evidence or an explicit incomplete phase.
    """
    report, fit, specification = (root / "data" / name for name in ("necessity-report.json", "frozen-controls.json", "specification.json"))
    state = "not-started-or-source-copy-incomplete"
    if report.is_file():
        state = "complete"
    elif fit.is_file():
        state = "replay-in-progress-or-interrupted"
    elif specification.is_file():
        state = "fitting-in-progress-or-interrupted"
    return {"state": state, "results_available": report.is_file(), "frozen_controls_available": fit.is_file(), "network_access": False}
