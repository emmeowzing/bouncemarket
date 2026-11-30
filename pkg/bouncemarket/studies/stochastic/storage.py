"""
Publish and query bounded source-bound stochastic study records without rerunning simulations or fitting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypeVar

import cattrs

from bouncemarket.storage import publish_bytes
from bouncemarket.studies.stochastic.records import StudyPlan, StudyReport
from bouncemarket.trajectories.serialization import record_converter

__all__ = ["MAX_STUDY_BYTES", "write_record", "read_record", "read_study", "owned_path"]

MAX_STUDY_BYTES = 64 * 1024 * 1024
_RecordT = TypeVar("_RecordT")


def write_record(value: object, path: Path, *, pretty: bool = False) -> str:
    """
    Exclusively publish one complete finite structured record within the explicit study byte budget.

    Args:
        value (object): Validated attrs record or closed JSON-compatible projection.
        path (Path): New owned destination whose parent already exists.
        pretty (bool): Whether to indent small human-readable design/model summaries.

    Returns:
        str: Exact SHA-256 of published bytes.

    Raises:
        ValueError: If the complete encoded record exceeds 64 MiB.
    """
    payload = (json.dumps(cattrs.unstructure(value), indent=2 if pretty else None, allow_nan=False) + "\n").encode()
    if len(payload) > MAX_STUDY_BYTES:
        raise ValueError("Stochastic study record exceeds its 64-MiB byte budget")
    return publish_bytes(payload, path)


# The pinned pydocstyle parser does not recognize a PEP 695 function docstring; retain the equivalent typed declaration.
def read_record(path: Path, expected: type[_RecordT]) -> _RecordT:  # noqa: UP047
    """
    Strictly structure a bounded existing study file without mutation or implicit source refresh.

    Args:
        path (Path): Existing regular JSON evidence file.
        expected (type[_RecordT]): Authoritative attrs or typed collection contract.

    Returns:
        _RecordT: Strictly structured caller-owned record.

    Raises:
        ValueError: If the file is linked, absent or larger than the supported budget.
    """
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_STUDY_BYTES:
        raise ValueError("Use an existing regular stochastic study record below 64 MiB")
    return record_converter().structure(json.loads(path.read_bytes()), expected)


def owned_path(root: Path, name: str) -> Path:
    """
    Resolve an artifact reference while preserving the selected study's filesystem boundary.

    Args:
        root (Path): Explicit retained study root.
        name (str): Safe study-relative artifact path.

    Returns:
        Path: Existing owned regular file, never a traversing or linked reference.

    Raises:
        ValueError: If a reference is absolute, traversing, linked or outside the selected study.
    """
    relative = Path(name)
    path = root / relative
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or any((root / Path(*relative.parts[:index])).is_symlink() for index in range(1, len(relative.parts) + 1))
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Study artifact reference must remain inside its selected regular-file boundary")
    if not path.is_file():
        raise ValueError("Retained study artifact is unavailable")
    return path


def read_study(root: Path, *, verify_files: bool = True) -> tuple[StudyPlan, StudyReport]:
    """
    Verify saved plan/model/raw-evidence bindings before bounded queries or presentation-only rendering.

    Args:
        root (Path): Existing retained stochastic study.
        verify_files (bool): Whether to check every bound raw/model digest; true for normal public queries.

    Returns:
        tuple[StudyPlan, StudyReport]: Strict predeclared design and completed source-bound summaries.

    Raises:
        ValueError: If plan, result, model ownership or any selected artifact digest differs.
    """
    plan_path = owned_path(root, "data/study-plan.json")
    plan = read_record(plan_path, StudyPlan)
    report = read_record(owned_path(root, "data/study-report.json"), StudyReport)
    if (
        report.version != 1
        or report.source_revision != plan.source_revision
        or report.input_sha256 != plan.input_sha256
        or report.plan_sha256 != hashlib.sha256(plan_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Retained stochastic study report differs from its pre-fit source/input plan")
    if verify_files:
        for name, digest in {**report.files, **{run.path: run.sha256 for run in report.models}}.items():
            path = owned_path(root, name)
            if path.stat().st_size > MAX_STUDY_BYTES or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Retained stochastic study model or raw-evidence digest changed")
    return plan, report
