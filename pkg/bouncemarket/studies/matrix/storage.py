"""
Own exclusive study records, bounded reads, progress history and local writer admission.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, overload

import cattrs
from attrs import define, field

from bouncemarket.storage import publish_bytes
from bouncemarket.studies.matrix.records import FrozenMatrix, MatrixManifest, MatrixReport, ProgressObservation
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from collections.abc import Generator
    from typing import TextIO

__all__ = ["save_record", "read_record", "progress", "study_lock", "study_path", "read_progress", "audit_segments"]

_LOGGER = logging.getLogger(__name__)


@define
class _SegmentedAudit:
    """
    Keep long live audits in lossless bounded files suitable for the study's Git retention contract.

    Attributes:
        directory (Path): Owned public-evidence directory.
        prefix (str): Safe unique invocation segment prefix.
        maximum_bytes (int): Maximum bytes in one file, normally 32 MiB.
        maximum_total_bytes (int): Maximum aggregate bytes, including earlier segments.
        stream (TextIO | None): Current owned file, opened only when a record is written.
        size (int): Encoded byte count in the current file.
        index (int): Stable segment ordinal for this writer.
        closed (bool): Whether the enclosing owner has finalized the writer.
        total (int): Encoded bytes retained across all segments in this evidence directory.
    """

    directory: Path
    prefix: str
    maximum_bytes: int
    maximum_total_bytes: int
    stream: TextIO | None = field(default=None, init=False, repr=False)
    size: int = field(default=0, init=False)
    index: int = field(default=0, init=False)
    closed: bool = field(default=False, init=False)
    total: int = field(default=0, init=False)

    def write(self, value: str, /) -> int:
        """
        Rotate before a complete record would cross the per-file byte bound.

        Args:
            value (str): Already sanitized complete JSON line.

        Returns:
            int: Number of text characters written, preserving every record in order.

        Raises:
            ValueError: If the writer is closed or one record exceeds the file budget.
        """
        count = len(value.encode())
        if self.closed or count > self.maximum_bytes or self.total + count > self.maximum_total_bytes:
            raise ValueError("Matrix audit writer is closed or its bounded segment/aggregate byte budget is exhausted")
        if self.stream is None or self.size + count > self.maximum_bytes:
            if self.stream is not None:
                self.stream.close()
            self.index += 1
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"connection-{self.prefix}-{self.index:05d}.jsonl"
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            self.stream = os.fdopen(descriptor, "w", encoding="utf-8", newline="\n")
            self.size = 0
        written = self.stream.write(value)
        self.size += count
        self.total += count
        return written

    def flush(self) -> None:
        """
        Flush the active segment without closing caller-owned operation state.

        Returns:
            None: Complete forecast records reach their file before settlement.
        """
        if self.stream is not None:
            self.stream.flush()

    def close(self) -> None:
        """
        Finalize the owned segment and reject subsequent writes.

        Returns:
            None: Repeated closes are safe.
        """
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        self.closed = True


@contextmanager
def audit_segments(
    directory: Path,
    prefix: str,
    *,
    maximum_bytes: int = 32 * 1024**2,
    maximum_total_bytes: int = 1024**3,
) -> Generator[_SegmentedAudit]:
    """
    Own a lossless rotating audit stream throughout one bounded live collection.

    Args:
        directory (Path): Owned evidence directory.
        prefix (str): Safe invocation identity containing letters, digits, hyphens or underscores.
        maximum_bytes (int): Positive per-file limit, at most 64 MiB.
        maximum_total_bytes (int): Positive total evidence budget for this directory, including prior invocations.

    Yields:
        _SegmentedAudit: Writer implementing the forecast recorder's narrow text-sink protocol.

    Raises:
        ValueError: If the prefix or segment bound is invalid.
    """
    if (
        not prefix
        or not prefix.isascii()
        or len(prefix) > 60
        or not prefix.replace("-", "").replace("_", "").isalnum()
        or not 1 <= maximum_bytes <= 64 * 1024**2
        or not maximum_bytes <= maximum_total_bytes <= 2 * 1024**3
        or directory.is_symlink()
        or directory.exists()
        and not directory.is_dir()
    ):
        raise ValueError("Use a safe bounded audit prefix and a segment limit up to 64 MiB")
    existing = tuple(directory.glob("connection-*.jsonl"))
    if any(path.is_symlink() or not path.is_file() for path in existing):
        raise ValueError("Matrix audit evidence cannot follow symbolic links")
    writer = _SegmentedAudit(directory, prefix, maximum_bytes, maximum_total_bytes)
    writer.total = sum(path.stat().st_size for path in existing)
    try:
        yield writer
    finally:
        writer.close()


def save_record(value: object, path: Path) -> str:
    """
    Exclusively publish one finite JSON evidence record.

    Args:
        value (object): Owned attrs record or ordinary JSON-compatible data.
        path (Path): New destination beneath the selected study.

    Returns:
        str: Digest of the fsynced, exclusively published bytes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(cattrs.unstructure(value), indent=2, allow_nan=False).encode() + b"\n"
    return publish_bytes(data, path)


@overload
def read_record(path: Path, record_type: type[MatrixManifest]) -> MatrixManifest: ...


@overload
def read_record(path: Path, record_type: type[FrozenMatrix]) -> FrozenMatrix: ...


@overload
def read_record(path: Path, record_type: type[MatrixReport]) -> MatrixReport: ...


def read_record(
    path: Path,
    record_type: type[MatrixManifest] | type[FrozenMatrix] | type[MatrixReport],
) -> MatrixManifest | FrozenMatrix | MatrixReport:
    """
    Read and strictly structure a bounded matrix evidence file.

    Args:
        path (Path): Existing JSON evidence, at most 32 MiB.
        record_type (type[MatrixManifest] | type[FrozenMatrix] | type[MatrixReport]): Authoritative evidence contract to restore.

    Returns:
        MatrixManifest | FrozenMatrix | MatrixReport: Validated evidence matching the selected contract.

    Raises:
        ValueError: If the selected evidence is oversized or malformed.
    """
    if path.is_symlink() or path.stat().st_size > 32 * 1024**2:
        raise ValueError("Matrix evidence must be a regular bounded JSON file")
    try:
        return record_converter().structure(json.loads(path.read_bytes()), record_type)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid matrix evidence record") from error


def study_path(root: Path, relative: str) -> Path:
    """
    Resolve a manifest-owned relative destination without crossing its study boundary.

    Args:
        root (Path): Selected study root.
        relative (str): Owned study-relative path from a validated record.

    Returns:
        Path: Resolved path within the selected root.

    Raises:
        ValueError: If a path is absolute or escapes through components or a symlink.
    """
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts or not (root / candidate).resolve().is_relative_to(root.resolve()):
        raise ValueError("Matrix artifact path must remain inside its study")
    return root / candidate


def progress(root: Path, phase: str, *, completed: int, target: int, at: str) -> None:
    """
    Append a bounded non-sensitive lifecycle observation and emit an INFO audit event.

    Args:
        root (Path): Owned study whose data directory already exists.
        phase (str): Operational phase name.
        completed (int): Confirmed independent units completed in this phase.
        target (int): Predeclared target units.
        at (str): Actual UTC timestamp supplied by orchestration.

    Returns:
        None: Appends one progress line without rewriting history.
    """
    value = ProgressObservation(phase, completed, target, at)
    with (root / "data/progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(cattrs.unstructure(value), allow_nan=False) + "\n")
        stream.flush()
    _LOGGER.info("Matrix %s: %d/%d", phase, completed, target)


def read_progress(root: Path, *, tail: int = 5) -> tuple[ProgressObservation, ...]:
    """
    Query bounded local lifecycle history without connecting to the game or refreshing it.

    Args:
        root (Path): Selected existing study.
        tail (int): One through 100 most recent progress observations to return.

    Returns:
        tuple[ProgressObservation, ...]: Most recent observations in original order, or empty before progress exists.

    Raises:
        ValueError: If the requested bound or stored JSONL is invalid.
    """
    path = root / "data/progress.jsonl"
    if not 1 <= tail <= 100:
        raise ValueError("Select one through 100 progress observations")
    if not path.exists():
        return ()
    if path.is_symlink() or path.stat().st_size > 16 * 1024**2:
        raise ValueError("Matrix progress exceeds its bounded regular-file contract")
    values = []
    for line in path.read_text().splitlines():
        value = record_converter().structure(json.loads(line), ProgressObservation)
        values.append(value)
    return tuple(values[-tail:])


@contextmanager
def study_lock(root: Path) -> Generator[None]:
    """
    Hold one local POSIX writer lock throughout collection, training and live testing.

    Args:
        root (Path): Existing or new study root on a local filesystem.

    Yields:
        None: Exclusive single-writer ownership; the lock is released on cancellation or failure.

    Raises:
        ValueError: If another process owns the selected study.
    """
    import fcntl

    data = root / "data"
    lock = data / ".matrix-study.lock"
    if data.is_symlink() or lock.is_symlink() or lock.exists() and not lock.is_file():
        raise ValueError("Matrix writer ownership requires local regular state without symbolic links")
    data.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another process owns this matrix study; inspect its existing job before resuming") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
