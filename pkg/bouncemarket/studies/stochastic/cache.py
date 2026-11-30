"""
Retain exact complete parent replay receipts in a source-scoped, exclusively owned local cache.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Self

import cattrs
from attrs import frozen

from bouncemarket.storage import publish_bytes
from bouncemarket.studies.stochastic.records import ParentReplay, ReplaySettings
from bouncemarket.studies.stochastic.simulation import ReplayTask, validate_parent
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from types import TracebackType
    from typing import BinaryIO

__all__ = ["ReplayCache", "cache_inventory"]

_LOGGER = logging.getLogger(__name__)
_MAX_PARENT_BYTES = 4 * 1024 * 1024


@frozen
class CachedParent:
    """
    Bind one immutable mechanical receipt to its exact source/settings namespace.

    Attributes:
        scope_sha256 (str): Complete immutable mechanical-input namespace.
        result_sha256 (str): Digest of the canonical structured parent result.
        result (ParentReplay): Completed parent evidence without partial rollouts.
    """

    scope_sha256: str
    result_sha256: str
    result: ParentReplay


def _bytes(value: object) -> bytes:
    """
    Encode a structured cache value deterministically without changing caller-owned data.

    Args:
        value (object): Supported attrs record or JSON-compatible immutable projection.

    Returns:
        bytes: Canonical finite JSON with a final newline.
    """
    return (json.dumps(cattrs.unstructure(value), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


class ReplayCache:
    """
    Own one mechanical cache namespace while an explicit study run consumes or appends complete receipts.
    """

    def __init__(self, root: Path, binding: dict[str, object], settings: ReplaySettings) -> None:
        """
        Resolve a namespace without creating directories or acquiring a lock.

        Args:
            root (Path): Explicit ignored cache root.
            binding (dict[str, object]): Non-sensitive immutable source/physics/cohort inputs; copied into canonical bytes.
            settings (ReplaySettings): Mechanical result validation budget.

        """
        self.binding = _bytes(binding)
        self.scope = hashlib.sha256(self.binding).hexdigest()
        self.path = root / self.scope
        self.settings = settings
        self._lock: BinaryIO | None = None
        self._converter = record_converter()

    def __enter__(self) -> Self:
        """
        Acquire exclusive cache ownership before admitting reads or writes.

        Returns:
            Self: Current cache with a nonblocking lifetime ownership lock.

        Raises:
            ValueError: If another run owns the namespace or its binding differs.
        """
        self.path.mkdir(parents=True, exist_ok=True)
        lock = (self.path / ".owner.lock").open("a+b")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            lock.close()
            raise ValueError("This mechanical replay cache is already owned by another run") from error
        self._lock = lock
        binding = self.path / "scope.json"
        admitted = False
        try:
            if binding.exists():
                if binding.is_symlink() or binding.read_bytes() != self.binding:
                    raise ValueError("Mechanical replay cache binding differs from its source namespace")
            else:
                publish_bytes(self.binding, binding)
            admitted = True
        finally:
            # A failed or interrupted context entry still owns and must close the just-acquired lifetime lock.
            if not admitted:
                self.__exit__(None, None, None)
        _LOGGER.info("Opened source-bound mechanical cache %s", self.scope[:12])
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None) -> None:
        """
        Release the lifetime lock while retaining every completed cached receipt.

        Args:
            kind (type[BaseException] | None): Propagating exception class, if any.
            error (BaseException | None): Propagating exception value, if any.
            traceback (TracebackType | None): Original failure context, if any.

        Returns:
            None: Closes the owned lock without suppressing an exception.
        """
        if self._lock is not None:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def _path(self, task: ReplayTask) -> Path:
        """
        Resolve one literal safe parent filename only while this run owns the cache.

        Args:
            task (ReplayTask): Exact expected original parent.

        Returns:
            Path: Cache-local JSON destination.

        Raises:
            ValueError: If ownership or the bounded synthetic identity is invalid.
        """
        if self._lock is None or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", task.parent_id):
            raise ValueError("Cache access requires current ownership and a safe original parent identity")
        return self.path / f"{task.parent_id}.json"

    def load(self, task: ReplayTask) -> ParentReplay | None:
        """
        Read an existing exact receipt without refreshing or rerunning any future.

        Args:
            task (ReplayTask): Expected original motion and outcome binding.

        Returns:
            ParentReplay | None: Validated complete receipt, or None when this exact parent is absent.

        Raises:
            ValueError: If a present receipt is linked, oversized, corrupted or inconsistent.
        """
        path = self._path(task)
        if not path.exists():
            return None
        if path.is_symlink() or path.stat().st_size > _MAX_PARENT_BYTES:
            raise ValueError("Mechanical cache parent exceeds its regular-file byte budget")
        stored = self._converter.structure(json.loads(path.read_bytes()), CachedParent)
        if stored.scope_sha256 != self.scope or stored.result_sha256 != hashlib.sha256(_bytes(stored.result)).hexdigest():
            raise ValueError("Mechanical cache receipt digest differs from its exact source/input binding")
        validate_parent(stored.result, task, self.settings)
        return stored.result

    def save(self, task: ReplayTask, result: ParentReplay) -> None:
        """
        Append a complete parent receipt without replacing existing conflicting evidence.

        Args:
            task (ReplayTask): Exact original parent binding.
            result (ParentReplay): Fully completed mechanical study for that parent.

        Returns:
            None: Atomically publishes bounded canonical JSON or preserves an identical existing result.

        Raises:
            ValueError: If an existing receipt conflicts or the completed payload exceeds its budget.
        """
        path = self._path(task)
        validate_parent(result, task, self.settings)
        payload = _bytes(CachedParent(self.scope, hashlib.sha256(_bytes(result)).hexdigest(), result))
        if len(payload) > _MAX_PARENT_BYTES:
            raise ValueError("Mechanical parent result exceeds its four-MiB cache budget")
        if path.exists():
            if path.is_symlink() or path.read_bytes() != payload:
                raise ValueError("Mechanical cache already retains different evidence for this exact parent")
            return
        publish_bytes(payload, path)


def cache_inventory(root: Path, scope: str, *, prefix: str = "", offset: int = 0, limit: int = 10) -> dict[str, object]:
    """
    Query existing cache status with literal parent-prefix filtering and bounded output, without mutation.

    Args:
        root (Path): Existing ignored cache root.
        scope (str): Exact 64-hex mechanical namespace from a run receipt.
        prefix (str): Literal parent-identity prefix.
        offset (int): Nonnegative offset into sorted matching parent filenames.
        limit (int): One through 100 returned parent summaries.

    Returns:
        dict[str, object]: Counts and bounded non-sensitive summaries, without raw future arrays or cache refresh.

    Raises:
        ValueError: If namespace, paging, regular-file bounds or receipt hashes are invalid.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", scope) or offset < 0 or not 1 <= limit <= 100:
        raise ValueError("Use an exact mechanical scope and bounded nonnegative cache paging")
    directory = root / scope
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Requested mechanical cache scope is unavailable")
    paths = sorted(
        path for path in directory.iterdir() if path.name != "scope.json" and path.suffix == ".json" and path.stem.startswith(prefix)
    )
    result = []
    converter = record_converter()
    for path in paths[offset : offset + limit]:
        if path.is_symlink() or path.stat().st_size > _MAX_PARENT_BYTES:
            raise ValueError("Mechanical cache inventory found an unsupported parent file")
        item = converter.structure(json.loads(path.read_bytes()), CachedParent)
        if item.scope_sha256 != scope or hashlib.sha256(_bytes(item.result)).hexdigest() != item.result_sha256:
            raise ValueError("Mechanical cache inventory found a mismatched receipt digest")
        result.append({"parent_id": item.result.parent_id, "checkpoints": len(item.result.snapshots), "sha256": item.result_sha256})
    _LOGGER.info("Read %d/%d matching mechanical cache parent summaries", len(result), len(paths))
    return {"scope": scope, "matching_parents": len(paths), "offset": offset, "parents": result}
