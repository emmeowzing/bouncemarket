"""
Publish and verify bounded, independently readable SQLite tarball shards.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import sqlite3
import tarfile
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cattrs
from attrs import evolve, frozen

from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.storage import publish_bytes
from bouncemarket.trajectories.history_store import HistoryStore, encode_record
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.trajectories.serialization import record_converter

__all__ = ["ArchivePart", "ArchiveManifest", "pack_history", "pack_store", "read_history", "read_manifest"]

_LOGGER = logging.getLogger(__name__)
_GITHUB_LIMIT = 100 * 1024 * 1024


@frozen
class ArchivePart:
    """
    Bind one independent archive to its stored and expanded sizes.

    Attributes:
        name (str): Safe tar.gz basename within the manifest directory.
        sha256 (str): SHA-256 of the exact archive bytes.
        bytes (int): Compressed archive length.
        database_bytes (int): Exact expanded SQLite member length.
        records (int): Number of unique complete motion records.
        record_bytes (int): Aggregate expanded numerical JSON length.
    """

    name: str
    sha256: str
    bytes: int
    database_bytes: int
    records: int
    record_bytes: int


@frozen
class ArchiveManifest:
    """
    Retain complete-record inventory and honest source exhaustion.

    Attributes:
        parts (tuple[ArchivePart, ...]): Independently readable archive shards.
        records (int): Actual unique complete-drop count.
        requested_records (int): Original requested independent-drop count.
        source_exhausted (bool): Whether supplied public IDs were exhausted below that target.
        sqlite_version (str): Writer version; cross-version byte identity is not promised.
        version (int): Supported archive contract version, currently one.
    """

    parts: tuple[ArchivePart, ...]
    records: int
    requested_records: int
    source_exhausted: bool
    sqlite_version: str
    version: int = 1


def _shard(records: tuple[Trajectory, ...]) -> tuple[bytes, int]:
    """
    Build one deterministic archive for the current SQLite runtime.

    Args:
        records (tuple[Trajectory, ...]): Unique complete records in stable round order.

    Returns:
        tuple[bytes, int]: Complete gzip tarball and expanded database length.
    """
    with TemporaryDirectory(prefix="bouncemarket-shard-") as temporary:
        path = Path(temporary) / "trajectories.sqlite3"
        store = HistoryStore(path)
        try:
            for record in records:
                store.add(record)
        finally:
            store.close()
        database = path.read_bytes()
    stream = io.BytesIO()
    with gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            member = tarfile.TarInfo("trajectories.sqlite3")
            member.size = len(database)
            member.mode = 0o600
            archive.addfile(member, io.BytesIO(database))
    return stream.getvalue(), len(database)


def pack_history(
    records: tuple[Trajectory, ...],
    output: Path,
    *,
    requested_records: int,
    source_exhausted: bool = False,
    max_shard_bytes: int = _GITHUB_LIMIT,
) -> ArchiveManifest:
    """
    Pack complete records into new independently valid SQLite tarballs.

    Args:
        records (tuple[Trajectory, ...]): Unique complete drops, never frame-derived examples.
        output (Path): New exclusive archive directory beneath the caller-selected storage root.
        requested_records (int): Original positive independent-drop target.
        source_exhausted (bool): Explicit acquisition outcome, without inferring a global history maximum.
        max_shard_bytes (int): Positive compressed shard cap, at most GitHub's 100 MiB hard limit.

    Returns:
        ArchiveManifest: Published inventory with exact counts, lengths and digests.

    Raises:
        ValueError: If records conflict, bounds are invalid or one complete record cannot fit.
    """
    if not records or requested_records < len(records) or not 1 <= max_shard_bytes <= _GITHUB_LIMIT:
        raise ValueError("Use nonempty complete records, a sufficient requested count and a shard cap at most 100 MiB")
    if len({record.round_id for record in records}) != len(records) or len({motion_fingerprint(record) for record in records}) != len(
        records
    ):
        raise ValueError("Archive inputs must have unique independent motion and round identities")
    output.mkdir(parents=True, exist_ok=False)
    ordered = tuple(sorted(records, key=lambda record: record.round_id))
    # Bound expanded working sets as well as compressed file sizes.
    batches: list[tuple[Trajectory, ...]] = []
    start = 0
    size = 0
    for index, record in enumerate(ordered):
        length = len(encode_record(record))
        if size + length > 32 * 1024 * 1024 and index > start:
            batches.append(ordered[start:index])
            start, size = index, 0
        size += length
    batches.append(ordered[start:])
    parts: list[ArchivePart] = []
    while batches:
        batch = batches.pop(0)
        payload, expanded = _shard(batch)
        if len(payload) > max_shard_bytes:
            if len(batch) == 1:
                raise ValueError("One complete record cannot fit the selected shard cap")
            middle = len(batch) // 2
            batches[0:0] = [batch[:middle], batch[middle:]]
            continue
        name = f"history-{len(parts) + 1:04d}.tar.gz"
        digest = publish_bytes(payload, output / name)
        parts.append(ArchivePart(name, digest, len(payload), expanded, len(batch), sum(len(encode_record(record)) for record in batch)))
        _LOGGER.info("Published history shard %d: %d complete drops, %d bytes", len(parts), len(batch), len(payload))
    manifest = ArchiveManifest(tuple(parts), len(records), requested_records, source_exhausted, sqlite3.sqlite_version)
    publish_bytes((json.dumps(cattrs.unstructure(manifest), indent=2) + "\n").encode(), output / "manifest.json")
    return manifest


def pack_store(store: HistoryStore, output: Path, *, requested_records: int, max_shard_bytes: int = _GITHUB_LIMIT) -> ArchiveManifest:
    """
    Publish a large cache through bounded pages rather than retaining every trajectory in memory.

    Args:
        store (HistoryStore): Caller-owned validated complete-drop cache.
        output (Path): New exclusive archive directory.
        requested_records (int): Positive independent-drop target to retain at most.
        max_shard_bytes (int): Positive compressed shard cap at most 100 MiB.

    Returns:
        ArchiveManifest: Complete actual inventory, including honest target shortfall.

    Raises:
        ValueError: If the target, shard cap or available inventory is invalid.
    """
    count, _ = store.inventory()
    target = min(count, requested_records)
    if target < 1 or not 1 <= max_shard_bytes <= _GITHUB_LIMIT:
        raise ValueError("Packing requires complete cached drops and a positive shard cap at most 100 MiB")
    output.mkdir(parents=True, exist_ok=False)
    parts: list[ArchivePart] = []
    for offset in range(0, target, 1000):
        records = tuple(store.records(limit=min(1000, target - offset), offset=offset))
        with TemporaryDirectory(prefix="bouncemarket-pack-page-") as temporary:
            root = Path(temporary) / "archive"
            manifest = pack_history(records, root, requested_records=len(records), max_shard_bytes=max_shard_bytes)
            for part in manifest.parts:
                name = f"history-{len(parts) + 1:04d}.tar.gz"
                publish_bytes((root / part.name).read_bytes(), output / name)
                parts.append(evolve(part, name=name))
    result = ArchiveManifest(tuple(parts), target, requested_records, target < requested_records, sqlite3.sqlite_version)
    publish_bytes((json.dumps(cattrs.unstructure(result), indent=2) + "\n").encode(), output / "manifest.json")
    return result


def read_manifest(path: Path) -> ArchiveManifest:
    """
    Validate a closed bounded manifest before opening any shard.

    Args:
        path (Path): Existing manifest.json file.

    Returns:
        ArchiveManifest: Validated paths, counts and allocation bounds.

    Raises:
        ValueError: If the manifest is malformed or declares unsafe or inconsistent parts.
    """
    with path.open("rb") as stream:
        payload = stream.read(1024 * 1024 + 1)
    try:
        manifest = record_converter().structure(json.loads(payload), ArchiveManifest)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid history archive manifest") from error
    if (
        len(payload) > 1024 * 1024
        or manifest.version != 1
        or not 1 <= len(manifest.parts) <= 10000
        or len({part.name for part in manifest.parts}) != len(manifest.parts)
        or manifest.records != sum(part.records for part in manifest.parts)
        or not 1 <= manifest.records <= manifest.requested_records <= 2**31 - 1
        or any(
            Path(part.name).name != part.name
            or not part.name.endswith(".tar.gz")
            or len(part.sha256) != 64
            or any(character not in "0123456789abcdef" for character in part.sha256)
            or not 1 <= part.bytes <= _GITHUB_LIMIT
            or not 1 <= part.database_bytes <= 64 * 1024 * 1024
            or not 1 <= part.records <= 100000
            or not part.records <= part.record_bytes <= part.records * 8 * 1024 * 1024
            for part in manifest.parts
        )
    ):
        raise ValueError("Invalid history archive paths, sizes, counts or version")
    return manifest


def read_history(path: Path, *, max_bytes: int = 256 * 1024 * 1024) -> tuple[Trajectory, ...]:
    """
    Verify bounded archives without extracting untrusted paths.

    Args:
        path (Path): Existing manifest.json or its owning directory.
        max_bytes (int): Positive aggregate expanded-database budget.

    Returns:
        tuple[Trajectory, ...]: Validated complete drops with unique motion and identity.

    Raises:
        ValueError: If a digest, member, schema, count, record or allocation bound is invalid.
    """
    manifest_path = path / "manifest.json" if path.is_dir() else path
    manifest = read_manifest(manifest_path)
    if max_bytes < 1 or sum(part.database_bytes + part.record_bytes for part in manifest.parts) > max_bytes:
        raise ValueError("History archives exceed the positive expanded-database byte budget")
    records: list[Trajectory] = []
    try:
        for part in manifest.parts:
            source = manifest_path.parent / part.name
            if source.is_symlink() or source.stat().st_size != part.bytes:
                raise ValueError("History archive file type or length mismatch")
            with source.open("rb") as compressed:
                payload = compressed.read(part.bytes + 1)
            if len(payload) != part.bytes or hashlib.sha256(payload).hexdigest() != part.sha256:
                raise ValueError("History archive SHA-256 mismatch")
            # Bound decompression before tarfile can interpret long-name or extended headers.
            decoder = zlib.decompressobj(wbits=31)
            expanded_tar = decoder.decompress(payload, part.database_bytes + 20481)
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail or len(expanded_tar) > part.database_bytes + 20480:
                raise ValueError("History archive exceeds its expanded container bound")
            with tarfile.open(fileobj=io.BytesIO(expanded_tar), mode="r:") as archive:
                member = archive.next()
                if member is None or member.name != "trajectories.sqlite3" or not member.isfile() or member.size != part.database_bytes:
                    raise ValueError("History archive must contain one bounded regular SQLite member")
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError("History database member is missing")
                database = stream.read(part.database_bytes + 1)
                if len(database) != part.database_bytes or archive.next() is not None:
                    raise ValueError("History database length or archive member count mismatch")
            with TemporaryDirectory(prefix="bouncemarket-read-") as temporary:
                target = Path(temporary) / "history.sqlite3"
                target.write_bytes(database)
                store = HistoryStore(target, readonly=True)
                try:
                    count, expanded = store.inventory()
                    if count != part.records or expanded != part.record_bytes:
                        raise ValueError("History database count or expanded-record budget mismatch")
                    loaded = tuple(store.records(limit=100000))
                finally:
                    store.close()
            if len(loaded) != part.records or expanded != part.record_bytes:
                raise ValueError("History archive record count mismatch")
            records.extend(loaded)
    except (sqlite3.DatabaseError, tarfile.TarError, zlib.error, EOFError) as error:
        raise ValueError("Invalid history archive database or compression") from error
    if len({record.round_id for record in records}) != len(records) or len({motion_fingerprint(record) for record in records}) != len(
        records
    ):
        raise ValueError("History archive contains duplicate identities or independent motion")
    _LOGGER.info("Verified history archives: %d unique complete drops", len(records))
    return tuple(records)
