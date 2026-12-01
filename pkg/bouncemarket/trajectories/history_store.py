"""
Own lossless SQLite caching and whole-drop motion deduplication.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import zlib
from contextlib import closing
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["HistoryStore", "decode_record", "encode_record"]

_LOGGER = logging.getLogger(__name__)
_MAX_RECORD = 8 * 1024 * 1024


@cache
def _queries() -> dict[str, str]:
    """
    Load maintained SQL resources independently of caller inputs.

    Returns:
        dict[str, str]: Named statements with documented parameter and effect contracts.
    """
    source = files("bouncemarket.trajectories").joinpath("history_queries.sql").read_text()
    return {section.split("\n", 1)[0].strip(): section.split("\n", 1)[1] for section in source.split("-- query: ")[1:]}


def encode_record(trajectory: Trajectory) -> bytes:
    """
    Encode a validated record without reducing coordinate precision.

    Args:
        trajectory (Trajectory): Complete independent motion with a settled label.

    Returns:
        bytes: Canonical numerical JSON, without account or trade metadata.

    Raises:
        ValueError: If the record is incomplete or exceeds eight MiB.
    """
    payload = json.dumps(cattrs.unstructure(trajectory), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if not trajectory.complete or len(payload) > _MAX_RECORD:
        raise ValueError("History storage requires complete records within eight MiB")
    return payload


def decode_record(payload: bytes, *, expected_bytes: int) -> Trajectory:
    """
    Validate a bounded stored trajectory before admitting it to learning.

    Malformed, incomplete or oversized records propagate ValueError from the strict decoder.

    Args:
        payload (bytes): Zlib-compressed numerical trajectory JSON.
        expected_bytes (int): Recorded expanded length, at most eight MiB.

    Returns:
        Trajectory: Strictly validated complete record.

    """
    return _decode_record(payload, expected_bytes=expected_bytes, converter=record_converter())


def _decode_record(payload: bytes, *, expected_bytes: int, converter: cattrs.Converter) -> Trajectory:
    """
    Decode through the owning reader's strict converter without recompiling it per record.

    Args:
        payload (bytes): Compressed numerical trajectory JSON.
        expected_bytes (int): Recorded bounded expanded length.
        converter (cattrs.Converter): Reader-owned strict record converter, never shared across SQLite connections.

    Returns:
        Trajectory: Validated complete record with its original numerical precision.

    Raises:
        ValueError: If compression, JSON, numerical or completion evidence is invalid.
    """
    if len(payload) > _MAX_RECORD or not 1 <= expected_bytes <= _MAX_RECORD:
        raise ValueError("History record exceeds eight MiB")
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(payload, _MAX_RECORD + 1)
        if len(raw) != expected_bytes or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("History record compression or expanded length mismatch")
        record = converter.structure(json.loads(raw), Trajectory)
    except (ValueError, TypeError, zlib.error, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid history trajectory") from error
    if not record.complete:
        raise ValueError("History records must be complete")
    return record


class HistoryStore:
    """
    Own one SQLite connection with bounded waits and explicit read-only access.
    """

    def __init__(self, path: Path, *, readonly: bool = False) -> None:
        """
        Open a cache or existing archive database without implicit network work.

        Args:
            path (Path): Existing database or new cache location.
            readonly (bool): Refuse creation and all writes when true.

        Raises:
            ValueError: If an existing database has an unsupported schema.
        """
        if not readonly:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro" if readonly else path, uri=readonly, timeout=5)
        initialized = False
        try:
            self._converter = record_converter()
            self.connection.execute("PRAGMA trusted_schema = OFF")
            version = self.connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and not readonly:
                self.connection.executescript(files("bouncemarket.trajectories").joinpath("history_schema.sql").read_text())
            elif version != 1:
                raise ValueError("Unsupported history database version")
            # Reject views, triggers and altered table definitions before reading an untrusted archive.
            with closing(sqlite3.connect(":memory:")) as expected:
                expected.executescript(files("bouncemarket.trajectories").joinpath("history_schema.sql").read_text())
                if self.connection.execute(_queries()["objects"]).fetchall() != expected.execute(_queries()["objects"]).fetchall():
                    raise ValueError("History database schema does not match the reviewed contract")
            self.readonly = readonly
            initialized = True
        except sqlite3.DatabaseError as error:
            raise ValueError("Invalid history database format or schema") from error
        finally:
            if not initialized:
                self.connection.close()

    def close(self) -> None:
        """
        Close the owned connection without changing persisted records.

        Returns:
            None: Releases database resources.
        """
        self.connection.close()

    def bind_scope(self, scope: str) -> None:
        """
        Bind a writable cache to one non-sensitive source/settings identity.

        Args:
            scope (str): Bounded source/settings digest, never an endpoint or credential.

        Returns:
            None: Persists an initial empty-cache owner or confirms an existing matching owner.

        Raises:
            ValueError: If the scope, existing ownership or cache mode is incompatible.
        """
        if self.readonly or not 1 <= len(scope) <= 256:
            raise ValueError("Cache scope requires a bounded identity and writable cache")
        if self.connection.in_transaction:
            raise ValueError("Finish the existing cache transaction before binding its scope")
        with self.connection:
            self.connection.execute(_queries()["begin"])
            prior = self.connection.execute(_queries()["scope"]).fetchone()
            if prior is not None and prior[0] != scope or prior is None and self.inventory()[0] != 0:
                raise ValueError("Existing cache belongs to different source/settings or has no verifiable owner; select a new cache")
            if prior is None:
                self.connection.execute(_queries()["bind_scope"], (scope,))

    def contains(self, alias: str) -> bool:
        """
        Look up an exact cached identity without refreshing the source.

        Args:
            alias (str): Known card or round identity.

        Returns:
            bool: Whether a validated complete record has this alias.
        """
        return self.connection.execute(_queries()["contains"], (alias,)).fetchone() is not None

    def inventory(self, *, prefix: str = "") -> tuple[int, int]:
        """
        Count retained independent drops and their uncompressed numerical bytes.

        Args:
            prefix (str): Literal round-identity prefix; empty selects the complete inventory.

        Returns:
            tuple[int, int]: Record count and aggregate payload length, without decoding all records.
        """
        count, size = self.connection.execute(_queries()["inventory"], (len(prefix), prefix)).fetchone()
        return int(count), int(size)

    def add(self, trajectory: Trajectory, *, alias: str | None = None) -> bool:
        """
        Atomically retain one complete drop, rejecting identity or label conflicts.

        Args:
            trajectory (Trajectory): Validated motion and outcome.
            alias (str | None): Known public card identity, or the round identity by default.

        Returns:
            bool: True for new independent motion; false for another matching alias.

        Raises:
            ValueError: If a prior identity has different motion or matching motion has another outcome.
        """
        if self.readonly:
            raise ValueError("History database is read-only")
        if self.connection.in_transaction:
            raise ValueError("Finish the existing cache transaction before adding a record")
        payload = encode_record(trajectory)
        fingerprint = motion_fingerprint(trajectory)
        key = alias if alias is not None else trajectory.round_id
        with self.connection:
            self.connection.execute(_queries()["begin"])
            prior = self.connection.execute(_queries()["alias"], (key,)).fetchone()
            named = self.connection.execute(_queries()["named"], (trajectory.round_id,)).fetchone()
            existing = self.connection.execute(_queries()["outcome"], (fingerprint,)).fetchone()
            if (
                (prior is not None and prior[0] != fingerprint)
                or (named is not None and named[0] != fingerprint)
                or (existing is not None and existing[0] != trajectory.outcome)
            ):
                raise ValueError("History identity, motion or settlement conflicts with cached evidence")
            self.connection.execute(
                _queries()["insert_record"],
                (fingerprint, trajectory.round_id, trajectory.outcome, len(payload), zlib.compress(payload, 9)),
            )
            self.connection.execute(_queries()["insert_alias"], (key, fingerprint))
        _LOGGER.debug("Cached complete history record; new_motion=%s", existing is None)
        return existing is None

    def records(self, *, limit: int = 10000, offset: int = 0, prefix: str = "") -> Iterator[Trajectory]:
        """
        Query a stable bounded page without source refresh or cache mutation.

        Args:
            limit (int): Maximum returned complete records, from one through 100000.
            offset (int): Nonnegative number of matching records to skip.
            prefix (str): Literal round-identity prefix, without wildcard interpretation.

        Yields:
            Trajectory: Validated complete record in stable round-identity order.

        Raises:
            ValueError: If pagination or retained integrity is invalid.
        """
        if not 1 <= limit <= 100000 or offset < 0:
            raise ValueError("Use a history limit of 1-100000 and nonnegative offset")
        rows = self.connection.execute(
            _queries()["records"],
            (len(prefix), prefix, limit, offset),
        )
        for fingerprint, identity, outcome, expanded, payload in rows:
            record = _decode_record(payload, expected_bytes=expanded, converter=self._converter)
            if motion_fingerprint(record) != fingerprint or record.round_id != identity or record.outcome != outcome:
                raise ValueError("History motion digest, identity or settlement mismatch")
            yield record
