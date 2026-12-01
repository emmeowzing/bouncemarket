"""
Retain cumulative online exclusions once, with immutable prefix bindings on each saved checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import cattrs
from attrs import field, frozen

from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.learning.limits import (
    MAX_COHORT_BYTES,
    MAX_LINEAGE_BYTES,
    MAX_LINEAGE_ENTRIES,
    MAX_TRAINING_ROUNDS,
    MAX_VALIDATION_ROUNDS,
)
from bouncemarket.storage import publish_bytes
from bouncemarket.trajectories.serialization import load_trajectory, record_converter

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = [
    "LineageEntry",
    "LineageReference",
    "LineageSnapshot",
    "RoundInput",
    "OnlineCheckpoint",
    "LineageJournal",
    "read_lineage",
    "checkpoint_metadata",
    "checkpoint_rounds",
    "entry_from_round",
]

_LINEAGE_FILE: Literal["training-lineage.jsonl"] = "training-lineage.jsonl"
_DIGEST = re.compile(r"[0-9a-f]{64}")


@frozen
class LineageEntry:
    """
    Bind one independently admitted labeled motion without retaining its full trajectory in memory.

    Attributes:
        round_id (str): Original public capture identity.
        motion_sha256 (str): Canonical numeric-motion digest.
        outcome (Literal["left", "right"]): Independently observed settlement, retained for lifetime conflict checks.
    """

    round_id: str
    motion_sha256: str
    outcome: Literal["left", "right"]

    def __attrs_post_init__(self) -> None:
        """
        Reject unsupported identifiers and unobserved labels before journal admission.

        Returns:
            None: Validates the immutable entry.

        Raises:
            ValueError: If identity, digest or outcome is invalid.
        """
        if (
            type(self.round_id) is not str
            or not 1 <= len(self.round_id) <= 256
            or any(ord(character) < 32 for character in self.round_id)
            or not _DIGEST.fullmatch(self.motion_sha256)
            or self.outcome not in {"left", "right"}
        ):
            raise ValueError("Online lineage requires a bounded public identity, motion digest and observed outcome")


@frozen
class LineageReference:
    """
    Freeze an exact append-only prefix for one model's conservative training exclusions.

    Attributes:
        count (int): Number of admitted independent motions in this prefix.
        bytes (int): Exact complete JSONL prefix length.
        sha256 (str): Digest of those prefix bytes, independent of later appends.
        file (Literal["training-lineage.jsonl"]): Fixed sibling filename; arbitrary paths are unsupported.
    """

    count: int
    bytes: int
    sha256: str
    file: Literal["training-lineage.jsonl"] = _LINEAGE_FILE

    def __attrs_post_init__(self) -> None:
        """
        Bound reads and reject references that could escape the checkpoint directory.

        Returns:
            None: Validates count, byte budget, digest and fixed filename.

        Raises:
            ValueError: If the reference is malformed or outside its finite resource domain.
        """
        if (
            type(self.count) is not int
            or not 4 <= self.count <= MAX_LINEAGE_ENTRIES
            or type(self.bytes) is not int
            or not 1 <= self.bytes <= MAX_LINEAGE_BYTES
            or not _DIGEST.fullmatch(self.sha256)
            or self.file != _LINEAGE_FILE
        ):
            raise ValueError("Invalid bounded online-lineage prefix reference")


@frozen
class LineageSnapshot:
    """
    Own immutable parsed entries already verified by a reader or their sole journal writer.

    Attributes:
        reference (LineageReference): Exact source prefix checked at the I/O boundary.
        entries (tuple[LineageEntry, ...]): Immutable independent admissions in append order.
        identities (tuple[str, ...]): Cached identities for existing overlap consumers.
        fingerprints (tuple[str, ...]): Cached canonical motion bindings in the same order.
    """

    reference: LineageReference
    entries: tuple[LineageEntry, ...]
    identities: tuple[str, ...] = field(init=False)
    fingerprints: tuple[str, ...] = field(init=False)
    _by_id: MappingProxyType[str, LineageEntry] = field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        """
        Validate the parsed domain and cache immutable identity lookups.

        Returns:
            None: Retains separate source-integrity and structural-validation responsibilities.

        Raises:
            ValueError: If count, identity or numeric-motion uniqueness differs from the declared prefix.
        """
        identities = tuple(entry.round_id for entry in self.entries)
        fingerprints = tuple(entry.motion_sha256 for entry in self.entries)
        if (
            len(self.entries) != self.reference.count
            or len(set(identities)) != len(identities)
            or len(set(fingerprints)) != len(fingerprints)
        ):
            raise ValueError("Online lineage requires unique identities and motion in its exact declared prefix")
        object.__setattr__(self, "identities", identities)
        object.__setattr__(self, "fingerprints", fingerprints)
        object.__setattr__(self, "_by_id", MappingProxyType({entry.round_id: entry for entry in self.entries}))

    def entry(self, round_id: str) -> LineageEntry | None:
        """
        Query one frozen admission without consulting later journal appends.

        Args:
            round_id (str): Public capture identity to find.

        Returns:
            LineageEntry | None: Original immutable admission, or None outside this model's prefix.
        """
        return self._by_id.get(round_id)


@frozen
class RoundInput:
    """
    Retain the exact fitting-cohort location needed to restart an online checkpoint.

    Attributes:
        round_id (str): Original trajectory identity.
        file (str): Owned sibling round JSON basename, copied unchanged when restarting.
    """

    round_id: str
    file: str

    def __attrs_post_init__(self) -> None:
        """
        Keep restart inputs inside the selected learning directory.

        Returns:
            None: Validates a bounded identity and regular round filename.

        Raises:
            ValueError: If the input names an unsupported identity or path.
        """
        if not 1 <= len(self.round_id) <= 256 or not re.fullmatch(r"round-[A-Za-z0-9_-]{1,100}\.json", self.file):
            raise ValueError("Online checkpoint inputs must name owned sibling round JSON files")


@frozen
class OnlineCheckpoint:
    """
    Make an adopted weight file restartable with its frozen validation and original anchors.

    Attributes:
        anchors (tuple[str, ...]): Original examples that stay pinned across rolling windows and restarts.
        training (tuple[RoundInput, ...]): Current bounded fitting cohort in its actual optimizer order.
        validation (tuple[RoundInput, ...]): Original fixed validation cohort, excluded from every admission.
        lineage (LineageReference): Conservative cumulative admissions through this fit's immutable snapshot.
        parent_sha256 (str): Exact immutable weight artifact used for warm initialization.
    """

    anchors: tuple[str, ...]
    training: tuple[RoundInput, ...]
    validation: tuple[RoundInput, ...]
    lineage: LineageReference
    parent_sha256: str

    def __attrs_post_init__(self) -> None:
        """
        Preserve disjoint bounded cohorts and the original anchor order.

        Returns:
            None: Validates the portable restart contract.

        Raises:
            ValueError: If cohort membership, filenames, anchors or parent binding is invalid.
        """
        inputs = (*self.training, *self.validation)
        if (
            not 4 <= len(self.training) <= MAX_TRAINING_ROUNDS
            or not 1 <= len(self.validation) <= MAX_VALIDATION_ROUNDS
            or not 4 <= len(self.anchors) <= len(self.training)
            or tuple(item.round_id for item in self.training[: len(self.anchors)]) != self.anchors
            or len({item.round_id for item in inputs}) != len(inputs)
            or len({item.file for item in inputs}) != len(inputs)
            or not _DIGEST.fullmatch(self.parent_sha256)
        ):
            raise ValueError("Online checkpoint requires disjoint fitting/validation inputs and pinned original anchors")


def _text(value: object, target: type[str]) -> str:
    """
    Preserve actual string types at the local checkpoint boundary.

    Args:
        value (object): JSON scalar to validate.
        target (type[str]): Converter target, retained for its structured hook contract.

    Returns:
        str: Original string without scalar coercion.

    Raises:
        ValueError: If the value is not a JSON string.
    """
    if type(value) is not str:
        raise ValueError("Expected a checkpoint string")
    return value


def _converter() -> cattrs.Converter:
    """
    Compose closed attrs records with the existing strict numerical converter.

    Returns:
        cattrs.Converter: Fresh strict converter without source reads or writes.
    """
    converter = record_converter()
    converter.register_structure_hook(str, _text)
    return converter


def checkpoint_metadata(value: object) -> OnlineCheckpoint:
    """
    Restore one closed checkpoint contract without reading its companion files.

    Args:
        value (object): Parsed online checkpoint metadata.

    Returns:
        OnlineCheckpoint: Structurally validated restart inputs.

    Raises:
        ValueError: If JSON types, fields or cohort invariants are invalid.
    """
    try:
        return _converter().structure(value, OnlineCheckpoint)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid online checkpoint metadata") from error


def entry_from_round(trajectory: Trajectory) -> LineageEntry:
    """
    Project one complete observed settlement into compact admission provenance.

    Args:
        trajectory (Trajectory): Caller-owned immutable complete public motion and result.

    Returns:
        LineageEntry: Identity, numeric motion and observed label without a full trajectory copy.

    Raises:
        ValueError: If motion or settlement is incomplete.
    """
    outcome = trajectory.outcome
    if not trajectory.complete or not trajectory.result_added or outcome is None:
        raise ValueError("Online lineage requires complete independently settled motion")
    return LineageEntry(trajectory.round_id, motion_fingerprint(trajectory), outcome)


def checkpoint_rounds(directory: Path, checkpoint: OnlineCheckpoint) -> dict[str, Trajectory]:
    """
    Read only the saved fitting and validation inputs needed for a restart.

    Args:
        directory (Path): Selected checkpoint's owning learning directory.
        checkpoint (OnlineCheckpoint): Closed bounded sibling-file contract.

    Returns:
        dict[str, Trajectory]: Valid complete inputs keyed by their exact declared identity.

    Raises:
        ValueError: If an input is missing, unowned, oversized or differs from its declared identity.
    """
    inputs = (*checkpoint.training, *checkpoint.validation)
    paths = tuple(directory / item.file for item in inputs)
    if any(path.is_symlink() or not path.is_file() for path in paths) or sum(path.stat().st_size for path in paths) > MAX_COHORT_BYTES:
        raise ValueError("Online restart requires its regular bounded fitting and validation input files")
    records: dict[str, Trajectory] = {}
    for binding, path in zip(inputs, paths, strict=True):
        trajectory = load_trajectory(path)
        if trajectory.round_id != binding.round_id or not trajectory.complete or not trajectory.result_added or trajectory.outcome is None:
            raise ValueError("Online restart input differs from its declared complete settlement")
        records[binding.round_id] = trajectory
    return records


def read_lineage(directory: Path, reference: LineageReference) -> LineageSnapshot:
    """
    Verify a model's exact historical prefix while allowing later append-only admissions.

    Args:
        directory (Path): Selected model's owning directory.
        reference (LineageReference): Explicit bounded prefix and digest.

    Returns:
        LineageSnapshot: Verified independent admissions, never including bytes after the requested prefix.

    Raises:
        ValueError: If the sibling file, checksum, line boundaries or typed entries are invalid.
    """
    path = directory / reference.file
    if path.is_symlink() or not path.is_file() or path.stat().st_size < reference.bytes:
        raise ValueError("Online checkpoint requires its regular sibling training-lineage file")
    with path.open("rb") as stream:
        data = stream.read(reference.bytes)
    if len(data) != reference.bytes or not data.endswith(b"\n") or hashlib.sha256(data).hexdigest() != reference.sha256:
        raise ValueError("Online training-lineage prefix changed or was truncated")
    try:
        converter = _converter()
        decoded = []
        for line in data.splitlines():
            if not 1 <= len(line) <= 4096:
                raise ValueError("Online lineage entries exceed their individual byte budget")
            decoded.append(converter.structure(json.loads(line), LineageEntry))
        entries = tuple(decoded)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed online training-lineage entries") from error
    return LineageSnapshot(reference, entries)


class LineageJournal:
    """
    Own one append-only admission journal and its incrementally hashed prefix references.
    """

    def __init__(self, path: Path, entries: tuple[LineageEntry, ...], *, previous: tuple[Path, LineageSnapshot] | None = None) -> None:
        """
        Create an exclusive journal or copy an already verified model prefix into a new session.

        Args:
            path (Path): New owned training-lineage.jsonl destination.
            entries (tuple[LineageEntry, ...]): Initial admissions, or the exact verified previous entries.
            previous (tuple[Path, LineageSnapshot] | None): Previous owning directory and verified immutable prefix.

        Raises:
            ValueError: If the initial source changes, violates bounds or differs from its verified prefix.
        """
        if path.name != _LINEAGE_FILE:
            raise ValueError("Use the fixed owned training-lineage filename")
        if previous is None:
            data = b"".join(self._encode(entry) for entry in entries)
            reference = LineageReference(len(entries), len(data), hashlib.sha256(data).hexdigest())
        else:
            directory, snapshot = previous
            reference = snapshot.reference
            if entries != snapshot.entries:
                raise ValueError("Restart lineage entries differ from their verified source")
            source = directory / reference.file
            if source.is_symlink() or not source.is_file():
                raise ValueError("Restart lineage requires its regular owned source")
            with source.open("rb") as stream:
                data = stream.read(reference.bytes)
            if len(data) != reference.bytes or hashlib.sha256(data).hexdigest() != reference.sha256:
                raise ValueError("Restart lineage changed during its owned copy")
        snapshot = LineageSnapshot(reference, entries)
        publish_bytes(data, path)
        self.path = path
        self._entries = list(snapshot.entries)
        self._by_id = dict(snapshot._by_id)
        self._motions = set(snapshot.fingerprints)
        self._hash = hashlib.sha256(data)
        self._bytes = len(data)
        self._references = {reference.count: reference}

    @staticmethod
    def _encode(entry: LineageEntry) -> bytes:
        """
        Encode one finite canonical append record.

        Args:
            entry (LineageEntry): Immutable validated admission.

        Returns:
            bytes: Deterministic complete UTF-8 JSONL record.
        """
        return (json.dumps(cattrs.unstructure(entry), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()

    def append(self, entry: LineageEntry) -> None:
        """
        Durably append a unique admission before publishing a reference that includes it.

        Args:
            entry (LineageEntry): New independently settled motion.

        Returns:
            None: Exact retries are idempotent; earlier prefix bytes and references remain unchanged.

        Raises:
            ValueError: If identity, motion, source ownership or finite storage bounds conflict.
        """
        previous = self._by_id.get(entry.round_id)
        if previous == entry:
            return
        data = self._encode(entry)
        if (
            previous is not None
            or entry.motion_sha256 in self._motions
            or len(self._entries) >= MAX_LINEAGE_ENTRIES
            or self._bytes + len(data) > MAX_LINEAGE_BYTES
            or self.path.is_symlink()
            or self.path.stat().st_size != self._bytes
        ):
            raise ValueError("Online admission conflicts with its lineage or exceeds its finite storage budget")
        with self.path.open("ab") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        self._hash.update(data)
        self._bytes += len(data)
        self._entries.append(entry)
        self._by_id[entry.round_id] = entry
        self._motions.add(entry.motion_sha256)

    def reference(self) -> LineageReference:
        """
        Freeze the current durably published prefix for a worker or checkpoint.

        Returns:
            LineageReference: Exact immutable prefix binding, retained for later in-memory validation.
        """
        reference = LineageReference(len(self._entries), self._bytes, self._hash.hexdigest())
        self._references[reference.count] = reference
        return reference

    def snapshot(self, reference: LineageReference | None = None) -> LineageSnapshot:
        """
        Resolve a writer-issued prefix without reparsing the growing file on a live frame callback.

        Args:
            reference (LineageReference | None): Previously issued binding; None freezes the current journal.

        Returns:
            LineageSnapshot: Immutable prefix entries and cached overlap identities.

        Raises:
            ValueError: If the requested prefix was not issued by this journal owner.
        """
        selected = reference if reference is not None else self.reference()
        if self._references.get(selected.count) != selected:
            raise ValueError("Online checkpoint requests an unowned lineage prefix")
        return LineageSnapshot(selected, tuple(self._entries[: selected.count]))
