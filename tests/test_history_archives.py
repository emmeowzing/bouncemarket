"""
Verify complete-drop caching, deterministic sharding and bounded untrusted archive reads.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import cattrs
import pytest
from attrs import evolve
from bouncemarket.learning.datasets import combine_datasets, dataset_rounds
from bouncemarket.trajectories.history_archives import pack_history, pack_store, read_history, read_manifest
from bouncemarket.trajectories.history_store import HistoryStore, decode_record
from bouncemarket.trajectories.serialization import record_converter

from tests.support import analytic_round


def test_cache_deduplicates_motion_and_preserves_conflicting_evidence(tmp_path: Path) -> None:
    """
    Retain one physical example despite aliases and reject conflicting identities or labels.

    Args:
        tmp_path (Path): Exclusive synthetic cache destination.

    Returns:
        None: Resume, literal-prefix pagination and read-only access preserve complete evidence.
    """
    path = tmp_path / "cache.sqlite3"
    first = analytic_round("cache-001")
    store = HistoryStore(path)
    try:
        assert store.add(first, alias="public-one")
        assert not store.add(evolve(first, round_id="another-card"), alias="public-two")
        assert store.contains("public-two") and store.inventory()[0] == 1
        with pytest.raises(ValueError, match="conflicts"):
            store.add(evolve(first, outcome="right"), alias="conflicting-label")
        with pytest.raises(ValueError, match="conflicts"):
            store.add(analytic_round("cache-001", x=60))
        assert store.add(analytic_round("cache-002", x=60))
        assert tuple(store.records(limit=1, offset=1, prefix="cache-"))[0].round_id == "cache-002"
        assert tuple(store.records(prefix="cache_%")) == ()
        with pytest.raises(ValueError, match="limit"):
            tuple(store.records(limit=0))
        assert tuple(store.records())[0] == first
    finally:
        store.close()
    readonly = HistoryStore(path, readonly=True)
    try:
        with pytest.raises(ValueError, match="read-only"):
            readonly.add(first)
    finally:
        readonly.close()
    with pytest.raises(ValueError, match="Invalid history"):
        decode_record(gzip.compress(b"x" * 100), expected_bytes=1)
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE VIEW unexpected AS SELECT * FROM trajectories")
    with pytest.raises(ValueError, match="schema"):
        HistoryStore(path, readonly=True)
    malformed = tmp_path / "malformed.sqlite3"
    malformed.write_bytes(b"not a SQLite database")
    with pytest.raises(ValueError, match="format"):
        HistoryStore(malformed, readonly=True)


def test_tarball_shards_are_independent_deterministic_and_budgeted(tmp_path: Path) -> None:
    """
    Round-trip all numerical evidence through independently valid archives and reject tampering.

    Args:
        tmp_path (Path): New synthetic stores and archive roots.

    Returns:
        None: Exact rows, stable bytes, partial targets and decompression/digest guards remain explicit.
    """
    rounds = tuple(analytic_round(f"archive-{index:03d}", x=20 + index, noise=0.01) for index in range(16))
    first = pack_history(rounds, tmp_path / "first", requested_records=10000, source_exhausted=True, max_shard_bytes=8000)
    second = pack_history(
        tuple(reversed(rounds)), tmp_path / "second", requested_records=10000, source_exhausted=True, max_shard_bytes=8000
    )
    assert first == second and first.source_exhausted and first.records == 16
    assert len(first.parts) > 1 and all(part.bytes <= 8000 for part in first.parts)
    assert read_history(tmp_path / "first") == rounds
    assert dataset_rounds(tmp_path / "first") == rounds
    assert combine_datasets((tmp_path / "first", tmp_path / "second")) == rounds
    with pytest.raises(ValueError, match="budget"):
        read_history(tmp_path / "first", max_bytes=1)
    with pytest.raises(ValueError, match="unique"):
        pack_history((rounds[0], rounds[0]), tmp_path / "duplicates", requested_records=2)
    with pytest.raises(ValueError, match="shard cap"):
        pack_history(rounds, tmp_path / "bad-cap", requested_records=16, max_shard_bytes=100 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="cannot fit"):
        pack_history(rounds[:1], tmp_path / "too-small", requested_records=1, max_shard_bytes=1)
    store = HistoryStore(tmp_path / "page.sqlite3")
    try:
        for record in rounds:
            store.add(record)
        paged = pack_store(store, tmp_path / "paged", requested_records=16)
        assert paged.records == 16 and read_history(tmp_path / "paged") == rounds
    finally:
        store.close()
    manifest_path = tmp_path / "first/manifest.json"
    payload = json.loads(manifest_path.read_text())
    payload["parts"][0]["name"] = "../escape.tar.gz"
    manifest_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="paths"):
        read_manifest(manifest_path)
    manifest_path.write_text(json.dumps(cattrs.unstructure(first)))
    shard = tmp_path / "first" / first.parts[0].name
    original = shard.read_bytes()
    shard.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        read_history(manifest_path)
    bomb = gzip.compress(b"x" * 1000000)
    shard.write_bytes(bomb)
    part = evolve(first.parts[0], bytes=len(bomb), sha256=hashlib.sha256(bomb).hexdigest(), database_bytes=1)
    manifest_path.write_text(json.dumps(cattrs.unstructure(evolve(first, parts=(part, *first.parts[1:])))))
    with pytest.raises(ValueError, match="expanded container"):
        read_history(manifest_path)


def test_reader_validation_setup_is_amortized_across_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Prevent repeated converter compilation without using a platform-dependent wall-clock threshold.

    Args:
        tmp_path (Path): New synthetic cache.
        monkeypatch (pytest.MonkeyPatch): Counts strict converter construction at its ownership boundary.

    Returns:
        None: Multiple complete-record pages preserve values with one setup per connection.
    """
    import bouncemarket.trajectories.history_store as storage

    original = record_converter
    calls = []

    def converter() -> cattrs.Converter:
        """
        Count strict validation setup without changing its hooks.

        Returns:
            cattrs.Converter: Original strict record converter.
        """
        calls.append(1)
        return original()

    monkeypatch.setattr(storage, "record_converter", converter)
    store = HistoryStore(tmp_path / "amortized.sqlite3")
    expected = tuple(analytic_round(f"amortized-{index}", x=20 + index) for index in range(8))
    try:
        for record in expected:
            store.add(record)
        assert tuple(store.records()) == expected
        assert tuple(store.records(limit=2, offset=2)) == expected[2:4]
        assert len(calls) == 1
    finally:
        store.close()
