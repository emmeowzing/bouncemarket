"""
Verify isolated upstream execution, complete-drop resume and independent collection help.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from attrs import evolve
from bouncemarket.trajectories.history_store import HistoryStore
from bouncemarket_collector.generation import GenerationSettings, generate_drop, generate_history
from bouncemarket_collector.history import public_ids, pull_history
from bouncemarket_collector.upstream import SourceFile, SourceLock, load_engine, verify_source

from tests.support import analytic_round


def _source(tmp_path: Path) -> SourceLock:
    """
    Bind independently authored synthetic engine fixtures without downloading application code.

    Args:
        tmp_path (Path): Exclusive temporary source cache.

    Returns:
        SourceLock: Exact controlled source contract accepted by spawned workers.
    """
    fixtures = Path(__file__).parent / "fixtures/collector_upstream"
    files = []
    for name in ("board.py", "physics.py"):
        payload = (fixtures / name).read_bytes()
        (tmp_path / name).write_bytes(payload)
        files.append(SourceFile(name, f"synthetic/{name}", hashlib.sha256(payload).hexdigest()))
    return SourceLock("synthetic/example", "a" * 40, tuple(files), "b" * 40, 400, 0.85, 0.003, 240, 60, 1)


def test_upstream_namespace_seeded_generation_and_process_resume(tmp_path: Path) -> None:
    """
    Execute controlled upstream functions directly and resume a bounded real process pool.

    Args:
        tmp_path (Path): New source fixture cache and complete-drop database.

    Returns:
        None: Served rounding, whole-drop identity, distinct seeded paths and exact resume remain intact.
    """
    definition = _source(tmp_path)
    assert verify_source(tmp_path, definition=definition) == definition
    engine = load_engine(tmp_path, definition)
    assert engine.Board.__module__ == "bouncemarket_collector._upstream_board"
    settings = GenerationSettings()
    first = generate_drop(tmp_path, settings, 0, definition)
    assert first == generate_drop(tmp_path, settings, 0, definition)
    assert first != generate_drop(tmp_path, settings, 1, definition)
    assert first.source == "synthetic" and first.complete and first.fps == 60
    assert all(abs(sample.x * 10 - round(sample.x * 10)) < 1e-9 for sample in first.samples)
    store = HistoryStore(tmp_path / "generated.sqlite3")
    try:
        result = generate_history(tmp_path, settings, store, records=6, workers=2, definition=definition)
        assert result["records"] == 6 and result["new_frames"] == 18
        assert generate_history(tmp_path, settings, store, records=6, workers=1, definition=definition)["attempted_new_drops"] == 0
        assert generate_history(tmp_path, settings, store, records=7, workers=1, definition=definition)["records"] == 7
        with pytest.raises(ValueError, match="different source/settings"):
            generate_history(tmp_path, evolve(settings, seed=8), store, records=8, definition=definition)
        with pytest.raises(ValueError, match="positive drop target"):
            generate_history(tmp_path, settings, store, records=0, definition=definition)
    finally:
        store.close()
    with pytest.raises(ValueError, match="independent-drop index"):
        generate_drop(tmp_path, settings, -1, definition)
    with pytest.raises(ValueError, match="finite"):
        GenerationSettings(nudge=float("nan"))
    (tmp_path / "physics.py").write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        verify_source(tmp_path, definition=definition)


def test_public_inventory_resume_exhaustion_and_transient_gets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Page only supplied IDs, skip cached reads and distinguish a target shortfall from a global maximum.

    Args:
        tmp_path (Path): Controlled cache and public-ID inventory.
        monkeypatch (pytest.MonkeyPatch): Replaces public transport with bounded synthetic responses.

    Returns:
        None: Exactly one transient GET retry and two independent records survive resume without extra reads.
    """
    import bouncemarket_collector.history as history

    manifest = tmp_path / "ids.json"
    manifest.write_text(json.dumps(["known-one", "known-two", "known-one"]))
    identifiers = public_ids(manifest)
    calls = []

    def fetch(base_url: str, share_id: str, *, client: httpx.Client | None = None) -> object:
        """
        Replace public reads with complete numerical fixtures and one transient failure.

        Args:
            base_url (str): Synthetic public origin.
            share_id (str): Supplied known ID.
            client (httpx.Client | None): Caller-owned unused fixture transport.

        Returns:
            object: Complete synthetic trajectory.

        Raises:
            httpx.HTTPStatusError: Once for an explicit retryable 503 response.
        """
        calls.append(share_id)
        if len(calls) == 1:
            request = httpx.Request("GET", "https://example.test/replay")
            raise httpx.HTTPStatusError("unavailable", request=request, response=httpx.Response(503, request=request))
        return analytic_round(share_id, x=20 if share_id == "known-one" else 40)

    monkeypatch.setattr(history, "fetch_replay", fetch)
    waits: list[float] = []
    store = HistoryStore(tmp_path / "public.sqlite3")
    try:
        result = pull_history("https://example.test", identifiers, store, records=10000, page_size=1, wait=waits.append)
        assert result["records"] == 2 and result["source_exhausted"] is True and waits == [1.0]
        prior = tuple(calls)
        assert pull_history("https://example.test", identifiers, store, records=2)["source_exhausted"] is False
        assert tuple(calls) == prior
    finally:
        store.close()
    manifest.write_text('["../private"]')
    with pytest.raises(ValueError, match="known public"):
        public_ids(manifest)


@pytest.mark.parametrize("arguments", [[], ["source"], ["generate", "--help"], ["history", "pull", "--help"]])
def test_collector_help_is_lightweight_and_groups_are_required(arguments: list[str]) -> None:
    """
    Exercise lazy parsing in fresh processes without source fetches or scientific runtime imports.

    Args:
        arguments (list[str]): Missing required selection or explicit leaf help.

    Returns:
        None: Invalid groups fail and help does not load Torch, SQLite or generation.
    """
    command = [sys.executable, "-m", "bouncemarket_collector", *arguments]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == (0 if "--help" in arguments else 2)
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from bouncemarket_collector.cli import main; "
            "\ntry: main(['generate', '--help'])\nexcept SystemExit: pass\n"
            "assert not {'torch', 'sqlite3', 'bouncemarket_collector.generation'} & sys.modules.keys()",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
