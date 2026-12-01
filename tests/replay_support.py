"""
Share independently authored source fixtures for stochastic replay acceptance tests.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from bouncemarket_collector.upstream import SourceFile, SourceLock

__all__ = ["replay_source"]


def replay_source(directory: Path) -> SourceLock:
    """
    Copy controlled toy source into an exclusive cache and bind its exact digests.

    Args:
        directory (Path): New pytest-owned cache destination.

    Returns:
        SourceLock: Explicit synthetic source contract without networking or third-party source distribution.
    """
    directory.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent / "fixtures"
    entries = []
    for name, owner in (("board.py", "collector_upstream"), ("physics.py", "replay_upstream")):
        payload = (root / owner / name).read_bytes()
        (directory / name).write_bytes(payload)
        entries.append(SourceFile(name, f"synthetic/{name}", hashlib.sha256(payload).hexdigest()))
    return SourceLock("synthetic/replay-fixture", "c" * 40, tuple(entries), "d" * 40, 400.0, 0.85, 0.003, 240, 60, 1)
