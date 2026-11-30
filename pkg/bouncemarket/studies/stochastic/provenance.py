"""
Bind exact package resources used by stochastic experiments without disclosing local installation paths.
"""

from __future__ import annotations

import hashlib
from importlib.resources import files

__all__ = ["study_sources", "mechanical_sources"]


def study_sources() -> dict[str, str]:
    """
    Resolve runtime source digests once at an orchestration boundary.

    Returns:
        dict[str, str]: Package-relative source/resource names mapped to exact SHA-256 bytes.
    """
    groups = {
        "bouncemarket_collector": ("generation.py", "upstream.py", "replay.py", "exceptions.py", "upstream-lock.json"),
        "bouncemarket": (
            "cli/commands/stochastic.py",
            "cli/app.py",
            "cli/lifecycle.py",
            "learning/examples.py",
            "learning/features.py",
            "learning/network.py",
            "learning/kernels.py",
            "learning/training.py",
            "learning/devices.py",
            "learning/artifacts.py",
            "learning/fingerprints.py",
            "learning/limits.py",
            "studies/stochastic/records.py",
            "studies/stochastic/inputs.py",
            "studies/stochastic/temporal.py",
            "studies/stochastic/simulation.py",
            "studies/stochastic/cache.py",
            "studies/stochastic/statistics.py",
            "studies/stochastic/models.py",
            "studies/stochastic/experiment.py",
            "studies/stochastic/plots.py",
            "studies/stochastic/storage.py",
            "studies/stochastic/provenance.py",
            "studies/uncertainty.py",
            "trajectories/records.py",
            "trajectories/serialization.py",
            "trajectories/history_archives.py",
            "trajectories/history_store.py",
            "trajectories/history_schema.sql",
            "trajectories/history_queries.sql",
            "game/board.py",
            "game/layout.py",
            "assets/game-board.json",
            "assets/board-provenance.json",
            "visualization/style.py",
            "assets/palette.json",
            "storage.py",
        ),
    }
    return {
        f"{package}/{name}": hashlib.sha256(files(package).joinpath(name).read_bytes()).hexdigest()
        for package, names in groups.items()
        for name in names
    }


def mechanical_sources(bindings: dict[str, str]) -> dict[str, str]:
    """
    Restrict cached mechanical evidence to the exact source responsibilities it consumes.

    Args:
        bindings (dict[str, str]): Complete current experiment source/resource digests.

    Returns:
        dict[str, str]: Owned physics-adapter, source, record and fingerprint digests, without model/renderer-only invalidation.
    """
    names = {
        "studies/stochastic/records.py",
        "studies/stochastic/simulation.py",
        "studies/stochastic/cache.py",
        "trajectories/records.py",
        "trajectories/serialization.py",
        "learning/fingerprints.py",
        "game/board.py",
        "game/layout.py",
        "assets/game-board.json",
        "assets/board-provenance.json",
        "storage.py",
    }
    return {
        name: digest
        for name, digest in bindings.items()
        if name.startswith("bouncemarket_collector/") or name.removeprefix("bouncemarket/") in names
    }
