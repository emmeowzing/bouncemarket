"""
Load, deduplicate, and partition whole independent trajectories.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.trajectories.serialization import load_trajectory

__all__ = ["dataset_rounds", "combine_datasets", "split_rounds"]

_LOGGER = logging.getLogger(__name__)


def _source_bytes(directory: Path) -> int:
    """
    Resolve the selected dataset's allocation size without implicit acquisition.

    Args:
        directory (Path): Flat legacy dataset or owned archive directory.

    Returns:
        int: JSON file bytes or declared expanded SQLite member bytes.
    """
    if (directory / "manifest.json").is_file():
        from bouncemarket.trajectories.history_archives import read_manifest

        return sum(part.database_bytes + part.record_bytes for part in read_manifest(directory / "manifest.json").parts)
    return sum(path.stat().st_size for path in directory.glob("round-*.json"))


def dataset_rounds(directory: Path, *, max_bytes: int = 256 * 1024 * 1024) -> tuple[Trajectory, ...]:
    """
    Load a bounded inventory of complete independent examples from a dataset directory.

    Args:
        directory (Path): Directory containing round-*.json files or a verified SQLite archive manifest.
        max_bytes (int): Explicit aggregate source-byte budget, independent of the number of drops.

    Returns:
        tuple[Trajectory, ...]: Valid complete examples in stable filename order; partial examples are explicitly excluded.

    Raises:
        ValueError: If the inventory is empty, oversized, or contains duplicate round identities.
    """
    if (directory / "manifest.json").is_file():
        from bouncemarket.trajectories.history_archives import read_history

        return read_history(directory, max_bytes=max_bytes)
    paths = sorted(directory.glob("round-*.json"))
    if not paths or max_bytes <= 0 or sum(path.stat().st_size for path in paths) > max_bytes:
        raise ValueError("A dataset needs round JSON files within its positive aggregate byte budget")
    rounds = tuple(load_trajectory(path) for path in paths)
    complete = tuple(trajectory for trajectory in rounds if trajectory.complete)
    if len({trajectory.round_id for trajectory in rounds}) != len(rounds):
        raise ValueError("Dataset round identities must be unique")
    _LOGGER.info("Loaded dataset: %d complete examples, %d partial examples excluded", len(complete), len(rounds) - len(complete))
    return complete


def combine_datasets(directories: tuple[Path, ...], *, max_bytes: int = 256 * 1024 * 1024) -> tuple[Trajectory, ...]:
    """
    Combine live, historical, or synthetic sources while keeping repeated motion in one example.

    Args:
        directories (tuple[Path, ...]): Explicit stored datasets in caller-selected precedence order.
        max_bytes (int): Positive aggregate byte budget for all selected source files.

    Returns:
        tuple[Trajectory, ...]: Stable unique complete examples, with the first matching copy retained.

    Raises:
        ValueError: If identifiers conflict or identical motion has inconsistent settlement labels.
    """
    by_id: dict[str, str] = {}
    unique: dict[str, Trajectory] = {}
    duplicates = 0
    if max_bytes < 1 or sum(_source_bytes(directory) for directory in directories) > max_bytes:
        raise ValueError("Selected datasets exceed the positive aggregate source-byte budget")
    for directory in directories:
        for trajectory in dataset_rounds(directory, max_bytes=max_bytes):
            fingerprint = motion_fingerprint(trajectory)
            if trajectory.round_id in by_id and by_id[trajectory.round_id] != fingerprint:
                raise ValueError("The same round identifier has conflicting motion across datasets")
            by_id[trajectory.round_id] = fingerprint
            if fingerprint in unique:
                if unique[fingerprint].outcome != trajectory.outcome:
                    raise ValueError("Repeated motion has conflicting settlement labels")
                duplicates += 1
            else:
                unique[fingerprint] = trajectory
    _LOGGER.info("Combined %d unique complete rounds; excluded %d repeated motion records", len(unique), duplicates)
    return tuple(unique.values())


def split_rounds(
    rounds: tuple[Trajectory, ...], seed: int, *, required_training_ids: tuple[str, ...] = (), validation_ids: tuple[str, ...] | None = None
) -> tuple[tuple[Trajectory, ...], tuple[Trajectory, ...]]:
    """
    Assign complete rounds before deriving any training or evaluation prefixes.

    Args:
        rounds (tuple[Trajectory, ...]): At least four unique complete examples.
        seed (int): Explicit stable partition seed.
        required_training_ids (tuple[str, ...]): Selected development examples that must remain in training.
        validation_ids (tuple[str, ...] | None): Fixed nonempty validation identities; None uses the original seeded split.

    Returns:
        tuple[tuple[Trajectory, ...], tuple[Trajectory, ...]]: Training and held-out partitions.

    Raises:
        ValueError: If the examples cannot support a separate round-level evaluation.
    """
    if (
        len(rounds) < 4
        or len({item.round_id for item in rounds}) != len(rounds)
        or len({motion_fingerprint(item) for item in rounds}) != len(rounds)
        or any(not item.complete for item in rounds)
    ):
        raise ValueError("A whole-round split requires four unique complete examples")
    if len(set(required_training_ids)) != len(required_training_ids) or not set(required_training_ids) <= {
        item.round_id for item in rounds
    }:
        raise ValueError("Required training identities must uniquely select existing development examples")
    ordered = sorted(rounds, key=lambda trajectory: hashlib.sha256(f"{seed}:{trajectory.round_id}".encode()).digest())
    if validation_ids is not None:
        selected = set(validation_ids)
        if (
            not selected
            or len(selected) != len(validation_ids)
            or not selected < {item.round_id for item in rounds}
            or selected.intersection(required_training_ids)
        ):
            raise ValueError("Fixed validation identities must uniquely select a separate nonempty existing partition")
        return tuple(item for item in ordered if item.round_id not in selected), tuple(
            item for item in ordered if item.round_id in selected
        )
    test_count = max(1, len(rounds) // 4)
    eligible = [item for item in ordered if item.round_id not in required_training_ids]
    if len(eligible) < test_count:
        raise ValueError("Required training examples leave too few independent validation rounds")
    testing = tuple(eligible[:test_count])
    testing_ids = {item.round_id for item in testing}
    return tuple(item for item in ordered if item.round_id not in testing_ids), testing
