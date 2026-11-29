"""
Bind normalized motion and complete labeled datasets to canonical digests.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import cattrs
from attrs import frozen

from bouncemarket.game.board import Board
from bouncemarket.trajectories.records import Sample, Trajectory
from bouncemarket.trajectories.serialization import record_converter

__all__ = ["MOTION_FINGERPRINT_CONTRACT", "motion_fingerprint", "dataset_fingerprint"]


MOTION_FINGERPRINT_CONTRACT = "canonical-numeric-motion-v1"


@frozen
class _MotionRecord:
    """
    Normalize measured float fields while preserving integer frame identities.

    Attributes:
        board (Board): Public geometry with canonical floating-point field representations.
        fps (float): Canonical frame frequency.
        samples (tuple[Sample, ...]): Integer frames and canonical floating-point coordinates.
    """

    board: Board
    fps: float
    samples: tuple[Sample, ...]


@lru_cache(maxsize=1)
def _motion_converter() -> cattrs.Converter:
    """
    Reuse the strict numeric structuring plan without exposing mutable converter registration.

    Returns:
        cattrs.Converter: Private converter used only to normalize motion records.
    """
    return record_converter()


def motion_fingerprint(trajectory: Trajectory) -> str:
    """
    Identify repeated motion independently of filenames, player data, and source labels.

    Args:
        trajectory (Trajectory): Measured positions and their geometry/frame clock.

    Returns:
        str: SHA-256 binding canonical numeric motion, board, and frame rate without using its outcome.

    Raises:
        ValueError: If the internal motion cannot satisfy the strict numeric record contract.
    """
    payload = {"board": cattrs.unstructure(trajectory.board), "fps": trajectory.fps, "samples": cattrs.unstructure(trajectory.samples)}
    # Integers are valid inputs for float-annotated geometry, but JSON reloading
    # normalizes them. Hash the same typed representation before and after storage.
    try:
        normalized = _motion_converter().structure(payload, _MotionRecord)
    except cattrs.ClassValidationError as error:
        raise ValueError("Motion fingerprints require valid typed geometry and samples") from error
    return hashlib.sha256(json.dumps(cattrs.unstructure(normalized), sort_keys=True, allow_nan=False).encode()).hexdigest()


def dataset_fingerprint(rounds: tuple[Trajectory, ...]) -> str:
    """
    Bind complete source records and labels independently of input-directory ordering.

    Args:
        rounds (tuple[Trajectory, ...]): Explicit dataset partition or experiment inputs.

    Returns:
        str: SHA-256 over length-prefixed canonical round records in stable identity order.
    """
    digest = hashlib.sha256()
    for trajectory in sorted(rounds, key=lambda item: item.round_id):
        data = json.dumps(cattrs.unstructure(trajectory), sort_keys=True, allow_nan=False).encode()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()
