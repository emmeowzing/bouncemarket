"""
Initialize overlapping local Gaussian fields from training coordinates alone.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["LOG_WIDTH_MIN", "LOG_WIDTH_MAX", "receptive_initialization"]

# Widths use the existing normalized x/board-width and y/board-height feature coordinates.
LOG_WIDTH_MIN = math.log(0.005)
LOG_WIDTH_MAX = math.log(2.0)


def receptive_initialization(features: NDArray[np.float32], units: int, seed: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Cover observed training coordinates with deterministic farthest-point centers and overlapping widths.

    Args:
        features (NDArray[np.float32]): Caller-owned finite normalized x/y training rows.
        units (int): Positive local-field count, at most 512 and no more than the unique training coordinates.
        seed (int): Private initial-center seed, without changing process-global randomness.

    Returns:
        tuple[NDArray[np.float32], NDArray[np.float32]]: Two-by-units centers and per-unit log widths; all arrays are newly owned.

    Raises:
        ValueError: If finite training coordinates, field count or seed cannot support the declared initialization.
    """
    if features.ndim != 2 or features.shape[1] != 2 or not np.isfinite(features).all() or not 1 <= units <= 512 or not 0 <= seed < 2**32:
        raise ValueError("Local receptive fields require finite x/y training rows, 1-512 units and a 32-bit seed")
    unique = np.unique(features.astype(np.float64), axis=0)
    if len(unique) < units:
        raise ValueError("Local receptive fields require at least one distinct training coordinate per center")
    centers = np.empty((units, 2), dtype=np.float64)
    distances = np.full(len(unique), np.inf, dtype=np.float64)
    selected = int(np.random.default_rng(seed).integers(len(unique)))
    for index in range(units):
        # Farthest-point coverage follows only the fitting data; held-out coordinates never place a center.
        centers[index] = unique[selected]
        distances = np.minimum(distances, np.sum((unique - centers[index]) ** 2, axis=1))
        selected = int(np.argmax(distances))
    if units == 1:
        widths = np.asarray([max(0.02, float(np.linalg.norm(np.ptp(unique, axis=0))) / 2)])
    else:
        squared = np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        np.fill_diagonal(squared, np.inf)
        neighbor = min(3, units - 2)
        widths = 1.5 * np.sqrt(np.partition(squared, neighbor, axis=1)[:, neighbor])
    widths = np.clip(widths, 0.02, 0.5)
    return centers.T.astype(np.float32), np.log(widths).astype(np.float32)
