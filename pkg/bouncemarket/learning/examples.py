"""
Derive labeled causal prefixes only after whole-round partitioning.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.learning.features import FeatureSpec, prefix_features
from bouncemarket.trajectories.records import Trajectory

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = []


def _rows(rounds: tuple[Trajectory, ...], specification: FeatureSpec) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Construct labeled prefix examples after whole-round assignment.

    Args:
        rounds (tuple[Trajectory, ...]): Complete examples belonging exclusively to one partition.
        specification (FeatureSpec): Causal model input contract.

    Returns:
        tuple[NDArray[np.float32], NDArray[np.float32]]: Feature rows and binary labels.
    """
    features: list[NDArray[np.float32]] = []
    labels: list[float] = []
    for trajectory in rounds:
        cutoffs = sorted({max(2, int((len(trajectory.samples) - 1) * fraction)) for fraction in (0.1, 0.25, 0.5, 0.75, 0.9)})
        for frame in cutoffs:
            features.append(prefix_features(trajectory, frame, specification))
            labels.append(float(trajectory.outcome == "right"))
    return np.asarray(features, dtype=np.float32).reshape(-1, specification.dimensions), np.asarray(labels, dtype=np.float32)
