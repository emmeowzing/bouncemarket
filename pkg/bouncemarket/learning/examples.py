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

__all__ = ["training_cutoffs"]


def training_cutoffs(trajectory: Trajectory) -> tuple[int, ...]:
    """
    Share the fixed training-prefix selection across motion and temporal classifiers.

    Args:
        trajectory (Trajectory): One already assigned whole training drop with at least three frames.

    Returns:
        tuple[int, ...]: Ordered unique observed frame identities at the five established path fractions.

    Raises:
        ValueError: If the trajectory has fewer than three observed frames.
    """
    if len(trajectory.samples) < 3:
        raise ValueError("Training-prefix selection requires at least three observed frames")
    indices = sorted({max(2, int((len(trajectory.samples) - 1) * fraction)) for fraction in (0.1, 0.25, 0.5, 0.75, 0.9)})
    return tuple(trajectory.samples[index].frame for index in indices)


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
        for frame in training_cutoffs(trajectory):
            features.append(prefix_features(trajectory, frame, specification))
            labels.append(float(trajectory.outcome == "right"))
    return np.asarray(features, dtype=np.float32).reshape(-1, specification.dimensions), np.asarray(labels, dtype=np.float32)
