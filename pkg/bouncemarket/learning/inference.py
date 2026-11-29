"""
Evaluate a fixed CPU classifier at an explicit observation cutoff.
"""

from __future__ import annotations

import torch

from bouncemarket.learning.features import prefix_features
from bouncemarket.learning.network import PathClassifier
from bouncemarket.trajectories.records import Trajectory

__all__ = ["predict_probability"]


def predict_probability(model: PathClassifier, trajectory: Trajectory, frame: int) -> float:
    """
    Predict the right-side probability from a stored or currently observed prefix.

    Args:
        model (PathClassifier): Trained CPU classifier.
        trajectory (Trajectory): Measured example, possibly still in progress.
        frame (int): Last permitted observed frame; later buffered coordinates are excluded.

    Returns:
        float: Right-side probability; calibration quality depends on held-out evidence.
    """
    row = torch.tensor(prefix_features(trajectory, frame, model.specification)[None, :], dtype=torch.float32, device="cpu")
    with torch.inference_mode():
        return float(torch.sigmoid(model.forward(row))[0].item())
