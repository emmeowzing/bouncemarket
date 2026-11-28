"""
Evaluate the classifier against independent synthetic reflecting trajectories.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch
from attrs import field, frozen, validators

if TYPE_CHECKING:
    from numpy.typing import NDArray
from bouncemarket.learning.network import train_classifier

__all__ = ["StudyConfig", "StudyResult", "synthetic_paths", "run_study"]

_LOGGER = logging.getLogger(__name__)


@frozen
class StudyConfig:
    """
    Bound the reproducible offline workload.

    Attributes:
        seed (int): Nonnegative seed for data and parameter generators.
        train_samples (int): Number of independent training trajectories.
        test_samples (int): Number of independent held-out trajectories.
        epochs (int): Full-batch optimizer iterations.
    """

    seed: int = field(default=7, validator=[validators.instance_of(int), validators.ge(0), validators.le(2**32 - 2)])
    train_samples: int = field(default=1024, validator=[validators.instance_of(int), validators.ge(32), validators.le(100000)])
    test_samples: int = field(default=256, validator=[validators.instance_of(int), validators.ge(32), validators.le(100000)])
    epochs: int = field(default=100, validator=[validators.instance_of(int), validators.ge(1), validators.le(1000)])


@frozen
class StudyResult:
    """
    Retain evaluation evidence without serializing executable model objects.

    Attributes:
        source (str): Explicit synthetic generator identity.
        device (str): Device used for every tensor and model parameter.
        torch_version (str): Installed runtime version for replay context.
        numpy_version (str): Installed data-generator runtime version.
        config (StudyConfig): Complete workload and seed inputs.
        accuracy (float): Held-out fraction classified correctly.
        brier_score (float): Held-out mean squared probability error.
        baseline_brier_score (float): Error of a constant one-half forecast.
    """

    source: str
    device: str
    torch_version: str
    numpy_version: str
    config: StudyConfig
    accuracy: float
    brier_score: float
    baseline_brier_score: float = 0.25


def synthetic_paths(samples: int, seed: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Generate distinct straight trajectories with reflecting side walls.

    Args:
        samples (int): Positive trajectory count.
        seed (int): Seed consumed only by this function's local NumPy generator.

    Returns:
        tuple[NDArray[np.float32], NDArray[np.float32]]: Features x, y, vx, vy and right-side binary outcomes.

    Raises:
        ValueError: If the count is nonpositive or the seed is invalid.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    random = np.random.default_rng(seed)
    features = random.uniform([0.0, 0.0, -0.35, 0.4], [1.0, 0.8, 0.35, 1.0], size=(samples, 4)).astype(np.float32)

    # Fold the unbounded landing coordinate into [0, 1] to model wall reflections.
    remaining = (1.0 - features[:, 1]) / features[:, 3]
    landing = 1.0 - np.abs((features[:, 0] + features[:, 2] * remaining) % 2.0 - 1.0)
    labels = (landing >= 0.5).astype(np.float32)
    return features, labels


def run_study(config: StudyConfig) -> StudyResult:
    """
    Train and evaluate on disjoint generated trajectories using CPU tensors.

    Args:
        config (StudyConfig): Immutable bounded workload and replay inputs.

    Returns:
        StudyResult: Held-out metrics, generator identity, and installed runtime versions.
    """
    _LOGGER.info("Starting CPU study: train=%d test=%d epochs=%d", config.train_samples, config.test_samples, config.epochs)
    train_features, train_labels = synthetic_paths(config.train_samples, config.seed)
    test_features, test_labels = synthetic_paths(config.test_samples, config.seed + 1)
    x_test = torch.tensor(test_features, device="cpu")
    y_test = torch.tensor(test_labels, device="cpu")
    model = train_classifier(train_features, train_labels, seed=config.seed, epochs=config.epochs)
    with torch.inference_mode():
        probability = torch.sigmoid(model.forward(x_test))
        accuracy = ((probability >= 0.5) == (y_test >= 0.5)).float().mean().item()
        brier = ((probability - y_test) ** 2).mean().item()
    _LOGGER.info("Completed CPU study: accuracy=%.4f brier=%.4f", accuracy, brier)
    return StudyResult("synthetic-reflecting-paths-v1", "cpu", str(torch.__version__), np.__version__, config, accuracy, brier)
