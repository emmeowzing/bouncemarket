"""
Measure a CPU classifier on independent synthetic reflecting trajectories.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch
from attrs import field, frozen, validators
from torch import nn

from bouncemarket.features import DEFAULT_FEATURE_SPEC, FeatureSpec

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["PathClassifier", "StudyConfig", "StudyResult", "run_study", "synthetic_paths", "train_classifier"]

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


class PathClassifier(nn.Module):
    """
    Own explicitly seeded CPU parameters without changing the global RNG.

    Attributes:
        specification (FeatureSpec): Causal input feature contract.
        training_fingerprints (tuple[str, ...]): Recorded training-motion digests for overlap exclusion.
        training_fingerprint_contract (str): Numeric normalization contract, legacy binding, or unavailable provenance.
    """

    specification: FeatureSpec
    training_fingerprints: tuple[str, ...]
    training_fingerprint_contract: str

    def __init__(self, seed: int, specification: FeatureSpec = DEFAULT_FEATURE_SPEC) -> None:
        """
        Initialize a small hidden layer and binary prediction head.

        Args:
            seed (int): Seed for a private CPU parameter generator.
            specification (FeatureSpec): Causal feature contract and input tensor width.

        """
        super().__init__()
        self.specification = specification
        self.training_fingerprints = ()
        self.training_fingerprint_contract = "unavailable"
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.hidden_weight = nn.Parameter(torch.randn(specification.dimensions, 32, generator=generator, device="cpu") * 0.25)
        self.hidden_bias = nn.Parameter(torch.zeros(32, device="cpu"))
        self.output_weight = nn.Parameter(torch.randn(32, 1, generator=generator, device="cpu") * 0.1)
        self.output_bias = nn.Parameter(torch.zeros(1, device="cpu"))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Calculate binary logits for CPU feature rows.

        Args:
            features (torch.Tensor): A float32 CPU tensor with the configured feature width.

        Returns:
            torch.Tensor: A one-dimensional logit for each trajectory.
        """
        hidden = torch.tanh(features @ self.hidden_weight + self.hidden_bias)
        return (hidden @ self.output_weight + self.output_bias).squeeze(1)


def train_classifier(
    features: NDArray[np.float32],
    labels: NDArray[np.float32],
    *,
    seed: int,
    epochs: int,
    specification: FeatureSpec = DEFAULT_FEATURE_SPEC,
) -> PathClassifier:
    """
    Fit a CPU classifier from explicit training rows without accessing evaluation data.

    Args:
        features (NDArray[np.float32]): Finite rows of normalized prefix features.
        labels (NDArray[np.float32]): Binary outcomes aligned with the feature rows.
        seed (int): Explicit local parameter initialization seed.
        epochs (int): Fixed optimizer iteration count, selected before evaluation.
        specification (FeatureSpec): Feature order, tensor width, and causal derivative window.

    Returns:
        PathClassifier: Trained CPU model owned by the caller.

    Raises:
        ValueError: If shapes, labels, values, or workload bounds are invalid.
    """
    if (
        features.ndim != 2
        or features.shape[1] != specification.dimensions
        or labels.shape != (len(features),)
        or not 1 <= len(features) <= 100000
        or not np.isfinite(features).all()
        or not np.isfinite(labels).all()
        or not np.isin(labels, [0.0, 1.0]).all()
        or not 1 <= epochs <= 1000
        or not 0 <= seed <= 2**32 - 2
    ):
        raise ValueError("Use finite feature rows of the declared width, binary labels, and bounded seed/epochs")
    x_train = torch.tensor(features, dtype=torch.float32, device="cpu")
    y_train = torch.tensor(labels, dtype=torch.float32, device="cpu")
    model = PathClassifier(seed, specification)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model.forward(x_train), y_train)
        torch.autograd.backward(loss)
        optimizer.step()
        _LOGGER.debug("Completed epoch %d: training_loss=%.6f", epoch + 1, loss.item())
    model.eval()
    return model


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
