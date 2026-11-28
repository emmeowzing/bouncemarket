"""
Initialize and fit the small explicitly seeded CPU neural network.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from bouncemarket.learning.features import DEFAULT_FEATURE_SPEC, FeatureSpec

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["PathClassifier", "train_classifier"]

_LOGGER = logging.getLogger(__name__)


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
