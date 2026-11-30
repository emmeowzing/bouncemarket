"""
Initialize and fit the small explicitly seeded CPU neural network.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, TypedDict

import numpy as np
import torch
from attrs import frozen
from torch import nn

from bouncemarket.learning.devices import resolve_device, selected_device
from bouncemarket.learning.features import DEFAULT_FEATURE_SPEC, FeatureSpec
from bouncemarket.learning.limits import MAX_HIDDEN_LAYERS, MAX_NETWORK_PARAMETERS
from bouncemarket.learning.receptive_fields import LOG_WIDTH_MAX, LOG_WIDTH_MIN, receptive_initialization

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bouncemarket.learning.lineage import LineageSnapshot

__all__ = ["NETWORK_SETTINGS", "LEGACY_NETWORK", "NetworkSettings", "NetworkSpec", "PathClassifier", "train_classifier"]

_LOGGER = logging.getLogger(__name__)


class NetworkSettings(TypedDict):
    """
    Declare the editable static architecture and training algorithm keys.
    """

    hidden_layers: tuple[int, ...]
    activation: Literal["tanh", "relu", "gelu"]
    optimizer: Literal["adam", "sgd"]
    learning_rate: float
    input_basis: Literal["affine", "local-rbf"]


# Supply one width per hidden layer, for example (64, 32, 16) for three hidden layers.
# Inputs follow the selected feature contract (2/4/6); the binary head has one logit.
# Saved artifacts retain their own specification when these defaults change.
NETWORK_SETTINGS: NetworkSettings = {
    "hidden_layers": (32, 16, 8, 2),
    "activation": "tanh",
    "optimizer": "adam",
    "learning_rate": 0.02,
    "input_basis": "affine",
}


@frozen
class NetworkSpec:
    """
    Freeze the architecture and optimizer selected for one portable model.

    Attributes:
        hidden_layers (tuple[int, ...]): One through sixteen hidden widths, each one through 512.
        activation (Literal["tanh", "relu", "gelu"]): Affine hidden-layer nonlinearity; a local-RBF first layer always uses Gaussians.
        optimizer (Literal["adam", "sgd"]): Training update algorithm.
        learning_rate (float): Finite positive learning rate, at most one.
        input_basis (Literal["affine", "local-rbf"]): First affine activation or overlapping Gaussian fields with trainable centers/widths.
    """

    hidden_layers: tuple[int, ...]
    activation: Literal["tanh", "relu", "gelu"]
    optimizer: Literal["adam", "sgd"]
    learning_rate: float
    input_basis: Literal["affine", "local-rbf"] = "affine"

    def __attrs_post_init__(self) -> None:
        """
        Reject unsupported architecture and training values before allocating tensors.

        Returns:
            None: Validates immutable network inputs.

        Raises:
            ValueError: If any layer or algorithm is outside the supported domain.
        """
        if (
            not 1 <= len(self.hidden_layers) <= MAX_HIDDEN_LAYERS
            or any(type(width) is not int or not 1 <= width <= 512 for width in self.hidden_layers)
            or self.activation not in {"tanh", "relu", "gelu"}
            or self.optimizer not in {"adam", "sgd"}
            or not math.isfinite(self.learning_rate)
            or not 0 < self.learning_rate <= 1
            or self.input_basis not in {"affine", "local-rbf"}
        ):
            raise ValueError("Use bounded hidden widths, a supported activation/optimizer and a positive learning rate")


LEGACY_NETWORK = NetworkSpec((32,), "tanh", "adam", 0.02)


class PathClassifier(nn.Module):
    """
    Own explicitly seeded CPU parameters without changing the global RNG.

    Attributes:
        specification (FeatureSpec): Causal input feature contract.
        network (NetworkSpec): Frozen layer widths, activation and training algorithm.
        training_fingerprints (tuple[str, ...]): Recorded training-motion digests for overlap exclusion.
        training_fingerprint_contract (str): Numeric normalization contract, legacy binding, or unavailable provenance.
        training_lineage (LineageSnapshot | None): Verified cumulative online exclusions, absent for standalone legacy artifacts.
    """

    specification: FeatureSpec
    network: NetworkSpec
    training_fingerprints: tuple[str, ...]
    training_fingerprint_contract: str
    training_lineage: LineageSnapshot | None

    def __init__(self, seed: int, specification: FeatureSpec = DEFAULT_FEATURE_SPEC, network: NetworkSpec | None = None) -> None:
        """
        Initialize independently configurable hidden widths and a binary prediction head.

        Args:
            seed (int): Seed for a private CPU parameter generator.
            specification (FeatureSpec): Causal feature contract and input tensor width.
            network (NetworkSpec | None): Explicit saved configuration; None snapshots the static NETWORK_SETTINGS map.

        Raises:
            ValueError: If the selected network exceeds the safe JSON model parameter budget.

        """
        super().__init__()
        self.specification = specification
        self.network = network if network is not None else NetworkSpec(**NETWORK_SETTINGS)
        if self.network.input_basis == "local-rbf" and specification.kind != "position":
            raise ValueError("Local receptive fields require the position-only x/y feature contract")
        widths = (specification.dimensions, *self.network.hidden_layers, 1)
        if sum(left * right + right for left, right in zip(widths, widths[1:], strict=False)) > MAX_NETWORK_PARAMETERS:
            raise ValueError(f"Network exceeds the {MAX_NETWORK_PARAMETERS}-parameter JSON model budget")
        self.training_fingerprints = ()
        self.training_fingerprint_contract = "unavailable"
        self.training_lineage = None
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.hidden_weight = nn.Parameter(torch.randn(specification.dimensions, widths[1], generator=generator, device="cpu") * 0.25)
        self.hidden_bias = nn.Parameter(torch.zeros(widths[1], device="cpu"))
        self.additional_weights = nn.ParameterList()
        self.additional_biases = nn.ParameterList()
        for left, right in zip(widths[1:-2], widths[2:-1], strict=True):
            self.additional_weights.append(nn.Parameter(torch.randn(left, right, generator=generator, device="cpu") * 0.25))
            self.additional_biases.append(nn.Parameter(torch.zeros(right, device="cpu")))
        self.output_weight = nn.Parameter(torch.randn(widths[-2], 1, generator=generator, device="cpu") * 0.1)
        self.output_bias = nn.Parameter(torch.zeros(1, device="cpu"))

    @property
    def layer_widths(self) -> tuple[int, ...]:
        """
        Describe the complete feature-to-logit architecture.

        Returns:
            tuple[int, ...]: Derived input width, each configured hidden width, and the single binary output.
        """
        return (self.specification.dimensions, *self.network.hidden_layers, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Calculate binary logits for feature rows on the model's device.

        Args:
            features (torch.Tensor): A float32 tensor on the model's device with the configured feature width.

        Returns:
            torch.Tensor: A one-dimensional logit for each trajectory.
        """
        activation = {"tanh": torch.tanh, "relu": torch.relu, "gelu": nn.functional.gelu}[self.network.activation]
        if self.network.input_basis == "local-rbf":
            # The portable first-layer slots hold centers and log widths for this explicitly tagged basis.
            squared = torch.sum((features.unsqueeze(2) - self.hidden_weight.unsqueeze(0)) ** 2, dim=1)
            inverse_variance = torch.exp(-2 * self.hidden_bias.clamp(LOG_WIDTH_MIN, LOG_WIDTH_MAX))
            hidden = torch.exp(-0.5 * squared * inverse_variance)
        else:
            hidden = activation(features @ self.hidden_weight + self.hidden_bias)
        for weight, bias in zip(self.additional_weights, self.additional_biases, strict=True):
            hidden = activation(hidden @ weight + bias)
        return (hidden @ self.output_weight + self.output_bias).squeeze(1)


def train_classifier(
    features: NDArray[np.float32],
    labels: NDArray[np.float32],
    *,
    seed: int,
    epochs: int,
    specification: FeatureSpec = DEFAULT_FEATURE_SPEC,
    network: NetworkSpec | None = None,
    device: str | None = None,
    cancelled: Callable[[], bool] | None = None,
    initial_model: PathClassifier | None = None,
) -> PathClassifier:
    """
    Fit a classifier on the selected backend without accessing evaluation data.

    Args:
        features (NDArray[np.float32]): Finite rows of normalized prefix features.
        labels (NDArray[np.float32]): Binary outcomes aligned with the feature rows.
        seed (int): Explicit local parameter initialization seed.
        epochs (int): Fixed optimizer iteration count, selected before evaluation.
        specification (FeatureSpec): Feature order, tensor width, and causal derivative window.
        network (NetworkSpec | None): Explicit architecture and optimizer; None snapshots the static defaults.
        device (str | None): Explicit backend, or None for the central process selection.
        cancelled (Callable[[], bool] | None): Cooperative cancellation checked before every optimizer iteration.
        initial_model (PathClassifier | None): Matching adopted weights copied into a new owned model; None uses the private seed.

    Returns:
        PathClassifier: Trained model on the selected backend, owned by the caller.

    Raises:
        ValueError: If shapes, labels, values, or workload bounds are invalid.
        InterruptedError: If the caller cancels before an optimizer iteration.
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
    selected_network = network if network is not None else NetworkSpec(**NETWORK_SETTINGS)
    if initial_model is not None and (
        initial_model.specification != specification
        or initial_model.network != selected_network
        or any(not bool(torch.isfinite(parameter).all()) for parameter in initial_model.parameters())
    ):
        raise ValueError("Initial classifier weights must be finite and match the declared features and network")
    model = PathClassifier(seed, specification, selected_network)
    if initial_model is not None:
        # Copy parameter tensors so fitting never changes caller-owned inference weights or optimizer state.
        model.load_state_dict({key: value.detach().to("cpu").clone() for key, value in initial_model.state_dict().items()}, strict=True)
    elif selected_network.input_basis == "local-rbf":
        centers, log_widths = receptive_initialization(features, selected_network.hidden_layers[0], seed)
        with torch.no_grad():
            model.hidden_weight.copy_(torch.tensor(centers, dtype=torch.float32, device="cpu"))
            model.hidden_bias.copy_(torch.tensor(log_widths, dtype=torch.float32, device="cpu"))
    execution = resolve_device(device) if device is not None else selected_device()
    x_train = torch.tensor(features, dtype=torch.float32, device=execution)
    y_train = torch.tensor(labels, dtype=torch.float32, device=execution)
    model.to(execution)
    _LOGGER.info("Fitting classifier on %s with float32 tensors", execution.type)
    optimizer = (
        torch.optim.Adam(model.parameters(), lr=model.network.learning_rate)
        if model.network.optimizer == "adam"
        else torch.optim.SGD(model.parameters(), lr=model.network.learning_rate)
    )
    model.train()
    for epoch in range(epochs):
        # Cancellation belongs to the runtime owner and never publishes partially trained weights.
        if cancelled is not None and cancelled():
            raise InterruptedError("Classifier training cancelled")
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model.forward(x_train), y_train)
        torch.autograd.backward(loss)
        optimizer.step()
        _LOGGER.debug("Completed epoch %d: training_loss=%.6f", epoch + 1, loss.item())
    model.eval()
    return model
