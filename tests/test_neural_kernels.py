"""
Check explicit tensor operations against independent equations and preserve parameter gradients.
"""

from __future__ import annotations

from typing import Literal

import pytest
import torch
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.kernels import right_probability
from bouncemarket.learning.network import NetworkSpec, PathClassifier
from bouncemarket.learning.receptive_fields import LOG_WIDTH_MAX, LOG_WIDTH_MIN


@pytest.mark.parametrize("basis", ["affine", "local-rbf"])
@pytest.mark.parametrize("activation", ["tanh", "relu", "gelu"])
def test_named_kernels_preserve_logits_and_gradients(
    basis: Literal["affine", "local-rbf"], activation: Literal["tanh", "relu", "gelu"]
) -> None:
    """
    Compare the executed named operations with the original arithmetic, including the optional Gaussian basis.

    Args:
        basis (Literal["affine", "local-rbf"]): Explicit affine or local Gaussian first layer.
        activation (Literal["tanh", "relu", "gelu"]): One supported hidden nonlinearity.

    Returns:
        None: Bit-identical CPU logits and probabilities retain finite gradients for every resident parameter.
    """
    network = NetworkSpec((3, 2), activation, "adam", 0.02, basis)
    model = PathClassifier(19, FeatureSpec("position", 3), network)
    inputs = torch.tensor([[0.2, 0.3], [0.6, 0.8]], dtype=torch.float32)
    function = {"tanh": torch.tanh, "relu": torch.relu, "gelu": torch.nn.functional.gelu}[activation]
    if basis == "local-rbf":
        squared = ((inputs[:, :, None] - model.hidden_weight[None, :, :]) ** 2).sum(dim=1)
        hidden = torch.exp(-0.5 * squared * torch.exp(-2 * model.hidden_bias.clamp(LOG_WIDTH_MIN, LOG_WIDTH_MAX)))
    else:
        hidden = function(inputs @ model.hidden_weight + model.hidden_bias)
    hidden = function(hidden @ model.additional_weights[0] + model.additional_biases[0])
    expected = (hidden @ model.output_weight + model.output_bias)[:, 0]
    actual = model(inputs)
    assert torch.equal(actual, expected)
    assert torch.equal(right_probability(actual), torch.sigmoid(expected))
    actual.sum().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
