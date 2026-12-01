"""
Define the classifier's device-resident tensor operations with unchanged eager PyTorch arithmetic.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from bouncemarket.learning.receptive_fields import LOG_WIDTH_MAX, LOG_WIDTH_MIN

__all__ = ["affine_activation", "gaussian_fields", "binary_logits", "right_probability"]


def affine_activation(
    inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, activation: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """
    Execute one dense hidden layer on the tensors' existing device without changing operation order.

    Args:
        inputs (torch.Tensor): Batch by input-width float32 values.
        weight (torch.Tensor): Input-width by output-width resident parameters.
        bias (torch.Tensor): Output-width resident bias.
        activation (Callable[[torch.Tensor], torch.Tensor]): Selected tanh, ReLU or GELU operation.

    Returns:
        torch.Tensor: Newly computed batch by output-width activations, retaining autograd during fitting.
    """
    return activation(inputs @ weight + bias)


def gaussian_fields(inputs: torch.Tensor, centers: torch.Tensor, log_widths: torch.Tensor) -> torch.Tensor:
    """
    Execute the optional local Gaussian basis without host transfers or caller-owned mutation.

    Args:
        inputs (torch.Tensor): Batch by two normalized position coordinates.
        centers (torch.Tensor): Two by field-count resident centers.
        log_widths (torch.Tensor): Field-count resident logarithmic isotropic widths.

    Returns:
        torch.Tensor: Batch by field-count Gaussian responses with bounded widths and differentiable arithmetic.
    """
    squared = torch.sum((inputs.unsqueeze(2) - centers.unsqueeze(0)) ** 2, dim=1)
    inverse_variance = torch.exp(-2 * log_widths.clamp(LOG_WIDTH_MIN, LOG_WIDTH_MAX))
    return torch.exp(-0.5 * squared * inverse_variance)


def binary_logits(inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Execute the resident affine binary head and remove only its singleton output dimension.

    Args:
        inputs (torch.Tensor): Batch by final hidden-width activations.
        weight (torch.Tensor): Final hidden-width by one resident parameters.
        bias (torch.Tensor): One resident output bias.

    Returns:
        torch.Tensor: One logit per batch row, on the original device.
    """
    return (inputs @ weight + bias).squeeze(1)


def right_probability(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert resident binary logits into right-side probabilities without scalar extraction.

    Args:
        logits (torch.Tensor): One binary logit per batch row on the selected backend.

    Returns:
        torch.Tensor: Same-shaped sigmoid probabilities on that backend; the caller owns any completion or transfer.
    """
    return torch.sigmoid(logits)
