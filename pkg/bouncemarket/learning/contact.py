"""
Evaluate frozen contact laws in batches on explicitly selected tensor devices.
"""

from __future__ import annotations

import torch
from torch import nn

from bouncemarket.physics.server.contact import ContactCorrection, ContactWeights

__all__ = ["TensorContactCorrection"]


class _ContactNetwork(nn.Module):
    """
    Own immutable float32 inference tensors for one material's portable network.
    """

    def __init__(self, weights: ContactWeights) -> None:
        """
        Copy validated scalars without consuming random state.

        Args:
            weights (ContactWeights): Frozen first and additional hidden layers.
        """
        super().__init__()
        matrices = (weights.hidden, *(layer.weights for layer in weights.additional))
        biases = (weights.bias, *(layer.bias for layer in weights.additional))
        self.weights = nn.ParameterList(nn.Parameter(torch.tensor(value, dtype=torch.float32), requires_grad=False) for value in matrices)
        self.biases = nn.ParameterList(nn.Parameter(torch.tensor(value, dtype=torch.float32), requires_grad=False) for value in biases)
        self.output = nn.Parameter(torch.tensor(weights.output, dtype=torch.float32), requires_grad=False)
        self.bias = nn.Parameter(torch.tensor(weights.output_bias, dtype=torch.float32), requires_grad=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """
        Calculate the clipped residual for already normalized local speeds.

        Args:
            values (torch.Tensor): Finite float32 rows with final width two.

        Returns:
            torch.Tensor: Residual in minus one through one on the input device.
        """
        for weight, bias in zip(self.weights, self.biases, strict=True):
            values = torch.relu(values @ weight.T + bias)
        return torch.clamp(values @ self.output + self.bias, -1, 1)


class TensorContactCorrection(nn.Module):
    """
    Provide batched point inference separately from the solver's float64 enclosures.

    Attributes:
        correction (ContactCorrection): Immutable portable scalar law supplying material routing and normalization.
        networks (nn.ModuleList): Frozen float32 point-inference modules transferable with the owning module.
    """

    correction: ContactCorrection
    networks: nn.ModuleList

    def __init__(self, correction: ContactCorrection) -> None:
        """
        Retain a validated law and copy its weights into transferable tensors.

        Args:
            correction (ContactCorrection): Shared, material-specific or constant correction.
        """
        super().__init__()
        self.correction = correction
        self.networks = nn.ModuleList(_ContactNetwork(weights) for weights in correction.weights)

    def forward(self, speeds: torch.Tensor, wall: torch.Tensor | None = None, *, base: float = 0.85) -> torch.Tensor:
        """
        Evaluate independent contact points without changing physical state or certifying intervals.

        Args:
            speeds (torch.Tensor): Finite float32 rows of incoming normal and signed tangent speed, in pixels/second.
            wall (torch.Tensor | None): Boolean material mask matching the row shape; required for pin-wall routing.
            base (float): Published base restitution, normally 0.85.

        Returns:
            torch.Tensor: Restitution per row on the same device, in zero through one.

        Raises:
            ValueError: If the final speed width or material mask is invalid.
        """
        if speeds.ndim < 2 or speeds.shape[-1] != 2:
            raise ValueError("Batched contact inference requires rows of two local speeds")
        if self.correction.kind == "constant":
            return torch.full_like(speeds[..., 0], max(0.0, min(1.0, base + self.correction.offset)))
        values = torch.stack((speeds[..., 0], torch.abs(speeds[..., 1])), dim=-1)
        values = torch.clamp(values / self.correction.speed_scale, 0, 4)
        residual = self.networks[0](values)
        if self.correction.kind == "pin-wall":
            if wall is None or wall.shape != speeds.shape[:-1] or wall.dtype != torch.bool or wall.device != speeds.device:
                raise ValueError("Pin-wall inference requires a matching boolean material mask on the input device")
            residual = torch.where(wall, self.networks[1](values), residual)
        return torch.clamp(base + self.correction.amplitude * residual, 0, 1)
