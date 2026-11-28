"""
Apply a bounded shared contact correction without pin identities, time embeddings or hidden state.
"""

from __future__ import annotations

import math
from typing import Literal

from attrs import frozen

from bouncemarket.physics.server.bounds import Bounds

__all__ = ["ContactWeights", "ContactCorrection"]


def _clip(value: Bounds, lower: float, upper: float) -> Bounds:
    """
    Enclose a monotonic scalar clipping operation.

    Args:
        value (Bounds): Ordered input enclosure.
        lower (float): Inclusive lower output limit.
        upper (float): Inclusive upper output limit.

    Returns:
        Bounds: Clipped endpoints without inventing correlation between inputs.
    """
    return Bounds(max(lower, min(upper, value.lower)), max(lower, min(upper, value.upper)))


@frozen
class ContactWeights:
    """
    Freeze one two-input, one-to-four-ReLU, one-output contact network.

    Attributes:
        hidden (tuple[tuple[float, float], ...]): Two local-speed weights per hidden neuron, with one through four neurons.
        bias (tuple[float, ...]): Matching hidden biases.
        output (tuple[float, ...]): Matching output weights.
        output_bias (float): Single residual-output bias.
    """

    hidden: tuple[tuple[float, float], ...]
    bias: tuple[float, ...]
    output: tuple[float, ...]
    output_bias: float

    def __attrs_post_init__(self) -> None:
        """
        Admit a bounded five-through-seventeen-parameter finite architecture.

        Returns:
            None: Validates portable weights without importing a tensor runtime.

        Raises:
            ValueError: If the architecture or any scalar is invalid.
        """
        values = (*[value for row in self.hidden for value in row], *self.bias, *self.output, self.output_bias)
        if (
            not 1 <= len(self.hidden) <= 4
            or any(len(row) != 2 for row in self.hidden)
            or len(self.bias) != len(self.hidden)
            or len(self.output) != len(self.hidden)
            or any(not math.isfinite(value) or abs(value) > 100 for value in values)
        ):
            raise ValueError("Contact weights require a finite bounded 2-(1 through 4)-1 network")


@frozen
class ContactCorrection:
    """
    Correct the published normal restitution with the same small model at every contact and step.

    The two inputs are incoming normal speed and absolute tangent speed, normalized
    by a fixed scale. Geometry supplies the contact frame. No pin number, global
    coordinate, launch identity or timestep can select a learned connection.

    Attributes:
        kind (Literal["constant", "shared", "pin-wall"]): One scalar, one shared network, or two evidence-selected material networks.
        weights (tuple[ContactWeights, ...]): Empty for a scalar; one shared network or pin/wall networks in that order.
        offset (float): Fitted restitution offset for the non-neural scalar control; zero for networks.
        amplitude (float): Maximum absolute correction; fixed before fitting.
        speed_scale (float): Pixels/second represented by one local input unit.
    """

    kind: Literal["constant", "shared", "pin-wall"]
    weights: tuple[ContactWeights, ...] = ()
    offset: float = 0.0
    amplitude: float = 0.15
    speed_scale: float = 200.0

    def __attrs_post_init__(self) -> None:
        """
        Validate a bounded architecture whose parameter count is independent of board size.

        Returns:
            None: Rejects ambiguous material routing and unsupported coefficient ranges.

        Raises:
            ValueError: If settings or weight ownership do not match the declared correction.
        """
        count = {"constant": 0, "shared": 1, "pin-wall": 2}.get(self.kind)
        if (
            count is None
            or len(self.weights) != count
            or not math.isfinite(self.amplitude)
            or not 0 < self.amplitude <= 0.5
            or not math.isfinite(self.speed_scale)
            or not 1 <= self.speed_scale <= 1000
            or not math.isfinite(self.offset)
            or abs(self.offset) > self.amplitude
            or self.kind != "constant"
            and self.offset != 0
        ):
            raise ValueError("Use a bounded constant, shared or explicitly selected pin/wall contact correction")

    @property
    def parameter_count(self) -> int:
        """
        Count fitted scalars without multiplying them by pins, paths or timesteps.

        Returns:
            int: One for the scalar control or the actual shared/material-network scalar count, independent of pin count.
        """
        return 1 if self.kind == "constant" else sum(4 * len(item.hidden) + 1 for item in self.weights)

    @property
    def identity(self) -> bool:
        """
        Identify corrections that leave the exact published contact arithmetic unchanged.

        Returns:
            bool: True when the constant offset or all network output parameters are zero.
        """
        return self.offset == 0 if self.kind == "constant" else all(not any(item.output) and item.output_bias == 0 for item in self.weights)

    def coefficient(self, incoming: float, tangent: float, material: Literal["pin", "wall"], base: float) -> float:
        """
        Evaluate one passive bounded correction in the local contact frame.

        Args:
            incoming (float): Nonnegative incoming normal speed in pixels/second.
            tangent (float): Tangent speed in pixels/second; its sign does not select different weights.
            material (Literal["pin", "wall"]): Coarse physical class, used only by an admitted split model.
            base (float): Published normal restitution before correction.

        Returns:
            float: Restitution in zero through one; zero-output models return the exact base scalar.
        """
        if self.identity:
            return base
        if self.kind == "constant":
            return max(0.0, min(1.0, base + self.offset))
        weights = self.weights[int(material == "wall") if self.kind == "pin-wall" else 0]
        normal = max(0.0, min(4.0, incoming / self.speed_scale))
        along = min(4.0, abs(tangent) / self.speed_scale)
        hidden = [max(0.0, row[0] * normal + row[1] * along + bias) for row, bias in zip(weights.hidden, weights.bias, strict=True)]
        residual = sum(value * weight for value, weight in zip(hidden, weights.output, strict=True)) + weights.output_bias
        return max(0.0, min(1.0, base + self.amplitude * max(-1.0, min(1.0, residual))))

    def enclosure(self, incoming: Bounds, tangent: Bounds, material: Literal["pin", "wall"], base: float) -> Bounds:
        """
        Propagate all local-speed possibilities through the same piecewise-linear network.

        Args:
            incoming (Bounds): Nonnegative incoming normal-speed enclosure.
            tangent (Bounds): Signed tangent-speed enclosure.
            material (Literal["pin", "wall"]): Same coarse material routing as scalar inference.
            base (float): Fixed published restitution.

        Returns:
            Bounds: Outward arithmetic enclosure; probe agreement never certifies an entire cell.
        """
        if self.identity:
            return Bounds.point(base)
        if self.kind == "constant":
            return Bounds.point(self.coefficient(0.0, 0.0, material, base))
        weights = self.weights[int(material == "wall") if self.kind == "pin-wall" else 0]
        normal = _clip(incoming / Bounds.point(self.speed_scale), 0.0, 4.0)
        along = _clip(tangent.absolute() / Bounds.point(self.speed_scale), 0.0, 4.0)
        residual = Bounds.point(0.0)
        for row, bias, output in zip(weights.hidden, weights.bias, weights.output, strict=True):
            hidden = normal * Bounds.point(row[0]) + along * Bounds.point(row[1]) + Bounds.point(bias)
            relu = Bounds(max(0.0, hidden.lower), max(0.0, hidden.upper))
            residual = residual + relu * Bounds.point(output)
        residual = residual + Bounds.point(weights.output_bias)
        return _clip(Bounds.point(base) + Bounds.point(self.amplitude) * _clip(residual, -1.0, 1.0), 0.0, 1.0)
