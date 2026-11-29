"""
Apply a bounded shared contact correction without pin identities, time embeddings or hidden state.
"""

from __future__ import annotations

import math
from typing import Literal

from attrs import frozen

from bouncemarket.physics.server.bounds import Bounds

__all__ = ["DenseContactLayer", "ContactWeights", "ContactCorrection"]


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
class DenseContactLayer:
    """
    Retain one bounded portable hidden contact layer without a tensor-runtime dependency.

    Attributes:
        weights (tuple[tuple[float, ...], ...]): One row per output neuron, with a common positive input width.
        bias (tuple[float, ...]): One finite bias per output neuron.
    """

    weights: tuple[tuple[float, ...], ...]
    bias: tuple[float, ...]

    def __attrs_post_init__(self) -> None:
        """
        Reject inconsistent, oversized or nonfinite dense-layer scalars.

        Returns:
            None: Validates one-through-64 input/output neurons and bounded finite values.

        Raises:
            ValueError: If shape ownership or any fitted scalar is outside the supported domain.
        """
        values = (*[value for row in self.weights for value in row], *self.bias)
        if (
            not 1 <= len(self.weights) <= 64
            or len(self.bias) != len(self.weights)
            or any(not 1 <= len(row) <= 64 or len(row) != len(self.weights[0]) for row in self.weights)
            or any(type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 100 for value in values)
        ):
            raise ValueError("Dense contact layers require common bounded input width, matching biases and finite scalars")


@frozen
class ContactWeights:
    """
    Freeze a bounded two-input, one-through-ten-hidden-layer ReLU contact network with one residual output.

    Attributes:
        hidden (tuple[tuple[float, float], ...]): Two local-speed weights per first hidden neuron, with one through 64 neurons.
        bias (tuple[float, ...]): Matching hidden biases.
        output (tuple[float, ...]): One output weight per final hidden neuron.
        output_bias (float): Single residual-output bias.
        additional (tuple[DenseContactLayer, ...]): Zero through nine additional hidden layers in execution order.
            An empty tuple preserves the existing five-through-seventeen-parameter formats and arithmetic.
    """

    hidden: tuple[tuple[float, float], ...]
    bias: tuple[float, ...]
    output: tuple[float, ...]
    output_bias: float
    additional: tuple[DenseContactLayer, ...] = ()

    def __attrs_post_init__(self) -> None:
        """
        Admit finite portable layers while preserving the existing shallow weight layout.

        Returns:
            None: Validates portable weights without importing a tensor runtime.

        Raises:
            ValueError: If the architecture or any scalar is invalid.
        """
        values = (*[value for row in self.hidden for value in row], *self.bias, *self.output, self.output_bias)
        if (
            not 1 <= len(self.hidden) <= 64
            or any(len(row) != 2 for row in self.hidden)
            or len(self.bias) != len(self.hidden)
            or len(self.additional) > 9
            or len(self.output) != (len(self.additional[-1].bias) if self.additional else len(self.hidden))
            or any(type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 100 for value in values)
        ):
            raise ValueError("Contact weights require a finite bounded two-input, one-output network")
        previous = len(self.hidden)
        for layer in self.additional:
            if any(len(row) != previous for row in layer.weights):
                raise ValueError("Every additional contact layer must consume the preceding layer's complete output")
            previous = len(layer.bias)

    @property
    def hidden_layers(self) -> tuple[int, ...]:
        """
        Expose the exact hidden shape independently of the physical board.

        Returns:
            tuple[int, ...]: First and additional hidden widths in execution order.
        """
        return (len(self.hidden), *(len(layer.bias) for layer in self.additional))

    @property
    def parameter_count(self) -> int:
        """
        Count actual portable weights and biases across every hidden layer and the residual head.

        Returns:
            int: Exact learned-scalar count, including the output bias.
        """
        return (
            3 * len(self.hidden)
            + sum(sum(len(row) for row in layer.weights) + len(layer.bias) for layer in self.additional)
            + len(self.output)
            + 1
        )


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
        return 1 if self.kind == "constant" else sum(item.parameter_count for item in self.weights)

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
        for layer in weights.additional:
            hidden = [
                max(0.0, math.fsum(value * weight for value, weight in zip(hidden, row, strict=True)) + bias)
                for row, bias in zip(layer.weights, layer.bias, strict=True)
            ]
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
        nodes = []
        for row, bias in zip(weights.hidden, weights.bias, strict=True):
            hidden = normal * Bounds.point(row[0]) + along * Bounds.point(row[1]) + Bounds.point(bias)
            nodes.append(Bounds(max(0.0, hidden.lower), max(0.0, hidden.upper)))
        for layer in weights.additional:
            following = []
            for dense_row, bias in zip(layer.weights, layer.bias, strict=True):
                value = Bounds.point(bias)
                for node, weight in zip(nodes, dense_row, strict=True):
                    value = value + node * Bounds.point(weight)
                following.append(Bounds(max(0.0, value.lower), max(0.0, value.upper)))
            nodes = following
        residual = Bounds.point(0.0)
        for node, output in zip(nodes, weights.output, strict=True):
            residual = residual + node * Bounds.point(output)
        residual = residual + Bounds.point(weights.output_bias)
        return _clip(Bounds.point(base) + Bounds.point(self.amplitude) * _clip(residual, -1.0, 1.0), 0.0, 1.0)
