"""
Propagate an explicit coordinate-rounding box through a frozen causal classifier without estimating parameter uncertainty.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import TYPE_CHECKING

import numpy as np
from attrs import frozen
from scipy.special import expit

from bouncemarket.learning.features import prefix_features
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.receptive_fields import LOG_WIDTH_MAX, LOG_WIDTH_MIN

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["ProbabilityBounds", "rounding_probability_bounds"]


@frozen
class ProbabilityBounds:
    """
    Separate a fixed NN's conditional input-rounding sensitivity from statistical calibration.

    Attributes:
        probability_right (float): Original float32 classifier output, unchanged by the interval calculation.
        lower (float): Conservative box-propagated lower probability under the stated coordinate rounding.
        upper (float): Corresponding upper probability.
        quantization_pixels (float): Assumed full rounding step; each coordinate varies by half this amount.
    """

    probability_right: float
    lower: float
    upper: float
    quantization_pixels: float


def _feature_radius(trajectory: Trajectory, frame: int, model: PathClassifier, quantization: float) -> NDArray[np.float64]:
    """
    Bound each causal feature's response to independent coordinate rounding.

    Args:
        trajectory (Trajectory): Contiguous prefix source; later samples are excluded.
        frame (int): Last observed frame.
        model (PathClassifier): Frozen feature order and derivative-window contract.
        quantization (float): Full coordinate-rounding step in pixels.

    Returns:
        NDArray[np.float64]: Feature-box radii in normalized signature order.
    """
    scale = np.asarray((trajectory.board.width, trajectory.board.height), dtype=np.float64)
    radius = quantization / 2 / scale
    if model.specification.kind == "position":
        return radius
    end = bisect_right(trajectory.samples, frame, key=lambda sample: sample.frame)
    selected = trajectory.samples[max(0, end - model.specification.window) : end]
    times = np.asarray([(sample.frame - frame) / trajectory.fps for sample in selected], dtype=np.float64)

    # The polynomial fit is linear in measured coordinates. Include the shared subtraction of the last position.
    coefficients = np.polynomial.polynomial.polyfit(times, np.eye(len(selected)), 2)
    coefficients[:, -1] -= np.sum(coefficients, axis=1)
    velocity = quantization / 2 * np.sum(np.abs(coefficients[1])) / scale
    if model.specification.kind == "velocity":
        return np.concatenate((radius, velocity))
    acceleration = quantization * np.sum(np.abs(coefficients[2])) / scale
    return np.concatenate((radius, velocity, acceleration))


def _linear_bounds(
    lower: NDArray[np.float64], upper: NDArray[np.float64], weight: NDArray[np.float64], bias: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Enclose an affine layer while allowing for float32 accumulation and independent input-box coordinates.

    Args:
        lower (NDArray[np.float64]): Ordered lower input values.
        upper (NDArray[np.float64]): Ordered upper input values.
        weight (NDArray[np.float64]): Frozen input-by-output weights.
        bias (NDArray[np.float64]): Frozen output biases.

    Returns:
        tuple[NDArray[np.float64], NDArray[np.float64]]: Lower and upper output boxes, widened for float32 arithmetic.
    """
    positive, negative = np.maximum(weight, 0), np.minimum(weight, 0)
    with np.errstate(over="ignore", invalid="ignore"):
        low = lower @ positive + upper @ negative + bias
        high = upper @ positive + lower @ negative + bias
        magnitude = np.maximum(np.abs(lower), np.abs(upper)) @ np.abs(weight) + np.abs(bias) + 1
        padding = 4 * np.finfo(np.float32).eps * (len(lower) + 2) * magnitude
        low, high = low - padding, high + padding
    invalid = np.isnan(low) | np.isnan(high)
    return np.where(invalid, -np.inf, low), np.where(invalid, np.inf, high)


def rounding_probability_bounds(
    model: PathClassifier, trajectory: Trajectory, frame: int, *, quantization: float = 0.1
) -> ProbabilityBounds:
    """
    Bound input-rounding sensitivity through the existing fixed network without changing its point forecast.

    Args:
        model (PathClassifier): Caller-owned CPU classifier with fixed weights and feature settings.
        trajectory (Trajectory): Original measured round; only the selected prefix is admitted.
        frame (int): Last observed frame used by both the original probability and the bounds.
        quantization (float): Full coordinate-rounding step, greater than zero and at most ten pixels.

    Returns:
        ProbabilityBounds: Conditional feature-box interval, not a calibrated confidence interval or a formal floating-point proof.
            Tanh and ReLU use monotonic bounds; GELU uses its conservative product range because it is not monotonic.

    Raises:
        ValueError: If the rounding assumption or causal feature prefix is invalid.
    """
    if not math.isfinite(quantization) or not 0 < quantization <= 10:
        raise ValueError("Use a finite coordinate-rounding step greater than zero and at most ten pixels")
    features = prefix_features(trajectory, frame, model.specification).astype(np.float64)
    radius = _feature_radius(trajectory, frame, model, quantization)
    padding = 4 * np.finfo(np.float32).eps * (np.abs(features) + radius + 1)
    lower, upper = features - radius - padding, features + radius + padding
    layers = (
        (model.hidden_weight, model.hidden_bias),
        *tuple(zip(model.additional_weights, model.additional_biases, strict=True)),
        (model.output_weight, model.output_bias),
    )
    if model.network.input_basis == "local-rbf":
        centers = np.asarray(model.hidden_weight.detach().tolist(), dtype=np.float64)
        logs = np.clip(np.asarray(model.hidden_bias.detach().tolist(), dtype=np.float64), LOG_WIDTH_MIN, LOG_WIDTH_MAX)
        low_delta, high_delta = lower[:, None] - centers, upper[:, None] - centers
        nearest = np.where((low_delta <= 0) & (high_delta >= 0), 0.0, np.minimum(low_delta**2, high_delta**2))
        farthest = np.maximum(low_delta**2, high_delta**2)
        inverse_variance = np.exp(-2 * logs)
        lower = np.exp(-0.5 * np.sum(farthest, axis=0) * inverse_variance)
        upper = np.exp(-0.5 * np.sum(nearest, axis=0) * inverse_variance)
        widening = 16 * np.finfo(np.float32).eps * (upper + 1)
        lower, upper = np.maximum(0, lower - widening), np.minimum(1, upper + widening)
        layers = layers[1:]

    # Frozen weights are read into local arrays. No RNG, model mutation or future observation enters the propagation.
    for index, (weight, bias) in enumerate(layers):
        weights = np.asarray(weight.detach().tolist(), dtype=np.float64)
        biases = np.asarray(bias.detach().tolist(), dtype=np.float64)
        lower, upper = _linear_bounds(lower, upper, weights, biases)
        if index < len(layers) - 1:
            if model.network.activation == "tanh":
                lower, upper = np.tanh(lower), np.tanh(upper)
            elif model.network.activation == "relu":
                lower, upper = np.maximum(lower, 0), np.maximum(upper, 0)
            else:
                # For GELU(x) = x Phi(x), 0 <= Phi(x) <= 1 encloses every sign without assuming monotonicity.
                lower, upper = np.minimum(lower, 0), np.maximum(upper, 0)
    probability = predict_probability(model, trajectory, frame)
    epsilon = float(np.finfo(np.float32).eps)
    low = max(0.0, min(probability, float(expit(lower[0])) - 4 * epsilon))
    high = min(1.0, max(probability, float(expit(upper[0])) + 4 * epsilon))
    return ProbabilityBounds(probability, low, high, quantization)
