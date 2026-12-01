"""
Verify Gaussian field semantics, training-only initialization and portable inference.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from attrs import evolve
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.network import NetworkSpec, PathClassifier
from bouncemarket.learning.receptive_fields import receptive_initialization
from bouncemarket.learning.training import fit_model
from bouncemarket.learning.uncertainty import rounding_probability_bounds

from tests.support import analytic_round


def test_receptive_initialization_preserves_inputs_and_observed_support() -> None:
    """
    Cover only explicitly supplied fitting coordinates with distinct overlapping centers.

    Returns:
        None: Initialization is deterministic, preserves caller arrays and refuses insufficient independent locations.
    """
    coordinates = np.asarray([(x, y) for x in (0.1, 0.3, 0.7, 0.9) for y in (0.1, 0.5, 0.9)], dtype=np.float32)
    original = coordinates.copy()
    centers, widths = receptive_initialization(coordinates, 3, 7)
    repeated = receptive_initialization(coordinates[::-1], 3, 7)
    np.testing.assert_array_equal(centers, repeated[0])
    np.testing.assert_array_equal(widths, repeated[1])
    np.testing.assert_array_equal(coordinates, original)
    assert len({tuple(center) for center in centers.T}) == 3
    assert all(any(np.array_equal(center, observed) for observed in coordinates) for center in centers.T)
    assert np.all(np.exp(widths) > 0)
    with pytest.raises(ValueError, match="distinct training"):
        receptive_initialization(coordinates[:1], 3, 7)


def test_local_fields_match_an_independent_gaussian_oracle_and_rounding_box() -> None:
    """
    Check local activation, dense readout, trainable centers/widths and fixed-model rounding sensitivity.

    Returns:
        None: Independent Gaussian arithmetic matches logits and all corner perturbations stay inside the interval.
    """
    model = PathClassifier(7, FeatureSpec("position", 3), NetworkSpec((3, 2), "tanh", "adam", 0.02, "local-rbf"))
    centers = np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    weights = np.asarray([[0.4, -0.3], [0.2, 0.7], [-0.6, 0.1]], dtype=np.float32)
    with torch.no_grad():
        model.hidden_weight.copy_(torch.tensor(centers.T))
        model.hidden_bias.fill_(math.log(0.5))
        model.additional_weights[0].copy_(torch.tensor(weights))
        model.additional_biases[0].copy_(torch.tensor([0.1, -0.2]))
        model.output_weight.copy_(torch.tensor([[0.8], [-0.5]]))
        model.output_bias.fill_(0.15)
    point = np.asarray([[0.2, 0.4]], dtype=np.float32)
    gaussian = np.exp(-np.sum((point[:, None, :] - centers[None, :, :]) ** 2, axis=2) / (2 * 0.5**2))
    expected = np.tanh(gaussian @ weights + [0.1, -0.2]) @ np.asarray([0.8, -0.5]) + 0.15
    actual = model(torch.tensor(point))
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-6, atol=1e-7)
    actual.sum().backward()
    assert model.hidden_weight.grad is not None and bool(torch.any(model.hidden_weight.grad != 0))
    assert model.hidden_bias.grad is not None and bool(torch.any(model.hidden_bias.grad != 0))
    trajectory = analytic_round()
    frame = 20
    interval = rounding_probability_bounds(model, trajectory, frame)
    for dx in (-0.05, 0.05):
        for dy in (-0.05, 0.05):
            sample = trajectory.samples[frame]
            perturbed = evolve(
                trajectory,
                samples=(*trajectory.samples[:frame], evolve(sample, x=sample.x + dx, y=sample.y + dy), *trajectory.samples[frame + 1 :]),
            )
            assert interval.lower <= predict_probability(model, perturbed, frame) <= interval.upper
    with pytest.raises(ValueError, match="position-only"):
        PathClassifier(7, FeatureSpec("velocity", 3), model.network)


def test_fitted_local_fields_round_trip_without_default_promotion(tmp_path: Path) -> None:
    """
    Save learned local-field semantics with strict whole-drop provenance and restore exact forecasts.

    Args:
        tmp_path (Path): New portable model destination.

    Returns:
        None: The artifact retains its basis, centers, widths and actual CPU fitting metadata.
    """
    rounds = tuple(analytic_round(f"local-{index}", x=20 + index * 30) for index in range(4))
    path = tmp_path / "local.json"
    network = NetworkSpec((3, 2), "tanh", "adam", 0.02, "local-rbf")
    report = fit_model(rounds, path, specification=FeatureSpec("position", 3), network=network, epochs=2, device="cpu")
    model, identities = load_model(path, device="cpu")
    restored, _ = load_model(path, device="cpu")
    assert model.network == network and identities == tuple(item.round_id for item in rounds)
    assert report["training_device"] == "cpu" and report["training_dtype"] == "torch.float32"
    assert predict_probability(model, rounds[0], 20) == predict_probability(restored, rounds[0], 20)
    assert all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters())
