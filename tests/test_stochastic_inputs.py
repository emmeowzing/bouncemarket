"""
Verify that temporal/velocity comparisons retain causal observation cutoffs and portable parameter contracts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from attrs import evolve
from bouncemarket.learning.examples import training_cutoffs
from bouncemarket.learning.features import FeatureSpec, prefix_features
from bouncemarket.studies.stochastic.inputs import cutoffs, input_matrix, temporal_features
from bouncemarket.studies.stochastic.temporal import TemporalClassifier, fit_temporal, load_temporal, temporal_probabilities

from tests.support import analytic_round


def test_observed_windows_and_derivatives_ignore_every_future_frame() -> None:
    """
    Keep all feature variants identical after changing later positions and outcomes.

    Returns:
        None: Future changes cannot affect selected inputs and no true mechanical velocity is required.
    """
    trajectory = analytic_round()
    frame = trajectory.samples[20].frame
    altered = evolve(
        trajectory,
        samples=tuple(
            evolve(sample, x=sample.x + 10, y=sample.y - 10) if sample.frame > frame else sample for sample in trajectory.samples
        ),
        outcome="right",
        complete=False,
        incomplete_reason="Synthetic future-mutation counterexample",
    )
    np.testing.assert_array_equal(temporal_features(trajectory, frame, 16), temporal_features(altered, frame, 16))
    for kind in ("position", "velocity"):
        specification = FeatureSpec(kind, 3)
        np.testing.assert_array_equal(prefix_features(trajectory, frame, specification), prefix_features(altered, frame, specification))
    short = temporal_features(trajectory, trajectory.samples[1].frame, 16)
    assert np.all(short[:, :14] == 0) and np.all(short[3, -2:] == 1)
    assert short[2, -1] == 0 and short[2, -2] == pytest.approx(-1 / trajectory.fps)


def test_shared_cutoffs_keep_parent_ids_and_real_frame_timestamps() -> None:
    """
    Use identical physical cutoffs and preserve nonzero frame identities in training-prefix selection.

    Returns:
        None: Parent/depth ownership is common to every method and shifted timestamps remain causal.
    """
    trajectory = analytic_round()
    shifted = evolve(
        trajectory,
        samples=tuple(evolve(sample, frame=sample.frame + 100) for sample in trajectory.samples),
        complete=False,
        incomplete_reason="Synthetic shifted-frame prefix",
    )
    assert training_cutoffs(shifted) == tuple(frame + 100 for frame in training_cutoffs(trajectory))
    selected = cutoffs((trajectory,), (0.1, 0.5, 0.9))
    assert input_matrix("position", (trajectory,), selected, 16).shape == (3, 2)
    assert input_matrix("velocity", (trajectory,), selected, 16).shape == (3, 4)
    assert input_matrix("temporal", (trajectory,), selected, 16).shape == (3, 4, 16)
    with pytest.raises(ValueError, match="observed frame"):
        temporal_features(trajectory, -1, 16)
    with pytest.raises(ValueError, match="contiguous"):
        temporal_features(
            evolve(
                trajectory,
                samples=tuple(sample for sample in trajectory.samples if sample.frame != 19),
                complete=False,
                incomplete_reason="Synthetic observed-frame gap",
            ),
            20,
            16,
        )


def test_temporal_model_private_initialization_and_portable_fit(tmp_path: Path) -> None:
    """
    Fit only the supplied parents, retain actual hardware and restore every learned scalar.

    Args:
        tmp_path (Path): New model artifact destination.

    Returns:
        None: Private initialization preserves global RNG, all 1009 parameters round-trip, and probability forecasts match.
    """
    before = torch.random.get_rng_state().clone()
    first = TemporalClassifier(7, 16)
    second = TemporalClassifier(7, 16)
    assert sum(parameter.numel() for parameter in first.parameters()) == 1009
    assert torch.equal(torch.random.get_rng_state(), before)
    for left, right in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(left, right)
    rounds = tuple(analytic_round(f"temporal-{index}", x=50 + 50 * index) for index in range(4))
    path = tmp_path / "temporal.json"
    artifact = fit_temporal(rounds, path, seed=7, epochs=2, history_frames=16, device="cpu")
    loaded, repeated = load_temporal(path)
    assert repeated == artifact and artifact.training_device == "cpu" and artifact.training_dtype == "torch.float32"
    assert artifact.training_ids == tuple(item.round_id for item in rounds)
    selected = cutoffs(rounds, (0.5,))
    features = input_matrix("temporal", rounds, selected, 16)
    values = temporal_probabilities(loaded, features)
    assert values.shape == (4,) and np.all((0 < values) & (values < 1))
    np.testing.assert_array_equal(values, temporal_probabilities(load_temporal(path)[0], features))


def test_temporal_pooling_uses_the_beginning_of_the_declared_history() -> None:
    """
    Keep the full trailing window useful even though each local convolution has a shorter receptive field.

    Returns:
        None: A first-frame impulse contributes through the exact masked whole-window pooling oracle.
    """
    model = TemporalClassifier(7, 16)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.conv1_weight[0, 0, 2] = 1
        model.conv2_weight[0, 0, 2] = 1
        model.output_weight[0, 0] = 1
    features = torch.zeros((1, 4, 16))
    features[:, 3, :] = 1
    features[0, 0, 0] = 0.5
    actual = float(model.forward(features).detach()[0])
    assert actual == pytest.approx(float(np.tanh(np.tanh(0.5))) / 16)
