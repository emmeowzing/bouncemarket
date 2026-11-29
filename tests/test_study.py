"""
Verify repeatability, independent evaluation, and explicit CPU execution.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from bouncemarket.studies.synthetic import StudyConfig, run_study, synthetic_paths
from hypothesis import given, settings
from hypothesis import strategies as st


@given(seed=st.integers(min_value=0, max_value=2**32 - 2), samples=st.integers(min_value=1, max_value=100))
# Real pin-collision solves have bounded work but exceed Hypothesis's default 200 ms; this checks replay laws, not speed.
@settings(max_examples=20, deadline=None)
def test_synthetic_replay(seed: int, samples: int) -> None:
    """
    Preserve deterministic shapes and binary labels across generated inputs.

    Args:
        seed (int): Generated nonnegative replay seed.
        samples (int): Generated bounded trajectory count.

    Returns:
        None: Shape, label domain, replay, and independence are asserted.
    """
    features, labels = synthetic_paths(samples, seed)
    repeated, outcomes = synthetic_paths(samples, seed)
    other, _ = synthetic_paths(samples, seed + 1)
    np.testing.assert_array_equal(features, repeated)
    np.testing.assert_array_equal(labels, outcomes)
    assert features.shape == (samples, 4)
    assert labels.shape == (samples,)
    assert set(labels.tolist()) <= {0.0, 1.0}
    assert not np.array_equal(features, other)


def test_study_replays_without_global_rng_mutation() -> None:
    """
    Learn a useful synthetic signal on CPU and preserve the caller's RNG state.

    Returns:
        None: Replay, held-out metrics, and global-state ownership are asserted.
    """
    torch.set_num_threads(1)
    before = torch.random.get_rng_state().clone()
    config = StudyConfig()
    first = run_study(config)
    second = run_study(config)
    assert first == second
    assert first.device == "cpu"
    assert first.source == "canonical-board-late-prefix-v2"
    assert first.accuracy > 0.85
    assert first.brier_score < first.baseline_brier_score
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("epochs", [0, 1001])
def test_workload_bounds(epochs: int) -> None:
    """
    Reject workloads outside the documented iteration budget.

    Args:
        epochs (int): Invalid epoch count.

    Returns:
        None: Invalid configuration is rejected before training.
    """
    with pytest.raises(ValueError):
        StudyConfig(epochs=epochs)


def test_empty_synthetic_workload() -> None:
    """
    Reject empty generation rather than reporting undefined metrics.

    Returns:
        None: A domain failure is asserted.
    """
    with pytest.raises(ValueError, match="positive"):
        synthetic_paths(0, 7)
