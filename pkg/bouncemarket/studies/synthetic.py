"""
Evaluate the classifier against independent synthetic reflecting trajectories.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch
from attrs import field, frozen, validators

if TYPE_CHECKING:
    from numpy.typing import NDArray
from bouncemarket.learning.devices import selected_device
from bouncemarket.learning.network import train_classifier

__all__ = ["StudyConfig", "StudyResult", "synthetic_paths", "run_study"]

_LOGGER = logging.getLogger(__name__)


@frozen
class StudyConfig:
    """
    Bound the reproducible offline workload.

    Attributes:
        seed (int): Nonnegative seed for data and parameter generators.
        train_samples (int): Number of independent training trajectories.
        test_samples (int): Number of independent held-out trajectories.
        epochs (int): Full-batch optimizer iterations.
    """

    seed: int = field(default=7, validator=[validators.instance_of(int), validators.ge(0), validators.le(2**32 - 2)])
    train_samples: int = field(default=1024, validator=[validators.instance_of(int), validators.ge(32), validators.le(100000)])
    test_samples: int = field(default=256, validator=[validators.instance_of(int), validators.ge(32), validators.le(100000)])
    epochs: int = field(default=100, validator=[validators.instance_of(int), validators.ge(1), validators.le(1000)])


@frozen
class StudyResult:
    """
    Retain evaluation evidence without serializing executable model objects.

    Attributes:
        source (str): Explicit synthetic generator identity.
        device (str): Device used for every tensor and model parameter.
        torch_version (str): Installed runtime version for replay context.
        numpy_version (str): Installed data-generator runtime version.
        config (StudyConfig): Complete workload and seed inputs.
        accuracy (float): Held-out fraction classified correctly.
        brier_score (float): Held-out mean squared probability error.
        baseline_brier_score (float): Error of a constant one-half forecast.
    """

    source: str
    device: str
    torch_version: str
    numpy_version: str
    config: StudyConfig
    accuracy: float
    brier_score: float
    baseline_brier_score: float = 0.25


def synthetic_paths(samples: int, seed: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Generate independent canonical-board drops and sample their first post-last-row states.

    Args:
        samples (int): Positive trajectory count.
        seed (int): Seed consumed only by this function's local NumPy generator.

    Returns:
        tuple[NDArray[np.float32], NDArray[np.float32]]: Normalized physical states and settled labels; a late offline control.

    Raises:
        ValueError: If the count or seed is invalid, or a simulated drop remains unresolved within the fixed horizon.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    from bouncemarket.game.layout import canonical_board
    from bouncemarket.physics.server.prior import LaunchPrior
    from bouncemarket.physics.server.solver import simulate_server

    board = canonical_board()
    prior = LaunchPrior(board.width)
    features = np.empty((samples, 4), dtype=np.float32)
    labels = np.empty(samples, dtype=np.float32)

    # Physical drops retain the real pins; the deliberately late prefix is a learnable pipeline control, not live evidence.
    for index in range(samples):
        random = np.random.default_rng(np.random.SeedSequence([seed, index]))
        trace = simulate_server(board, prior.start(int(random.integers(0, 2**53))))
        if not trace.landed:
            raise ValueError("Canonical synthetic control did not resolve within the fixed solver horizon")
        state = next((state for state in trace.states if state.y > board.last_row_y), trace.states[-1])
        features[index] = (state.x / board.width, state.y / board.height, state.vx / board.width, state.vy / board.height)
        labels[index] = float(trace.outcome == "right")
    return features, labels


def run_study(config: StudyConfig) -> StudyResult:
    """
    Train and evaluate on disjoint generated trajectories using the selected tensor backend.

    Args:
        config (StudyConfig): Immutable bounded workload and replay inputs.

    Returns:
        StudyResult: Held-out metrics, generator identity, and installed runtime versions.
    """
    device = selected_device()
    _LOGGER.info(
        "Starting %s study: train=%d test=%d epochs=%d", device.type.upper(), config.train_samples, config.test_samples, config.epochs
    )
    train_features, train_labels = synthetic_paths(config.train_samples, config.seed)
    test_features, test_labels = synthetic_paths(config.test_samples, config.seed + 1)
    x_test = torch.tensor(test_features, device=device)
    y_test = torch.tensor(test_labels, device=device)
    from bouncemarket.learning.features import FeatureSpec

    # This synthetic control defines four inputs independently of the active packaged model's two-input contract.
    model = train_classifier(
        train_features, train_labels, seed=config.seed, epochs=config.epochs, specification=FeatureSpec("velocity", 3), device=device.type
    )
    with torch.inference_mode():
        probability = torch.sigmoid(model.forward(x_test))
        accuracy = ((probability >= 0.5) == (y_test >= 0.5)).float().mean().item()
        brier = ((probability - y_test) ** 2).mean().item()
    _LOGGER.info("Completed %s study: accuracy=%.4f brier=%.4f", device.type.upper(), accuracy, brier)
    return StudyResult("canonical-board-late-prefix-v2", device.type, str(torch.__version__), np.__version__, config, accuracy, brier)
