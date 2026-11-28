"""
Train and retain CPU classifiers with whole-round held-out evidence.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cattrs
import torch

from bouncemarket.learning.datasets import split_rounds
from bouncemarket.learning.evaluation import evaluate_model
from bouncemarket.learning.examples import _rows
from bouncemarket.learning.features import DEFAULT_FEATURE_SPEC, FeatureSpec
from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, dataset_fingerprint, motion_fingerprint
from bouncemarket.learning.network import train_classifier
from bouncemarket.trajectories.records import Trajectory

__all__ = ["train_model"]

_LOGGER = logging.getLogger(__name__)


def train_model(
    rounds: tuple[Trajectory, ...],
    output: Path,
    *,
    seed: int = 7,
    epochs: int = 200,
    specification: FeatureSpec = DEFAULT_FEATURE_SPEC,
    required_training_ids: tuple[str, ...] = (),
    validation_ids: tuple[str, ...] | None = None,
) -> dict[str, object]:
    """
    Split by complete round, train on CPU, and save non-executable JSON model weights.

    Args:
        rounds (tuple[Trajectory, ...]): At least four unique complete examples.
        output (Path): New model JSON destination.
        seed (int): Explicit partition and parameter seed.
        epochs (int): Fixed training epochs, selected before held-out evaluation.
        specification (FeatureSpec): Derivative feature order and causal smoothing window.
        required_training_ids (tuple[str, ...]): Explicit development identities kept out of the validation partition.
        validation_ids (tuple[str, ...] | None): Fixed validation identities; None retains the original seeded split.

    Returns:
        dict[str, object]: Model metadata, exact partition identities, input digest, and held-out evidence.

    Raises:
        ValueError: If examples are incomplete, duplicate, or too few for a round-level split.
    """
    if len(rounds) < 4 or any(not trajectory.complete or len(trajectory.samples) < 3 for trajectory in rounds):
        raise ValueError("Training requires at least four complete measured rounds")
    if len({trajectory.round_id for trajectory in rounds}) != len(rounds):
        raise ValueError("Training round identities must be unique")
    training, testing = split_rounds(rounds, seed, required_training_ids=required_training_ids, validation_ids=validation_ids)
    features, labels = _rows(training, specification)
    _LOGGER.info("Training CPU model: %d rounds; holding out %d entire rounds", len(training), len(testing))
    model = train_classifier(features, labels, seed=seed, epochs=epochs, specification=specification)
    ids = tuple(trajectory.round_id for trajectory in training)
    model.training_fingerprints = tuple(motion_fingerprint(trajectory) for trajectory in training)
    model.training_fingerprint_contract = MOTION_FINGERPRINT_CONTRACT
    report: dict[str, object] = {
        "version": 3,
        "device": "cpu",
        "seed": seed,
        "epochs": epochs,
        "feature_contract": "causal-prefix-polynomial-v2",
        "features": cattrs.unstructure(specification),
        "network": cattrs.unstructure(model.network),
        "input_sha256": dataset_fingerprint(rounds),
        "torch_version": str(torch.__version__),
        "training_rounds": list(ids),
        "training_motion_sha256": list(model.training_fingerprints),
        "motion_fingerprint_contract": model.training_fingerprint_contract,
        "test_rounds": [trajectory.round_id for trajectory in testing],
        "required_training_rounds": list(required_training_ids),
        "fixed_validation_partition": validation_ids is not None,
        "weights": {name: value.tolist() for name, value in model.state_dict().items()},
        "evaluation": evaluate_model(model, testing, ids),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    _LOGGER.info("Saved CPU model with whole-round held-out evidence")
    return report
