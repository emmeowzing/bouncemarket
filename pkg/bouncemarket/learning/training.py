"""
Train device-selected classifiers and retain portable whole-round held-out evidence.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import torch

from bouncemarket.learning.datasets import split_rounds
from bouncemarket.learning.evaluation import evaluate_model
from bouncemarket.learning.examples import _rows
from bouncemarket.learning.features import DEFAULT_FEATURE_SPEC, FeatureSpec
from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, dataset_fingerprint, motion_fingerprint
from bouncemarket.learning.limits import MAX_MODEL_BYTES
from bouncemarket.learning.network import train_classifier
from bouncemarket.storage import publish_bytes
from bouncemarket.trajectories.records import Trajectory

if TYPE_CHECKING:
    from bouncemarket.learning.network import NetworkSpec, PathClassifier

__all__ = ["train_model", "fit_model"]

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
    network: NetworkSpec | None = None,
) -> dict[str, object]:
    """
    Split by complete round, train on the selected backend, and save non-executable JSON model weights.

    Args:
        rounds (tuple[Trajectory, ...]): At least four unique complete examples.
        output (Path): New model JSON destination.
        seed (int): Explicit partition and parameter seed.
        epochs (int): Fixed training epochs, selected before held-out evaluation.
        specification (FeatureSpec): Derivative feature order and causal smoothing window.
        required_training_ids (tuple[str, ...]): Explicit development identities kept out of the validation partition.
        validation_ids (tuple[str, ...] | None): Fixed validation identities; None retains the original seeded split.
        network (NetworkSpec | None): Explicit hidden widths and optimizer; None retains the editable static defaults.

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
    return _fit_partition(
        rounds,
        training,
        testing,
        output,
        seed=seed,
        epochs=epochs,
        specification=specification,
        network=network,
        required_training_ids=required_training_ids,
        fixed_validation=validation_ids is not None,
    )


def fit_model(
    rounds: tuple[Trajectory, ...],
    output: Path,
    *,
    seed: int = 7,
    epochs: int = 200,
    specification: FeatureSpec = DEFAULT_FEATURE_SPEC,
    network: NetworkSpec | None = None,
    device: str | None = None,
    cancelled: Callable[[], bool] | None = None,
    initial_model: PathClassifier | None = None,
) -> dict[str, object]:
    """
    Fit every selected training round for an explicitly separate future evaluation.

    Cooperative runtime cancellation propagates InterruptedError without publishing a partial model.

    Args:
        rounds (tuple[Trajectory, ...]): At least four unique complete training trajectories.
        output (Path): New safe JSON model destination.
        seed (int): Explicit private CPU initialization seed.
        epochs (int): Fixed optimization budget chosen before collecting the test cohort.
        specification (FeatureSpec): Causal feature contract.
        network (NetworkSpec | None): Explicit architecture and optimizer; None snapshots the static defaults.
        device (str | None): Explicit training backend, or None for the central process selection.
        cancelled (Callable[[], bool] | None): Optional cooperative cancellation between optimizer steps.
        initial_model (PathClassifier | None): Matching adopted weights copied before fitting; optimizer state starts fresh.

    Returns:
        dict[str, object]: Frozen model metadata with every input in training and evaluation explicitly unavailable.

    Raises:
        ValueError: If examples are incomplete, repeated, or too few.
    """
    if (
        len(rounds) < 4
        or any(not item.complete or len(item.samples) < 3 for item in rounds)
        or len({item.round_id for item in rounds}) != len(rounds)
        or len({motion_fingerprint(item) for item in rounds}) != len(rounds)
    ):
        raise ValueError("Full fitting requires four or more unique complete independent training rounds")
    return _fit_partition(
        rounds,
        rounds,
        (),
        output,
        seed=seed,
        epochs=epochs,
        specification=specification,
        network=network,
        device=device,
        cancelled=cancelled,
        initial_model=initial_model,
    )


def _fit_partition(
    rounds: tuple[Trajectory, ...],
    training: tuple[Trajectory, ...],
    testing: tuple[Trajectory, ...],
    output: Path,
    *,
    seed: int,
    epochs: int,
    specification: FeatureSpec,
    network: NetworkSpec | None,
    required_training_ids: tuple[str, ...] = (),
    fixed_validation: bool = False,
    device: str | None = None,
    cancelled: Callable[[], bool] | None = None,
    initial_model: PathClassifier | None = None,
) -> dict[str, object]:
    """
    Fit and exclusively retain one already admitted whole-round partition.

    Args:
        rounds (tuple[Trajectory, ...]): Complete input inventory whose digest binds the fit.
        training (tuple[Trajectory, ...]): Admitted training partition.
        testing (tuple[Trajectory, ...]): Independent validation partition, or empty for future testing.
        output (Path): New JSON destination.
        seed (int): Private initialization seed.
        epochs (int): Fixed optimizer iterations.
        specification (FeatureSpec): Causal feature contract.
        network (NetworkSpec | None): Explicit network or static default selection.
        required_training_ids (tuple[str, ...]): Required original training identities.
        fixed_validation (bool): Whether validation membership was explicitly frozen.
        device (str | None): Explicit training backend override.
        cancelled (Callable[[], bool] | None): Optional runtime cancellation check.
        initial_model (PathClassifier | None): Optional matching checkpoint whose tensors remain caller-owned and unchanged.

    Returns:
        dict[str, object]: Model weights, source bindings, architecture and available validation evidence.

    Raises:
        ValueError: If the fitted weights exceed the portable model's bounded byte budget.
        InterruptedError: If cancellation prevents publication of the completed fit.
    """
    features, labels = _rows(training, specification)
    _LOGGER.info("Training classifier: %d rounds; holding out %d entire rounds", len(training), len(testing))
    model = train_classifier(
        features,
        labels,
        seed=seed,
        epochs=epochs,
        specification=specification,
        network=network,
        device=device,
        cancelled=cancelled,
        initial_model=initial_model,
    )
    ids = tuple(trajectory.round_id for trajectory in training)
    model.training_fingerprints = tuple(motion_fingerprint(trajectory) for trajectory in training)
    model.training_fingerprint_contract = MOTION_FINGERPRINT_CONTRACT
    report: dict[str, object] = {
        "version": 3,
        "device": "cpu",
        "training_device": model.output_bias.device.type,
        "training_dtype": str(model.output_bias.dtype),
        "seed": seed,
        "epochs": epochs,
        "initialization": (
            "copied checkpoint weights; fresh optimizer"
            if initial_model is not None
            else "training-only farthest-point local centers and overlapping widths; privately seeded affine weights"
            if model.network.input_basis == "local-rbf"
            else "private seeded weights"
        ),
        "feature_contract": "causal-prefix-polynomial-v2",
        "features": cattrs.unstructure(specification),
        "network": cattrs.unstructure(model.network),
        "layer_widths": list(model.layer_widths),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "input_sha256": dataset_fingerprint(rounds),
        "torch_version": str(torch.__version__),
        "training_rounds": list(ids),
        "training_motion_sha256": list(model.training_fingerprints),
        "motion_fingerprint_contract": model.training_fingerprint_contract,
        "test_rounds": [trajectory.round_id for trajectory in testing],
        "required_training_rounds": list(required_training_ids),
        "fixed_validation_partition": fixed_validation,
        "weights": {name: value.detach().cpu().tolist() for name, value in model.state_dict().items()},
        "evaluation": evaluate_model(model, testing, ids) if testing else None,
        "evaluation_scope": "whole-round validation" if testing else "not evaluated; separate future test cohort required",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # A cancelled fit must not leave a partial model, and every published model must fit its loader's byte budget.
    data = json.dumps(report, indent=2, allow_nan=False).encode() + b"\n"
    if cancelled is not None and cancelled():
        raise InterruptedError("Classifier publication cancelled")
    if len(data) > MAX_MODEL_BYTES:
        raise ValueError("Trained model exceeds the portable JSON byte budget")
    publish_bytes(data, output)
    _LOGGER.info("Saved portable model with whole-round held-out evidence")
    return report
