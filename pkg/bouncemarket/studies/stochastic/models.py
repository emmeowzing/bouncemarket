"""
Fit predeclared causal-input models and score matched whole-drop cutoffs only after every model freezes.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.network import NetworkSpec
from bouncemarket.learning.training import fit_model
from bouncemarket.studies.stochastic.inputs import cutoffs, input_matrix
from bouncemarket.studies.stochastic.records import Forecast, Method, ModelRun, StudyPlan
from bouncemarket.studies.stochastic.storage import owned_path, write_record
from bouncemarket.studies.stochastic.temporal import fit_temporal, load_temporal, temporal_probabilities

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["methods", "fit_models", "forecast_partition"]

_LOGGER = logging.getLogger(__name__)


def methods(history_frames: int) -> tuple[Method, ...]:
    """
    Return fixed small-model input comparisons without fitting or examining outcomes.

    Args:
        history_frames (int): Declared trailing temporal observation window.

    Returns:
        tuple[Method, ...]: Position/velocity affine cascades and the causal temporal classifier, including every learned scalar.
    """
    return (
        Method("position", "Position MLP", 781, "Observed x/width,y/height; tanh widths 32,16,8,2; one probability logit"),
        Method("velocity", "Position + velocity MLP", 845, "Same MLP widths; x,y plus trailing-three-frame timestamped quadratic velocity"),
        Method(
            "temporal",
            "Temporal CNN",
            1009,
            f"Last {history_frames} observed frames; x,y,relative seconds,valid mask; "
            "two causal Conv1d/tanh stages and masked mean pooling",
        ),
    )


def fit_models(
    training: tuple[Trajectory, ...],
    plan: StudyPlan,
    output: Path,
    *,
    device: str,
    clock: Callable[[], float],
    cancelled: Callable[[], bool] | None = None,
) -> tuple[ModelRun, ...]:
    """
    Fit every declared initialization using only the same whole training partition.

    Args:
        training (tuple[Trajectory, ...]): Exact already admitted whole-drop fitting records.
        plan (StudyPlan): Pre-fit declarations and matching training identities.
        output (Path): Owned existing study root.
        device (str): Explicit fitting backend.
        clock (Callable[[], float]): Monotonic measurement supplied by orchestration.
        cancelled (Callable[[], bool] | None): Optional runtime cancellation signal between optimizer iterations.

    Returns:
        tuple[ModelRun, ...]: Exact model bytes and actual fitting-device receipts, with a frozen-model list published before evaluation.

    Raises:
        ValueError: If training membership or learned scalar count differs from the predeclared design.
    """
    if tuple(item.round_id for item in training) != plan.training_ids:
        raise ValueError("Causal-input model fitting requires the exact declared whole-drop training order")
    runs = []
    for method in plan.methods:
        for seed in plan.settings.seeds:
            _LOGGER.info("Fitting %s seed=%d parameters=%d", method.name, seed, method.parameters)
            path = output / "data" / f"model-{method.name}-{seed}.json"
            started = clock()
            if method.name == "temporal":
                artifact = fit_temporal(
                    training,
                    path,
                    seed=seed,
                    epochs=plan.settings.epochs,
                    history_frames=plan.settings.history_frames,
                    device=device,
                    cancelled=cancelled,
                )
                actual_device, dtype = artifact.training_device, artifact.training_dtype
                parameters = sum(len(item.values) for item in artifact.tensors)
            else:
                metadata = fit_model(
                    training,
                    path,
                    seed=seed,
                    epochs=plan.settings.epochs,
                    specification=FeatureSpec(method.name, 3),
                    network=NetworkSpec((32, 16, 8, 2), "tanh", "adam", 0.02),
                    device=device,
                    cancelled=cancelled,
                )
                actual_device, dtype = str(metadata["training_device"]), str(metadata["training_dtype"])
                model, identities = load_model(path, device="cpu")
                if identities != plan.training_ids:
                    raise ValueError("Fitted MLP changed its exact training exclusion membership")
                parameters = sum(parameter.numel() for parameter in model.parameters())
            if parameters != method.parameters:
                raise ValueError("Fitted model scalar count differs from its predeclared architecture")
            runs.append(
                ModelRun(
                    method.name,
                    seed,
                    f"data/{path.name}",
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    parameters,
                    clock() - started,
                    actual_device,
                    dtype,
                )
            )
    frozen = tuple(runs)
    write_record(frozen, output / "data/frozen-models.json", pretty=True)
    _LOGGER.info("Froze all %d model artifacts before any validation or outer-test forecast", len(frozen))
    return frozen


def forecast_partition(rounds: tuple[Trajectory, ...], plan: StudyPlan, runs: tuple[ModelRun, ...], output: Path) -> tuple[Forecast, ...]:
    """
    Batch matched causal observations through frozen CPU artifacts without changing any weights.

    Args:
        rounds (tuple[Trajectory, ...]): Explicit held-out whole-drop partition.
        plan (StudyPlan): Fixed methods, physical checkpoints and fitting exclusions.
        runs (tuple[ModelRun, ...]): Complete frozen model/hash list.
        output (Path): Owned retained model root.

    Returns:
        tuple[Forecast, ...]: One probability per parent/checkpoint/fixed initialization with shared cutoff ownership.

    Raises:
        ValueError: If held-out ownership, frozen model bytes or declared model family differs.
    """
    identities = tuple(item.round_id for item in rounds)
    if set(identities) & set(plan.training_ids) or len(set(identities)) != len(identities):
        raise ValueError("Causal-input forecasts must exclude every original whole training drop")
    selected = cutoffs(rounds, plan.settings.checkpoints)
    result: list[Forecast] = []
    for method in plan.methods:
        features = input_matrix(method.name, rounds, selected, plan.settings.history_frames)
        for run in (run for run in runs if run.method == method.name):
            path = owned_path(output, run.path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != run.sha256:
                raise ValueError("Frozen input-comparison model changed before held-out evaluation")
            if method.name == "temporal":
                temporal, _ = load_temporal(path)
                probabilities = temporal_probabilities(temporal, features)
            else:
                model, _ = load_model(path, device="cpu")
                if model.specification != FeatureSpec(method.name, 3):
                    raise ValueError("Loaded MLP does not preserve its declared observed-input contract")
                with torch.inference_mode():
                    probabilities = np.asarray(
                        torch.sigmoid(model.forward(torch.tensor(features, device="cpu", dtype=torch.float32))), dtype=np.float64
                    )
            result.extend(
                Forecast(method.name, run.seed, item.parent_id, item.depth, item.frame, float(probability), item.outcome_right)
                for item, probability in zip(selected, probabilities, strict=True)
            )
    _LOGGER.info("Saved matched frozen forecasts for %d held-out whole drops", len(rounds))
    return tuple(result)
