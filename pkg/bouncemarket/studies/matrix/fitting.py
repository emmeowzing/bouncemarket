"""
Fit the full predeclared real-data matrix and freeze artifact bindings before live evaluation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.learning.network import NetworkSpec
from bouncemarket.learning.training import fit_model
from bouncemarket.physics.calibration.fitting import calibrate
from bouncemarket.studies.live.boundary import boundary_method, boundary_strategies
from bouncemarket.studies.live.predictors import constant_method, neural_method, physical_method, server_method
from bouncemarket.studies.matrix.acquisition import utc_now
from bouncemarket.studies.matrix.records import FrozenMatrix, MatrixManifest, MethodBinding
from bouncemarket.studies.matrix.storage import progress, read_record, save_record, study_path

if TYPE_CHECKING:
    from bouncemarket.studies.live.predictors import ForecastMethod
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["feature_variants", "fit_matrix", "load_methods", "verify_frozen"]

_LOGGER = logging.getLogger(__name__)


def feature_variants() -> tuple[tuple[str, FeatureSpec], ...]:
    """
    Define the five existing causal neural input methods in stable order.

    Returns:
        tuple[tuple[str, FeatureSpec], ...]: Position and 3/9-frame velocity/acceleration methods.
    """
    return (("position", FeatureSpec("position", 3)),) + tuple(
        (f"{kind}-{window}", FeatureSpec(kind, window)) for kind in ("velocity", "acceleration") for window in (3, 9)
    )


def verify_frozen(root: Path, frozen: FrozenMatrix, rounds: tuple[Trajectory, ...]) -> None:
    """
    Verify exact training and model bindings before reuse or test collection.

    Args:
        root (Path): Owned study root.
        frozen (FrozenMatrix): Previously sealed matrix evidence.
        rounds (tuple[Trajectory, ...]): Current admitted training cohort.

    Returns:
        None: Confirms every learned artifact and the unchanged source cohort.

    Raises:
        ValueError: If source motion, membership or a fitted artifact changed.
    """
    if (
        dataset_fingerprint(rounds) != frozen.training_sha256
        or tuple(item.round_id for item in rounds) != frozen.training_ids
        or tuple(motion_fingerprint(item) for item in rounds) != frozen.training_motion
    ):
        raise ValueError("Frozen matrix training evidence changed; do not mix campaign generations")
    for binding in frozen.methods:
        if binding.model:
            path = study_path(root, binding.model)
            if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != binding.source_sha256:
                raise ValueError("A frozen matrix artifact changed before evaluation")


def fit_matrix(root: Path, manifest: MatrixManifest, rounds: tuple[Trajectory, ...], *, deadline: float) -> FrozenMatrix:
    """
    Fit every configured example, not a smaller internal split, before obtaining test labels.

    Args:
        root (Path): Owned campaign root.
        manifest (MatrixManifest): Choices made before acquiring the later test cohort.
        rounds (tuple[Trajectory, ...]): Exactly the required independent real training corpus.
        deadline (float): Overall monotonic deadline supplied by orchestration.

    Returns:
        FrozenMatrix: Complete neural matrix plus fitted physics, fixed server and neutral references.

    Raises:
        ValueError: If counts, resumed models, artifact bindings or fitting budgets differ.
    """
    settings = manifest.settings
    if len(rounds) != settings.training_rounds:
        raise ValueError("Matrix fitting requires the full predeclared independent training cohort first")
    total = len(feature_variants()) * len(settings.depths) * len(settings.seeds)
    frozen_path = root / "data/frozen-matrix.json"
    if frozen_path.exists():
        frozen = read_record(frozen_path, FrozenMatrix)
        if len(frozen.methods) != total + 7:
            raise ValueError("The frozen matrix is missing a required variation or reference")
        verify_frozen(root, frozen, rounds)
        return frozen
    training_digest = dataset_fingerprint(rounds)
    bindings = []
    training_ids = tuple(item.round_id for item in rounds)
    progress(root, "fitting", completed=0, target=total, at=utc_now())

    # Equal widths, optimizer budget and source rows isolate depth; seeds are replicated initialization, not new test samples.
    for label, features in feature_variants():
        for depth in settings.depths:
            network = NetworkSpec((settings.width,) * depth, settings.activation, settings.optimizer, settings.learning_rate)
            for seed in settings.seeds:
                if time.monotonic() >= deadline:
                    raise ValueError("Matrix budget expired during fitting; completed models remain available for explicit resumption")
                key = f"nn-{label}-d{depth:02d}-s{seed}"
                relative = f"data/models/{key}.json"
                path = root / relative
                if not path.exists():
                    fit_model(rounds, path, seed=seed, epochs=settings.epochs, specification=features, network=network)
                model, ids = load_model(path)
                payload = json.loads(path.read_bytes())
                if (
                    ids != training_ids
                    or model.network != network
                    or model.specification != features
                    or payload.get("seed") != seed
                    or payload.get("epochs") != settings.epochs
                    or payload.get("input_sha256") != training_digest
                    or payload.get("test_rounds") != []
                ):
                    raise ValueError("A resumed matrix model does not match the predeclared full-data fit")
                bindings.append(
                    MethodBinding(
                        key,
                        "neural",
                        relative,
                        hashlib.sha256(path.read_bytes()).hexdigest(),
                        features,
                        network,
                        seed,
                        model.layer_widths,
                        sum(parameter.numel() for parameter in model.parameters()),
                    )
                )
                progress(root, "fitting", completed=len(bindings), target=total, at=utc_now())

    parameters = root / "data/physics-fit.json"
    if not parameters.exists():
        _LOGGER.info("Fitting the physical reference on all %d training rounds", len(rounds))
        save_record(calibrate(rounds), parameters)
    physical = physical_method(parameters, rounds)
    if set(physical.training_ids) != set(training_ids):
        raise ValueError("Physical reference did not use the same full training cohort")
    bindings.append(MethodBinding(physical.key, "physics", "data/physics-fit.json", physical.source_sha256))
    server, neutral = server_method(), constant_method()
    bindings.extend((MethodBinding(server.key, "server", "", server.source_sha256), MethodBinding(neutral.key, "neutral", "", "")))
    for strategy in boundary_strategies():
        method = boundary_method(strategy)
        bindings.append(MethodBinding(method.key, "boundary", "", method.source_sha256, strategy=strategy))
    now = utc_now()
    frozen = FrozenMatrix(
        now,
        training_digest,
        training_ids,
        tuple(motion_fingerprint(item) for item in rounds),
        f"data/{now[:10]}/live",
        tuple(bindings),
    )
    save_record(frozen, frozen_path)
    _LOGGER.info("Froze %d methods before opening the live test stream", len(bindings))
    return frozen


def load_methods(root: Path, frozen: FrozenMatrix, rounds: tuple[Trajectory, ...]) -> tuple[ForecastMethod, ...]:
    """
    Restore only frozen artifacts and verify unfitted implementation bindings.

    Args:
        root (Path): Owned campaign root.
        frozen (FrozenMatrix): Complete pre-test method inventory.
        rounds (tuple[Trajectory, ...]): Exact physical fitting cohort for exclusion bindings.

    Returns:
        tuple[ForecastMethod, ...]: All methods in their fixed declared order.

    Raises:
        ValueError: If model or implementation digests differ from their pre-test bindings.
    """
    verify_frozen(root, frozen, rounds)
    methods = []
    for binding in frozen.methods:
        if binding.category == "neural":
            method = neural_method(study_path(root, binding.model), key=binding.key)
        elif binding.category == "physics":
            method = physical_method(study_path(root, binding.model), rounds)
        elif binding.category == "server":
            method = server_method()
        elif binding.category == "boundary":
            if binding.strategy is None:
                raise ValueError("A boundary matrix arm requires its explicit frozen strategy")
            method = boundary_method(binding.strategy)
        else:
            method = constant_method()
        if method.key != binding.key or method.source_sha256 != binding.source_sha256:
            raise ValueError("A matrix method differs from its frozen pre-test source binding")
        methods.append(method)
    return tuple(methods)
