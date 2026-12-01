"""
Freeze two tiny-neural roles on retained development partitions before an exploratory outer-test comparison.
"""

from __future__ import annotations

import hashlib
import logging
import math
import platform
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from attrs import evolve

from bouncemarket.game.layout import require_canonical_layout
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.devices import execution_metadata
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.learning.network import NetworkSpec
from bouncemarket.learning.training import fit_model
from bouncemarket.studies.minimal.records import ClassifierDefinition, MinimalReport, MinimalSettings, StandaloneTrace
from bouncemarket.studies.minimal.scoring import classification_metrics, classify_rounds, contact_metrics
from bouncemarket.studies.models.metrics import probability_trace
from bouncemarket.studies.models.uncertainty import calibration_reference, trace_uncertainty
from bouncemarket.studies.necessity.fitting import contact_examples, contact_losses, fit_controls
from bouncemarket.studies.necessity.storage import read_report, write_record
from bouncemarket.trajectories.serialization import load_trajectory
from bouncemarket.visualization.provenance import source_digests

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["run_minimal_study", "runtime_digests"]

_LOGGER = logging.getLogger(__name__)


def runtime_digests() -> dict[str, str]:
    """
    Bind every fit, measurement and interval implementation used by this small follow-up.

    Returns:
        dict[str, str]: Portable package-relative source digests, without local paths.
    """
    return source_digests(
        (
            "studies/minimal/records.py",
            "studies/minimal/operations.py",
            "studies/minimal/scoring.py",
            "studies/minimal/rendering.py",
            "studies/necessity/fitting.py",
            "studies/necessity/records.py",
            "studies/necessity/statistics.py",
            "studies/uncertainty.py",
            "learning/network.py",
            "learning/kernels.py",
            "learning/devices.py",
            "learning/training.py",
            "learning/examples.py",
            "learning/features.py",
            "learning/inference.py",
            "learning/uncertainty.py",
            "studies/models/metrics.py",
            "studies/models/uncertainty.py",
            "visualization/uncertainty.py",
            "learning/fingerprints.py",
            "physics/server/contact.py",
            "physics/server/bounds.py",
            "physics/calibration/impacts.py",
            "trajectories/kinematics.py",
            "trajectories/serialization.py",
            "visualization/style.py",
        )
    )


def run_minimal_study(
    source: Path,
    output: Path,
    settings: MinimalSettings,
    *,
    source_revision: str,
    timestamp: Callable[[], str],
    max_bytes: int = 256 * 1024**2,
) -> MinimalReport:
    """
    Fit tiny standalone classifiers and a separate local contact NN on the original whole-drop partitions.

    Args:
        source (Path): Prior retained necessity-report.json with owned data/rounds source copies.
        output (Path): New empty study directory; no original evidence is overwritten.
        settings (MinimalSettings): Fixed tiny-capacity, cutoff and uncertainty choices.
        source_revision (str): Committed checkout revision selected by the CLI boundary.
        timestamp (Callable[[], str]): Actual UTC clock, resolved only at orchestration boundaries.
        max_bytes (int): Aggregate owned round-source byte budget.

    Returns:
        MinimalReport: Exploratory follow-up with frozen five/seven/nine-parameter classifiers and one separate five-parameter contact law.

    Raises:
        ValueError: If source ownership, hashes, partitions, data domain or output state is invalid.
    """
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new empty minimal-neural study directory")
    prior = read_report(source)
    synthetic = any(item.source == "synthetic" for item in prior.specification.sources)
    if synthetic and (not settings.allow_synthetic or any(item.source != "synthetic" for item in prior.specification.sources)):
        raise ValueError("Keep real minimal-neural studies separate from explicitly admitted all-synthetic controls")
    if not 12 <= len(prior.specification.sources) <= 1000 or not 1 <= max_bytes <= 2 * 1024**3:
        raise ValueError("Use a bounded retained whole-drop source and an explicit aggregate byte budget")
    partitions: dict[str, list[Trajectory]] = {"training": [], "validation": [], "test": []}
    total = 0
    root = source.parent / "rounds"
    for binding in prior.specification.sources:
        path = root / f"round-{binding.round_id}.json"
        if path.is_symlink() or not path.is_file() or path.resolve().parent != root.resolve():
            raise ValueError("Minimal-neural source records must be regular owned round files")
        total += path.stat().st_size
        if total > max_bytes or hashlib.sha256(path.read_bytes()).hexdigest() != binding.record_sha256:
            raise ValueError("Retained minimal-neural source exceeded its byte budget or changed its exact record binding")
        trajectory = load_trajectory(path)
        if (
            trajectory.source != binding.source
            or trajectory.round_id != binding.round_id
            or trajectory.fps != 60
            or motion_fingerprint(trajectory) != binding.motion_sha256
        ):
            raise ValueError("Minimal-neural follow-up requires the original 60 Hz source motion and acquisition labels")
        require_canonical_layout(trajectory.board)
        partitions[binding.partition].append(trajectory)
    training, validation, testing = (tuple(partitions[key]) for key in ("training", "validation", "test"))
    if min(len(training), len(validation), len(testing)) < 4:
        raise ValueError("Retain at least four independent drops in every original partition")
    created = timestamp()
    bundle = runtime_digests()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    write_record(
        {
            "settings": settings,
            "prior_specification": prior.specification,
            "prior_report_sha256": source_hash,
            "source_revision": source_revision,
            "runtime_sha256": bundle,
            "created_utc": created,
        },
        output / "data/specification.json",
    )
    development = (*training, *validation)
    development_prior = sum(item.outcome == "right" for item in development) / len(development)
    training_prior = sum(item.outcome == "right" for item in training) / len(training)
    definitions = []
    models: dict[str, PathClassifier] = {}
    network = NetworkSpec((1,), "tanh", "adam", 0.02)

    # Each standalone model is an outcome classifier with no physics or contact correction, differing only in its causal input order.
    for key, features in (
        ("position", FeatureSpec("position", 3)),
        ("velocity", FeatureSpec("velocity", 3)),
        ("acceleration", FeatureSpec("acceleration", 3)),
    ):
        _LOGGER.info("Fitting one-neuron standalone %s classifier on original training drops", key)
        selection_path = output / "data" / f"validation-{key}.json"
        fit_model(training, selection_path, seed=settings.seed, epochs=settings.epochs, specification=features, network=network)
        selected, _ = load_model(selection_path)
        parameters = sum(parameter.numel() for parameter in selected.parameters())
        valid_observations = classify_rounds(selected, validation, settings, method=key, prior=training_prior)
        valid_metrics = classification_metrics(valid_observations, ((key, parameters),), settings)
        primary = next(item for item in valid_metrics if item.seconds == settings.primary_seconds)
        model_path = output / "data" / f"model-{key}.json"
        fit_model(development, model_path, seed=settings.seed, epochs=settings.epochs, specification=features, network=network)
        models[key], _ = load_model(model_path)
        definitions.append(
            ClassifierDefinition(
                key,
                features,
                parameters,
                f"data/{model_path.name}",
                hashlib.sha256(model_path.read_bytes()).hexdigest(),
                primary.brier,
                primary.eligible_rounds,
            )
        )
    preferred = min(
        definitions, key=lambda item: (item.validation_brier if item.validation_brier is not None else math.inf, item.learned_parameters)
    ).key
    contact_settings = evolve(
        prior.specification.settings,
        seed=settings.seed,
        epochs=settings.epochs,
        bootstrap_samples=settings.bootstrap_samples,
        contact_hidden_units=1,
        allow_material_split=False,
    )
    contact_fit = fit_controls(training, validation, contact_settings, timestamp=timestamp, quantization=settings.quantization)
    frozen = timestamp()
    write_record(
        {"frozen_utc": frozen, "classifiers": tuple(definitions), "contact_fit": contact_fit, "development_prior": development_prior},
        output / "data/frozen-models.json",
    )
    _LOGGER.info("Froze all standalone classifiers and the separate five-parameter contact correction before outer testing")

    # The already examined outer partition is reused transparently as an exploratory follow-up; it never selects features or weights.
    observations = classify_rounds(None, testing, settings, method="development-prior", prior=development_prior)
    for definition in definitions:
        observations = (
            *observations,
            *classify_rounds(models[definition.key], testing, settings, method=definition.key, prior=development_prior),
        )
    methods = (("development-prior", 1), *((item.key, item.learned_parameters) for item in definitions))
    scores = classification_metrics(observations, methods, settings)
    local_losses = contact_losses(contact_examples(testing, quantization=settings.quantization), contact_fit.methods)
    local_scores = contact_metrics(local_losses, contact_fit.methods, settings)
    reference = calibration_reference(models["position"], tuple(item.round_id for item in development), testing)
    traces = []
    for trajectory in testing[:3]:
        points = probability_trace(models["position"], trajectory, every=6)
        if trajectory.outcome is None:
            raise ValueError("Minimal-neural trace lost its original complete settlement")
        traces.append(
            StandaloneTrace(
                trajectory.round_id,
                trajectory.outcome,
                points,
                trace_uncertainty(models["position"], trajectory, points, reference, quantization=settings.quantization),
            )
        )
    primary = next(item for item in scores if item.method == "position" and item.seconds == settings.primary_seconds)
    local = next(item for item in local_scores if item.method == "contact-nn")
    classification_text = (
        f"Brier {primary.brier:.4f}, accuracy {primary.accuracy:.3f}, n={primary.eligible_rounds}"
        if primary.brier is not None and primary.accuracy is not None
        else "no eligible primary-cutoff observations"
    )
    contact_text = (
        f"normal-speed MSE {local.normal_velocity_mse:.2f} across {local.rounds} independent drops"
        if local.normal_velocity_mse is not None
        else "no admitted outer-test contacts"
    )
    conclusion = ("Synthetic control. " if synthetic else "Retained real-data follow-up. ") + (
        f"The minimal five-parameter standalone position classifier had {classification_text} at {settings.primary_seconds:g}s. "
        f"Inner validation preferred {preferred}; all fixed feature controls remain visible. "
        f"Separately, the five-parameter shared contact NN had {contact_text}. "
        "This exploratory follow-up reuses the prior whole-drop partitions and previously examined outer-test outcomes. "
        "Local contact fit and standalone classification are separate targets; "
        "neither establishes live trading value or replaces the packaged default."
    )
    versions = {
        "python": platform.python_version(),
        **{name: version(name) for name in ("numpy", "scipy", "torch")},
        "torch_threads": str(torch.get_num_threads()),
        **execution_metadata(),
    }
    report = MinimalReport(
        settings,
        prior.specification,
        source_hash,
        source_revision,
        bundle,
        versions,
        created,
        frozen,
        tuple(definitions),
        preferred,
        development_prior,
        contact_fit,
        observations,
        scores,
        local_losses,
        local_scores,
        tuple(traces),
        conclusion,
    )
    if runtime_digests() != bundle:
        raise ValueError("Minimal-neural runtime source changed during the study; preserve partial evidence and rerun from fixed source")
    write_record(report, output / "data/minimal-report.json")
    return report
