"""
Restore a bounded minimal-neural study and verify its retained score and frozen-model contracts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cattrs

from bouncemarket.learning.artifacts import load_model
from bouncemarket.studies.minimal.records import MinimalReport
from bouncemarket.studies.minimal.scoring import classification_metrics, contact_metrics
from bouncemarket.trajectories.serialization import record_converter

__all__ = ["read_minimal_report"]


def read_minimal_report(path: Path) -> MinimalReport:
    """
    Restore typed evidence and verify complete same-drop comparisons and original frozen model files.

    Args:
        path (Path): Owned data/minimal-report.json file within its retained study.

    Returns:
        MinimalReport: Validated saved evidence without training, data collection or source refresh.

    Raises:
        ValueError: If report bytes, partition ownership, model weights or score evidence are invalid.
    """
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024**2:
        raise ValueError("Minimal-neural reports must be regular files within 64 MiB")
    try:
        report = record_converter().structure(json.loads(path.read_bytes()), MinimalReport)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed minimal-neural report") from error
    definitions = (("development-prior", 1), *((item.key, item.learned_parameters) for item in report.classifiers))
    test_ids = {item.round_id for item in report.prior_specification.sources if item.partition == "test"}
    development_ids = {item.round_id for item in report.prior_specification.sources if item.partition != "test"}
    if (
        {item.key for item in report.classifiers} != {"position", "velocity", "acceleration"}
        or len(report.classifiers) != 3
        or len(report.observations) != len(test_ids) * len(definitions) * len(report.settings.times)
        or {item.round_id for item in report.observations} != test_ids
        or classification_metrics(report.observations, definitions, report.settings) != report.classification_metrics
        or contact_metrics(report.contact_losses, report.contact_fit.methods, report.settings) != report.contact_metrics
        or any(item.round_id not in test_ids for item in report.contact_losses)
        or any(item.round_id not in development_ids for item in report.contact_fit.observations)
    ):
        raise ValueError("Minimal-neural partitions or score evidence do not satisfy their retained contract")
    root = path.parent.parent.resolve()
    for definition in report.classifiers:
        model_path = root / definition.model_file
        if (
            model_path.is_symlink()
            or not model_path.resolve().is_relative_to(root)
            or hashlib.sha256(model_path.read_bytes()).hexdigest() != definition.model_sha256
        ):
            raise ValueError("Minimal-neural model ownership or exact frozen-weight binding changed")
        model, training = load_model(model_path)
        if (
            model.network.hidden_layers != (1,)
            or model.specification != definition.features
            or set(training) != development_ids
            or sum(value.numel() for value in model.parameters()) != definition.learned_parameters
        ):
            raise ValueError("Minimal-neural weights or training membership differ from the declared tiny standalone model")
    return report
