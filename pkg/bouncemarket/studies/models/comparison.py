"""
Compare causal feature contracts on identical development and test evidence.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.evaluation import evaluate_model
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.learning.training import train_model
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory
from bouncemarket.studies.models.metrics import depth_scores
from bouncemarket.studies.models.reports import _save_report

__all__ = ["render_feature_study"]

_LOGGER = logging.getLogger(__name__)


def render_feature_study(
    rounds: tuple[Trajectory, ...],
    output: Path,
    *,
    windows: tuple[int, ...] = (3, 9),
    seed: int = 7,
    epochs: int = 200,
    evaluation_rounds: tuple[Trajectory, ...] | None = None,
    required_training_ids: tuple[str, ...] = (),
) -> dict[str, object]:
    """
    Compare derivative orders and trailing smoothing windows using the same whole-round split.

    Args:
        rounds (tuple[Trajectory, ...]): Complete unique examples from explicitly selected sources.
        output (Path): New exploratory comparison directory.
        windows (tuple[int, ...]): One to eight unique causal derivative window sizes.
        seed (int): Shared partition and initialization seed.
        epochs (int): Shared training budget fixed before viewing validation results.
        evaluation_rounds (tuple[Trajectory, ...] | None): Optional common external test set, disjoint from all development inputs.
        required_training_ids (tuple[str, ...]): Selected historical development examples kept in every training partition.

    Returns:
        dict[str, object]: Saved model bindings, matched partitions, and held-out comparison evidence.

    Raises:
        ValueError: If feature windows or the output destination are invalid.
    """
    if not 1 <= len(windows) <= 8 or len(set(windows)) != len(windows):
        raise ValueError("Select one to eight unique derivative windows")
    if evaluation_rounds is not None:
        development_ids = {item.round_id for item in rounds}
        development_motion = {motion_fingerprint(item) for item in rounds}
        if (
            not evaluation_rounds
            or any(not item.complete for item in evaluation_rounds)
            or any(item.round_id in development_ids or motion_fingerprint(item) in development_motion for item in evaluation_rounds)
        ):
            raise ValueError("External comparison data must be complete and disjoint from all training/validation motion")
    specifications = (FeatureSpec("position", 3),) + tuple(
        FeatureSpec(kind, window) for kind in ("velocity", "acceleration") for window in windows
    )
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new feature-study directory")
    output.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    partitions: tuple[object, object] | None = None
    for specification in specifications:
        label = specification.kind if specification.kind == "position" else f"{specification.kind}-{specification.window}"
        path = output / f"model-{label}.json"
        report = train_model(
            rounds, path, seed=seed, epochs=epochs, specification=specification, required_training_ids=required_training_ids
        )
        current_partition = (report["training_rounds"], report["test_rounds"])
        if partitions is not None and current_partition != partitions:
            raise ValueError("Feature comparison partition changed unexpectedly")
        partitions = current_partition
        model, training_ids = load_model(path)
        held_out = (
            evaluation_rounds if evaluation_rounds is not None else tuple(item for item in rounds if item.round_id not in training_ids)
        )
        evaluation = evaluate_model(model, held_out, training_ids)
        results.append(
            {
                "label": label,
                "features": cattrs.unstructure(specification),
                "evaluation": evaluation,
                "internal_validation": report["evaluation"],
                "training_input_sha256": report["input_sha256"],
                "evaluation_input_sha256": dataset_fingerprint(held_out),
                "by_depth": cattrs.unstructure(depth_scores(model, held_out)),
                "model": path.name,
                "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    palette = theme()
    figure, axes = create_figure(
        "Do derivatives help the NN?", "How do derivative order and causal smoothing change matched held-out performance?", rows=2
    )
    labels = [str(result["label"]) for result in results]
    evaluations = [result["evaluation"] for result in results]
    for axis, metric in zip(axes, ("accuracy", "brier_score"), strict=True):
        scores = [float(value[metric]) for value in evaluations if isinstance(value, dict)]
        axis.bar(labels, scores, color=[palette.colors[index % 3] for index in range(len(labels))])
        axis.set(ylabel=metric.replace("_", " "), ylim=(0, 1))
        axis.tick_params(axis="x", labelrotation=20)
    artifact = save_figure(figure, output / "feature-comparison.png")
    result: dict[str, object] = {
        "seed": seed,
        "epochs": epochs,
        "partition": partitions,
        "evaluation_mode": "external held-out data" if evaluation_rounds is not None else "internal validation data",
        "shared_input_contract": "identical source records, round partitions, labels, and prefix/depth cutoffs across all methods",
        "comparisons": results,
        "scope": "exploratory validation comparison; choosing a model from these results needs a separate final test set",
        "derivatives": "trailing quadratic fits only; acceleration can amplify quantization and impact noise",
        "palette_sha256": palette.sha256,
        "artifacts": {"feature-comparison.png": artifact},
    }
    _save_report(result, output, "feature-study.json")
    _LOGGER.info("Saved matched feature-order and smoothing comparison")
    return result
