"""
Render the selected current default from frozen weights and forecasts without repeating any fitting or physics.
"""

from __future__ import annotations

import hashlib
import logging
from importlib.resources import files
from pathlib import Path

from attrs import frozen

from bouncemarket.learning.artifacts import load_model
from bouncemarket.storage import publish_bytes
from bouncemarket.studies.stochastic.plots import _curve, _finish
from bouncemarket.studies.stochastic.promotion import PromotionReceipt
from bouncemarket.studies.stochastic.records import Estimate, Forecast
from bouncemarket.studies.stochastic.statistics import estimate
from bouncemarket.studies.stochastic.storage import read_record, read_study, write_record
from bouncemarket.visualization.architecture_weights import WeightModel, render_weight_models
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, theme

__all__ = ["DefaultScore", "DefaultPlotReceipt", "render_default"]


@frozen
class DefaultScore:
    """
    Bind one exact checkpoint's retained test score to its observed depth.

    Attributes:
        metric (str): Accuracy or Brier, preserving their distinct interpretations.
        depth (float): Declared floor-depth crossing.
        estimate (Estimate): Point score and whole-drop bootstrap interval.
    """

    metric: str
    depth: float
    estimate: Estimate


@frozen
class DefaultPlotReceipt:
    """
    Retain current-default plot provenance independently of historical study-family reports.

    Attributes:
        model_sha256 (str): Exact promoted model including its validation metadata.
        fitted_checkpoint_sha256 (str): Original unchanged fitted checkpoint bytes.
        test_forecasts_sha256 (str): Original complete outer-test forecast file.
        measurement_revision (str): Original fit and forecast implementation revision.
        renderer_source_sha256 (dict[str, str]): Package-relative source bytes used for these views.
        palette_sha256 (str): Exact cached reviewed project palette used for rendering.
        inference_or_fitting (bool): False for this saved-data-only rendering operation.
        artifacts (dict[str, str]): Exact published PNG digests by filename.
    """

    model_sha256: str
    fitted_checkpoint_sha256: str
    test_forecasts_sha256: str
    measurement_revision: str
    renderer_source_sha256: dict[str, str]
    palette_sha256: str
    inference_or_fitting: bool
    artifacts: dict[str, str]


def render_default(study: Path, destination: Path) -> dict[str, str]:
    """
    Export exact current-default weights, topology and its own original-outcome scores with whole-drop bands.

    Args:
        study (Path): Completed replay study with a retained explicit promotion receipt.
        destination (Path): New exclusive output root, including retained model and source receipt data.

    Returns:
        dict[str, str]: Three new plot names and exact digests, bound to the selected model and retained predictions.

    Raises:
        ValueError: If the promoted model or selected evidence differs from its durable receipt.
    """
    plan, report = read_study(study)
    receipt = read_record(study / "data/default-promotion.json", PromotionReceipt)
    model_bytes = (study / "data/promoted-default.json").read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != receipt.promoted_sha256:
        raise ValueError("Current-default plot source differs from its promotion receipt")
    selected = receipt.candidates[0].model
    model, _ = load_model(study / "data/promoted-default.json", device="cpu")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "data").mkdir()
    publish_bytes(model_bytes, destination / "data/model.json")
    publish_bytes((study / "data/default-promotion.json").read_bytes(), destination / "data/default-promotion.json")
    bound = WeightModel(
        "default-position",
        selected.seed,
        "data/model.json",
        receipt.promoted_sha256,
        model.network.hidden_layers,
        model.network.input_basis,
        selected.training_device,
        selected.training_dtype,
    )
    artifacts = render_weight_models((bound,), destination, model_source=destination)
    forecasts = read_record(study / "data/test-forecasts.json", tuple[Forecast, ...])
    depths = list(plan.settings.checkpoints)
    rows = tuple(row for row in forecasts if row.method == "position" and row.seed == selected.seed)
    if {(row.parent_id, row.depth) for row in rows} != {(parent, depth) for parent in plan.test_ids for depth in depths}:
        raise ValueError("Current-default scores require every original held-out parent and declared depth")
    figure, axes = create_figure(
        f"Current default: position MLP, seed {selected.seed}",
        "How did this exact validation-selected checkpoint score across the retained held-out drops?",
        columns=2,
        footer_lines=2,
    )
    scores = []
    for field, axis, label in zip(("accuracy", "brier"), axes, ("Accuracy", "Brier score"), strict=True):
        values = []
        for depth in depths:
            predictions = tuple(row for row in rows if row.depth == depth)
            samples = tuple(
                float((row.probability_right >= 0.5) == row.outcome_right)
                if field == "accuracy"
                else (row.probability_right - row.outcome_right) ** 2
                for row in predictions
            )
            value = estimate(samples, seed=plan.settings.seed, samples=plan.settings.bootstrap_samples)
            values.append(value)
            scores.append(DefaultScore(field, depth, value))
        _curve(axis, [100 * depth for depth in depths], values, f"Position seed {selected.seed}", theme().colors[0])
        axis.set(xlabel="Observed floor depth (%)", ylabel=label)
    artifacts["default-test-performance.png"] = _finish(
        figure,
        axes,
        f"{len(plan.test_ids)} whole held-out drops; checkpoint selected only by earlier validation Brier.\n"
        "Pointwise whole-drop bootstrap; reused synthetic test, no fresh live confirmation.",
        destination,
        "default-test-performance.png",
    )
    write_record(scores, destination / "data/test-scores.json", pretty=True)
    write_record(
        DefaultPlotReceipt(
            receipt.promoted_sha256,
            selected.sha256,
            report.files["data/test-forecasts.json"],
            plan.source_revision,
            source_digests(
                (
                    "studies/stochastic/default_plots.py",
                    "studies/stochastic/plots.py",
                    "studies/stochastic/statistics.py",
                    "visualization/architecture_weights.py",
                    "visualization/style.py",
                    "learning/artifacts.py",
                    "learning/network.py",
                    "learning/kernels.py",
                    "learning/features.py",
                )
            ),
            hashlib.sha256(files("bouncemarket").joinpath("assets/palette.json").read_bytes()).hexdigest(),
            False,
            artifacts,
        ),
        destination / "data/default-plot-receipt.json",
        pretty=True,
    )
    logging.info("Rendered exact current-default weights, topology and retained test scores without fitting")
    return artifacts
