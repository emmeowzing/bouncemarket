"""
Render fixed-model confidence and depth evidence by source and partition.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

from bouncemarket.learning.evaluation import evaluate_model
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory
from bouncemarket.studies.models.metrics import depth_predictions, depth_scores, probability_trace
from bouncemarket.studies.models.reports import _save_report
from bouncemarket.studies.models.uncertainty import calibration_reference, depth_bounds, trace_uncertainty
from bouncemarket.visualization.uncertainty import draw_probability_bands

__all__ = ["render_model_study"]

_LOGGER = logging.getLogger(__name__)


def render_model_study(
    model: PathClassifier,
    training_ids: tuple[str, ...],
    rounds: tuple[Trajectory, ...],
    output: Path,
    *,
    examples: int = 3,
    every: int = 3,
) -> dict[str, object]:
    """
    Plot confidence throughout selected drops and accuracy versus depth for every source/partition.

    Args:
        model (PathClassifier): Fixed CPU classifier with recorded training membership.
        training_ids (tuple[str, ...]): Exact original training round identities.
        rounds (tuple[Trajectory, ...]): Complete stored live, historical, synthetic, or mixed examples.
        output (Path): New study directory.
        examples (int): Maximum confidence-trace examples per source and training/held-out group.
        every (int): Positive per-trace frame stride.

    Returns:
        dict[str, object]: Raw probabilities, labeled training/unseen metrics, depth counts, and plot digests.

    Raises:
        ValueError: If inputs are empty, bounds are invalid, or output already contains evidence.
    """
    if not rounds or not 1 <= examples <= 20 or every < 1 or any(not item.complete for item in rounds):
        raise ValueError("Use complete rounds, 1-20 trace examples per group, and a positive frame stride")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new NN-study directory")
    output.mkdir(parents=True, exist_ok=True)
    palette = theme()
    groups: dict[str, list[Trajectory]] = {}
    for trajectory in rounds:
        trained = trajectory.round_id in training_ids or motion_fingerprint(trajectory) in model.training_fingerprints
        label = f"{trajectory.source} / {'training' if trained else 'unseen'}"
        groups.setdefault(label, []).append(trajectory)
    artifacts: dict[str, str] = {}
    measurements: dict[str, object] = {}
    traces: list[dict[str, object]] = []
    reference = calibration_reference(model, training_ids, rounds)
    intervals: dict[str, object] = {}
    _LOGGER.info("Rendering NN evidence for %d rounds in %d explicitly labeled groups", len(rounds), len(groups))
    depth_figure, axes = create_figure(
        "NN accuracy versus physical depth", "How early does the fixed model predict each outcome correctly?", rows=2
    )
    from matplotlib.ticker import FormatStrFormatter

    for group_index, (label, members) in enumerate(sorted(groups.items())):
        values = tuple(members)
        scores = depth_scores(model, values)
        bounds = depth_bounds(depth_predictions(model, values))
        intervals[label] = cattrs.unstructure(bounds)
        measurements[label] = {
            "metrics": evaluate_model(model, values, training_ids, include_training=True),
            "by_depth": cattrs.unstructure(scores),
        }
        color = palette.colors[group_index % len(palette.colors)]
        linestyle = ("-", "--", ":", "-.")[group_index % 4]
        for axis, attribute in zip(axes, ("accuracy", "brier_score"), strict=True):
            selected_bounds = [getattr(item, attribute) for item in bounds]
            axis.fill_between(
                [item.depth for item in bounds],
                [item.lower if item.lower is not None else float("nan") for item in selected_bounds],
                [item.upper if item.upper is not None else float("nan") for item in selected_bounds],
                color=color,
                alpha=0.14,
                label=f"{label}: pointwise 95% interval",
            )
            axis.plot(
                [score.depth for score in scores],
                [getattr(score, attribute) for score in scores],
                color=color,
                linestyle=linestyle,
                marker="o",
                label=f"{label} (n={len(values)})",
            )
        for trajectory in values[:examples]:
            points = probability_trace(model, trajectory, every=every)
            uncertainty = trace_uncertainty(model, trajectory, points, reference)
            figure, trace_axes = create_figure(
                "NN decision throughout one drop", "How does the right-side probability evolve before the result is known?", rows=2
            )
            times = tuple(point.seconds for point in points)
            draw_probability_bands(trace_axes[0], times, uncertainty.rounding, uncertainty.calibration)
            trace_axes[0].plot(times, [point.probability_right for point in points], color=color, label=f"P(right), {label}")
            trace_axes[0].axhline(0.5, color=palette.foreground, linestyle=":", label="Decision threshold")
            trace_axes[0].axhline(
                float(trajectory.outcome == "right"),
                color=palette.colors[1],
                linestyle="--",
                label=f"Published result: {trajectory.outcome}",
            )
            trace_axes[0].set(ylim=(-0.04, 1.04), ylabel="P(right)", xlabel="Round time (seconds)")
            trace_axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            trace_axes[0].legend(fontsize=8)
            trace_axes[1].plot(times, [point.depth for point in points], color=palette.colors[2], label="Measured depth")
            trace_axes[1].set(xlabel="Round time (seconds)", ylabel="y / floor depth")
            trace_axes[1].legend(fontsize=8)
            name = f"confidence-{len(traces) + 1:03d}.png"
            artifacts[name] = save_figure(figure, output / name)
            csv_name = name.replace(".png", ".csv")
            with (output / csv_name).open("x", encoding="utf-8") as stream:
                stream.write("frame,seconds,depth,probability_right\n")
                for point in points:
                    stream.write(f"{point.frame},{point.seconds:.6f},{point.depth:.6f},{point.probability_right:.2f}\n")
            traces.append(
                {
                    "round_id": trajectory.round_id,
                    "group": label,
                    "outcome": trajectory.outcome,
                    "points": cattrs.unstructure(points),
                    "uncertainty": cattrs.unstructure(uncertainty),
                    "plot": name,
                    "display_csv": csv_name,
                }
            )
    for axis, ylabel in zip(axes, ("Accuracy", "Brier score (lower is better)"), strict=True):
        axis.set(xlabel="First crossing of depth / floor depth", ylabel=ylabel, ylim=(-0.04, 1.04))
        axis.legend(fontsize=7)
    artifacts["accuracy-depth.png"] = save_figure(depth_figure, output / "accuracy-depth.png")
    renderer_inputs = source_digests(
        (
            "studies/models/rendering.py",
            "studies/models/metrics.py",
            "studies/models/records.py",
            "studies/models/reports.py",
            "studies/models/uncertainty.py",
            "studies/uncertainty.py",
            "learning/uncertainty.py",
            "visualization/uncertainty.py",
            "visualization/style.py",
            "visualization/provenance.py",
        )
    )
    report: dict[str, object] = {
        "features": cattrs.unstructure(model.specification),
        "groups": measurements,
        "depth_intervals": intervals,
        "traces": traces,
        "probability_display": "two decimal places; JSON retains full precision; P(right) is not a calibration guarantee",
        "depth_measurement": "one prediction per independent drop at its first measured crossing of each depth threshold",
        "training_scope": "training curves are resubstitution evidence; unseen curves exclude IDs and known identical training motion",
        "training_motion_binding": model.training_fingerprint_contract,
        "uncertainty_scope": "Green bands: conditional 0.1-pixel input-rounding sensitivity. Gray bands: retrospective 95% exact "
        "held-out outcome-frequency intervals in fixed depth/probability bins, excluding the plotted and training drops. "
        "Accuracy uses exact binomial intervals; Brier uses 1000 seeded independent-drop bootstrap replicates. "
        "Intervals are pointwise, not simultaneous or a per-drop probability guarantee; training curves remain resubstitution.",
        "palette_sha256": palette.sha256,
        "renderer_sha256": renderer_inputs["studies/models/rendering.py"],
        "renderer_inputs": renderer_inputs,
        "artifacts": artifacts,
    }
    _save_report(report, output, "model-study.json")
    _LOGGER.info("Saved probability traces and source/partition-specific NN depth evidence")
    return report
