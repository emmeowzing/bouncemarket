"""
Measure causal NN confidence traces, accuracy versus depth, and derivative feature comparisons.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
from attrs import frozen

from bouncemarket.features import FeatureSpec
from bouncemarket.figures import create_figure, save_figure, theme
from bouncemarket.modeling import dataset_fingerprint, evaluate_model, load_model, motion_fingerprint, predict_probability, train_model

if TYPE_CHECKING:
    from bouncemarket.study import PathClassifier
    from bouncemarket.trajectories import Trajectory

__all__ = ["DepthScore", "ProbabilityPoint", "depth_scores", "probability_trace", "render_feature_study", "render_model_study"]

_LOGGER = logging.getLogger(__name__)
_DEPTHS = tuple(index / 10 for index in range(1, 10))


@frozen
class ProbabilityPoint:
    """
    Retain one causal prediction without rounding the underlying numerical evidence.

    Attributes:
        frame (int): Last observed frame admitted to the classifier.
        seconds (float): Time since this independent round's launch.
        depth (float): Current y divided by the ball-center floor coordinate.
        probability_right (float): NN output in the closed interval zero to one.
    """

    frame: int
    seconds: float
    depth: float
    probability_right: float


@frozen
class DepthScore:
    """
    Score one forecast per round at its first downward crossing of a depth threshold.

    Attributes:
        depth (float): Fraction of ball-center floor depth.
        rounds (int): Independent rounds contributing an observed crossing.
        accuracy (float | None): Correct classification fraction, or None for no evidence.
        brier_score (float | None): Mean squared probability error, or None for no evidence.
    """

    depth: float
    rounds: int
    accuracy: float | None
    brier_score: float | None


def probability_trace(model: PathClassifier, trajectory: Trajectory, *, every: int = 1) -> tuple[ProbabilityPoint, ...]:
    """
    Replay a classifier throughout a round while respecting each frame's observation cutoff.

    Args:
        model (PathClassifier): CPU model with its recorded derivative specification.
        trajectory (Trajectory): Stored complete or in-progress independent round.
        every (int): Positive frame stride; the last measured frame is always retained.

    Returns:
        tuple[ProbabilityPoint, ...]: Ordered prefix probabilities and measured depth/time.

    Raises:
        ValueError: If the stride is nonpositive or selected prefixes are not contiguous.
    """
    if every < 1:
        raise ValueError("Use a positive probability-trace stride")
    samples = trajectory.samples
    indices = sorted(set(range(2, len(samples), every)) | ({len(samples) - 1} if len(samples) >= 3 else set()))
    return tuple(
        ProbabilityPoint(
            samples[index].frame,
            samples[index].frame / trajectory.fps,
            samples[index].y / (trajectory.board.height - trajectory.board.ball_r),
            predict_probability(model, trajectory, samples[index].frame),
        )
        for index in indices
    )


def depth_scores(model: PathClassifier, rounds: tuple[Trajectory, ...]) -> tuple[DepthScore, ...]:
    """
    Compare outcome accuracy at matched physical depths without pooling repeated bounces as independent drops.

    Args:
        model (PathClassifier): CPU classifier evaluated without fitting or changing its weights.
        rounds (tuple[Trajectory, ...]): Explicit complete evaluation partition.

    Returns:
        tuple[DepthScore, ...]: Threshold scores with the actual independent-drop count beside each result.
    """
    results = []
    for depth in _DEPTHS:
        probabilities = []
        outcomes = []
        for trajectory in rounds:
            floor = trajectory.board.height - trajectory.board.ball_r
            sample = next((sample for sample in trajectory.samples[2:] if sample.y >= depth * floor), None)
            if sample is not None and trajectory.complete and trajectory.outcome is not None:
                probabilities.append(predict_probability(model, trajectory, sample.frame))
                outcomes.append(float(trajectory.outcome == "right"))
        probability = np.asarray(probabilities)
        truth = np.asarray(outcomes)
        results.append(
            DepthScore(
                depth,
                len(probability),
                float(np.mean((probability >= 0.5) == (truth >= 0.5))) if len(probability) else None,
                float(np.mean((probability - truth) ** 2)) if len(probability) else None,
            )
        )
    return tuple(results)


def _save_report(report: dict[str, object], output: Path, name: str) -> None:
    """
    Save one finite machine-readable study report without replacing previous evidence.

    Args:
        report (dict[str, object]): Fully assembled study metadata and measurements.
        output (Path): Owned new study directory.
        name (str): Fixed report filename chosen by this module.

    Returns:
        None: Exclusively creates formatted JSON.
    """
    with (output / name).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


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
    _LOGGER.info("Rendering NN evidence for %d rounds in %d explicitly labeled groups", len(rounds), len(groups))
    depth_figure, axes = create_figure(
        "NN accuracy versus physical depth", "How early does the fixed model predict each outcome correctly?", rows=2
    )
    from matplotlib.ticker import FormatStrFormatter

    for group_index, (label, members) in enumerate(sorted(groups.items())):
        values = tuple(members)
        scores = depth_scores(model, values)
        measurements[label] = {
            "metrics": evaluate_model(model, values, training_ids, include_training=True),
            "by_depth": cattrs.unstructure(scores),
        }
        color = palette.colors[group_index % len(palette.colors)]
        linestyle = ("-", "--", ":", "-.")[group_index % 4]
        for axis, attribute in zip(axes, ("accuracy", "brier_score"), strict=True):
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
            figure, trace_axes = create_figure(
                "NN decision throughout one drop", "How does the right-side probability evolve before the result is known?", rows=2
            )
            times = [point.seconds for point in points]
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
                    "plot": name,
                    "display_csv": csv_name,
                }
            )
    for axis, ylabel in zip(axes, ("Accuracy", "Brier score (lower is better)"), strict=True):
        axis.set(xlabel="First crossing of depth / floor depth", ylabel=ylabel, ylim=(-0.04, 1.04))
        axis.legend(fontsize=7)
    artifacts["accuracy-depth.png"] = save_figure(depth_figure, output / "accuracy-depth.png")
    report: dict[str, object] = {
        "features": cattrs.unstructure(model.specification),
        "groups": measurements,
        "traces": traces,
        "probability_display": "two decimal places; JSON retains full precision; P(right) is not a calibration guarantee",
        "depth_measurement": "one prediction per independent drop at its first measured crossing of each depth threshold",
        "training_scope": "training curves are resubstitution evidence; unseen curves exclude IDs and known identical training motion",
        "training_motion_binding": model.training_fingerprint_contract,
        "palette_sha256": palette.sha256,
        "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "artifacts": artifacts,
    }
    _save_report(report, output, "model-study.json")
    _LOGGER.info("Saved probability traces and source/partition-specific NN depth evidence")
    return report


def render_feature_study(
    rounds: tuple[Trajectory, ...],
    output: Path,
    *,
    windows: tuple[int, ...] = (3, 9),
    seed: int = 7,
    epochs: int = 200,
    evaluation_rounds: tuple[Trajectory, ...] | None = None,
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
        report = train_model(rounds, path, seed=seed, epochs=epochs, specification=specification)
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
