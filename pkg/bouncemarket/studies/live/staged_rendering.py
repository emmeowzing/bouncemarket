"""
Render matched prequential accuracy and Brier progress from retained stage observations.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
from pathlib import Path

import numpy as np

from bouncemarket.studies.uncertainty import bounded_score_interval
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme

__all__ = ["progress_curves", "record_staged_plots", "render_staged_report", "render_staged_study"]

_LOGGER = logging.getLogger(__name__)


def record_staged_plots(output: Path, input_sha256: str) -> dict[str, object]:
    """
    Bind the complete owned plot inventory to its saved observations, renderer and palette.

    Args:
        output (Path): Owned study root containing regular PNG files and its data directory.
        input_sha256 (str): Exact progress-report digest resolved before rendering.

    Returns:
        dict[str, object]: Source, input, palette and artifact bindings, atomically retained beneath data/.

    Raises:
        ValueError: If a plot crosses a symlink boundary or its source digest is malformed.
    """
    if len(input_sha256) != 64 or any(character not in "0123456789abcdef" for character in input_sha256):
        raise ValueError("Plot provenance requires the exact progress-report SHA-256")
    artifacts: dict[str, str] = {}
    for path in sorted(output.glob("*.png")):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Staged plot provenance requires owned regular PNG files")
        artifacts[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report: dict[str, object] = {
        "input_sha256": input_sha256,
        "source_sha256": source_digests(("studies/live/staged_rendering.py", "visualization/style.py")),
        "palette_sha256": theme().sha256,
        "artifacts": artifacts,
    }
    directory = output / "data"
    directory.mkdir(exist_ok=True)
    temporary = directory / "staged-plot-index.tmp"
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(directory / "staged-plot-index.json")
    _LOGGER.info("Recorded %d exact staged plot artifact bindings", len(artifacts))
    return report


def _records(value: object) -> tuple[dict[str, object], ...]:
    """
    Validate selected record arrays without coercing unknown JSON shapes.

    Args:
        value (object): Explicit scores or stage records from a saved report.

    Returns:
        tuple[dict[str, object], ...]: Newly owned string-keyed records.

    Raises:
        ValueError: If the value is not an array of string-keyed objects.
    """
    if not isinstance(value, list) or any(not isinstance(item, dict) or any(not isinstance(key, str) for key in item) for item in value):
        raise ValueError("Staged replay requires arrays of structured records")
    return tuple(dict(item) for item in value)


def render_staged_report(path: Path, output: Path) -> dict[str, object]:
    """
    Replay every saved stage's plots without acquisition, inference or retraining.

    Args:
        path (Path): Version-one progress report, at most eight MiB.
        output (Path): New exclusively owned plot destination; raw observation inputs are never rewritten.

    Returns:
        dict[str, object]: Exact input, renderer, palette and complete replayed-artifact bindings.

    Raises:
        ValueError: If the saved format, score ordering, stage boundaries or output ownership are invalid.
    """
    with path.open("rb") as stream:
        data = stream.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Staged replay report exceeds eight MiB")
    payload = json.loads(data)
    if not isinstance(payload, dict) or type(payload.get("version")) is not int or payload.get("version") != 1 or output.exists():
        raise ValueError("Use a version-one staged report and a new replay destination")
    scores, stages = _records(payload.get("scores")), _records(payload.get("stages"))
    progress_curves(scores)
    if any(score.get("drop_number") != index for index, score in enumerate(scores, start=1)):
        raise ValueError("Saved staged reports must retain every complete-drop number, including abstentions")
    previous = 0
    for stage in stages:
        count = stage.get("complete_drops")
        if type(count) is not int or not previous < count <= len(scores):
            raise ValueError("Saved stages require increasing boundaries within the scored drop inventory")
        previous = count
    output.mkdir(parents=True)

    # Replay each stage's original prefix, preserving when later observations became available.
    for index, stage in enumerate(stages, start=1):
        count = int(str(stage["complete_drops"]))
        render_staged_study(scores[:count], stages[:index], output)
    _LOGGER.info("Replayed %d saved stages without acquisition, inference or training", len(stages))
    return record_staged_plots(output, hashlib.sha256(data).hexdigest())


def progress_curves(scores: tuple[dict[str, object], ...]) -> dict[str, list[float]]:
    """
    Aggregate one matched forecast pair per eligible settled drop without assigning scores to abstentions.

    Args:
        scores (tuple[dict[str, object], ...]): Retained chronological settlements with explicit eligibility and forecast cutoffs.

    Returns:
        dict[str, list[float]]: Drop indices, cumulative/rolling accuracy, Brier and baseline-relative differences.

    Raises:
        ValueError: If an eligible settlement lacks valid shared probabilities or chronological identity.
    """
    result: dict[str, list[float]] = {
        name: []
        for name in (
            "drop",
            "baseline_accuracy",
            "adaptive_accuracy",
            "rolling_accuracy",
            "accuracy_gain_pp",
            "baseline_brier",
            "adaptive_brier",
            "brier_gain",
            "baseline_accuracy_lower",
            "baseline_accuracy_upper",
            "adaptive_accuracy_lower",
            "adaptive_accuracy_upper",
            "baseline_brier_lower",
            "baseline_brier_upper",
            "adaptive_brier_lower",
            "adaptive_brier_upper",
            "accuracy_gain_pp_lower",
            "accuracy_gain_pp_upper",
            "brier_gain_lower",
            "brier_gain_upper",
            "rolling_accuracy_lower",
            "rolling_accuracy_upper",
        )
    }
    correct: dict[str, list[float]] = {"baseline": [], "adaptive": []}
    losses: dict[str, list[float]] = {"baseline": [], "adaptive": []}
    previous = 0
    for score in scores:
        number = score.get("drop_number")
        if type(number) is not int or number <= previous:
            raise ValueError("Staged scores require strictly increasing complete-drop numbers")
        previous = number
        if score.get("eligible") is not True:
            continue
        forecast = score.get("forecast")
        outcome = score.get("outcome")
        if not isinstance(forecast, dict) or outcome not in {"left", "right"} or forecast.get("betting_open") is not True:
            raise ValueError("Eligible staged scores require a committed observed-open shared forecast")
        for method in ("baseline", "adaptive"):
            probability = forecast.get(method + "_probability_right")
            if (
                not isinstance(probability, int | float)
                or isinstance(probability, bool)
                or not math.isfinite(probability)
                or not 0 <= probability <= 1
            ):
                raise ValueError("Staged probabilities must be finite numbers between zero and one")
            correct[method].append(float((probability >= 0.5) == (outcome == "right")))
            losses[method].append((probability - float(outcome == "right")) ** 2)
            result[method + "_accuracy"].append(float(np.mean(correct[method])))
            result[method + "_brier"].append(float(np.mean(losses[method])))
            for metric, values in (("accuracy", correct[method]), ("brier", losses[method])):
                interval = bounded_score_interval(tuple(values))
                if interval.lower is not None and interval.upper is not None:
                    result[method + "_" + metric + "_lower"].append(interval.lower)
                    result[method + "_" + metric + "_upper"].append(interval.upper)
        result["drop"].append(float(number))
        result["rolling_accuracy"].append(float(np.mean(correct["adaptive"][-10:])))
        result["accuracy_gain_pp"].append(100 * (result["adaptive_accuracy"][-1] - result["baseline_accuracy"][-1]))
        result["brier_gain"].append(result["baseline_brier"][-1] - result["adaptive_brier"][-1])
        rolling = bounded_score_interval(tuple(correct["adaptive"][-10:]), look_index=len(correct["adaptive"]))
        if rolling.lower is not None and rolling.upper is not None:
            result["rolling_accuracy_lower"].append(rolling.lower)
            result["rolling_accuracy_upper"].append(rolling.upper)
        for name, paired_values, scale in (
            ("accuracy_gain_pp", tuple(right - left for left, right in zip(correct["baseline"], correct["adaptive"], strict=True)), 100),
            ("brier_gain", tuple(left - right for left, right in zip(losses["baseline"], losses["adaptive"], strict=True)), 1),
        ):
            interval = bounded_score_interval(paired_values, lower=-1, upper=1)
            if interval.lower is not None and interval.upper is not None:
                result[name + "_lower"].append(scale * interval.lower)
                result[name + "_upper"].append(scale * interval.upper)
    return result


def render_staged_study(scores: tuple[dict[str, object], ...], stages: tuple[dict[str, object], ...], output: Path) -> dict[str, str]:
    """
    Plot cumulative and baseline-relative scores with actual stage boundaries and independent sample counts.

    Args:
        scores (tuple[dict[str, object], ...]): Causally committed matched-pair settlements.
        stages (tuple[dict[str, object], ...]): Completed fitting boundaries and their validation outcomes.
        output (Path): Owned study root; plots stay beside its nested data directory.

    Returns:
        dict[str, str]: New stage-specific artifact filenames and exact PNG digests; empty without eligible observations.
    """
    curves = progress_curves(scores)
    if not curves["drop"]:
        return {}
    palette = theme()
    stage = len(stages)
    artifacts = {}
    for family, suffix, label in (
        ("accuracy", "accuracy_gain_pp", "Accuracy improvement (percentage points)"),
        ("brier", "brier_gain", "Brier improvement"),
    ):
        figure, axes = create_figure(
            f"Staged live learning: {family}",
            "How did previously selected weights perform on fresh drops before learning their outcomes?",
            rows=2,
            footer_lines=3,
        )
        axis, relative = axes
        for index, method in enumerate(("baseline", "adaptive")):
            axis.fill_between(
                curves["drop"],
                curves[method + "_" + family + "_lower"],
                curves[method + "_" + family + "_upper"],
                color=palette.colors[index],
                alpha=0.14,
            )
            axis.plot(curves["drop"], curves[method + "_" + family], color=palette.colors[index], label=method.title())
        if family == "accuracy":
            axis.fill_between(
                curves["drop"], curves["rolling_accuracy_lower"], curves["rolling_accuracy_upper"], color=palette.colors[2], alpha=0.08
            )
            axis.plot(
                curves["drop"], curves["rolling_accuracy"], color=palette.colors[2], linestyle=":", label="Adaptive last 10 eligible drops"
            )
        axis.set(xlabel="Fresh completed drop number", ylabel="Cumulative " + family)
        axis.legend(fontsize=8)
        relative.plot(curves["drop"], curves[suffix], color=palette.colors[2], marker=".")
        relative.fill_between(curves["drop"], curves[suffix + "_lower"], curves[suffix + "_upper"], color=palette.colors[2], alpha=0.18)
        relative.axhline(0, color=palette.foreground, linestyle=":")
        relative.set(xlabel="Fresh completed drop number", ylabel=label)
        for plot in axes:
            for item in stages[:-1]:
                plot.axvline(float(str(item["complete_drops"])) + 0.5, color=palette.grid, linewidth=0.8)
        figure.text(
            0.1,
            0.04,
            f"Paired eligible drops: {len(curves['drop'])}/{len(scores)}. Stage boundaries separate scoring from later fitting.\n"
            "Shading: 95% anytime bounded-score intervals per curve, allowing adaptive forecasts; not joint across methods.\n"
            "Positive relative values favor adaptive weights. Repeated validation selection is separate from this online evidence.",
            fontsize=9,
            color=palette.foreground,
        )
        name = f"stage-{stage:03d}-{family}.png"
        artifacts[name] = save_figure(figure, output / name)
        shutil.copyfile(output / name, output / (family + ".png"))
    return artifacts
