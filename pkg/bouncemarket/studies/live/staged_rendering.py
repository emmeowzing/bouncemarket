"""
Render matched prequential accuracy and Brier progress from retained stage observations.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np

from bouncemarket.visualization.style import create_figure, save_figure, theme

__all__ = ["progress_curves", "render_staged_study"]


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
        result["drop"].append(float(number))
        result["rolling_accuracy"].append(float(np.mean(correct["adaptive"][-10:])))
        result["accuracy_gain_pp"].append(100 * (result["adaptive_accuracy"][-1] - result["baseline_accuracy"][-1]))
        result["brier_gain"].append(result["baseline_brier"][-1] - result["adaptive_brier"][-1])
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
            footer_lines=2,
        )
        axis, relative = axes
        for index, method in enumerate(("baseline", "adaptive")):
            axis.plot(curves["drop"], curves[method + "_" + family], color=palette.colors[index], label=method.title())
        if family == "accuracy":
            axis.plot(
                curves["drop"], curves["rolling_accuracy"], color=palette.colors[2], linestyle=":", label="Adaptive last 10 eligible drops"
            )
        axis.set(xlabel="Fresh completed drop number", ylabel="Cumulative " + family)
        axis.legend(fontsize=8)
        relative.plot(curves["drop"], curves[suffix], color=palette.colors[2], marker=".")
        relative.axhline(0, color=palette.foreground, linestyle=":")
        relative.set(xlabel="Fresh completed drop number", ylabel=label)
        for plot in axes:
            for item in stages[:-1]:
                plot.axvline(float(str(item["complete_drops"])) + 0.5, color=palette.grid, linewidth=0.8)
        figure.text(
            0.1,
            0.04,
            f"Paired eligible drops: {len(curves['drop'])}/{len(scores)}. Stage boundaries separate scoring from later fitting.\n"
            "Positive relative values favor adaptive weights. Repeated validation selection is separate from this online evidence.",
            fontsize=9,
            color=palette.foreground,
        )
        name = f"stage-{stage:03d}-{family}.png"
        artifacts[name] = save_figure(figure, output / name)
        shutil.copyfile(output / name, output / (family + ".png"))
    return artifacts
