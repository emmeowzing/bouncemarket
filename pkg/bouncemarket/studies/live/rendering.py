"""
Render already-scored live evidence without owning prediction or settlement state.
"""

from __future__ import annotations

from pathlib import Path

from bouncemarket.studies.brier.alignment import time_decomposition
from bouncemarket.studies.brier.records import ForecastSeries, ScoredForecast
from bouncemarket.studies.brier.rendering import render_brier_study
from bouncemarket.studies.live.records import LiveEvaluation
from bouncemarket.visualization.style import create_figure, save_figure, theme

__all__ = ["render_live_study"]


def render_live_study(evaluation: LiveEvaluation, output: Path, *, label: str = "NN") -> dict[str, str]:
    """
    Plot the fixed live cohort's actual probabilities, depth scores, and Brier terms.

    Args:
        evaluation (LiveEvaluation): Previously computed unseen selections and measurements.
        output (Path): Owned session directory for new figure artifacts.
        label (str): Fixed method identity used in figure titles and Brier labels.

    Returns:
        dict[str, str]: Direct live figure filenames and digests; empty without scored observations.
    """
    selected = evaluation.predictions
    unseen = evaluation.eligible
    scores = evaluation.by_depth
    if not selected:
        return {}
    forecasts = tuple(
        ScoredForecast(
            item.round_id,
            item.point.frame,
            item.point.seconds,
            item.point.probability_right,
            int(unseen[item.round_id].outcome == "right"),
        )
        for item in selected
    )
    brier = time_decomposition((ForecastSeries(f"Committed live {label}", forecasts, "online_committed"),))
    render_brier_study(brier, output / "brier")
    palette = theme()
    figure, axes = create_figure(
        f"{label} decisions during live drops",
        "What did the fixed method predict before each live market result arrived?",
        rows=min(3, len(unseen)),
    )

    # Figure creation configures the owned cache before importing Matplotlib helpers.
    from matplotlib.ticker import FormatStrFormatter

    for index, (axis, (key, trajectory)) in enumerate(zip(axes, list(unseen.items())[:3], strict=True)):
        trace_points = [item.point for item in selected if item.round_id == key]
        axis.plot(
            [item.seconds for item in trace_points],
            [item.probability_right for item in trace_points],
            color=palette.colors[index % 3],
            label=f"Live drop {index + 1}",
        )
        axis.axhline(0.5, color=palette.foreground, linestyle=":", label="Decision threshold")
        axis.axhline(
            float(trajectory.outcome == "right"),
            color=palette.colors[1],
            linestyle="--",
            label=f"Published result: {trajectory.outcome}",
        )
        axis.set(xlabel="Round time (seconds)", ylabel="P(right)", ylim=(-0.04, 1.04))
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        axis.legend(fontsize=8)
    artifacts = {"live-confidence.png": save_figure(figure, output / "live-confidence.png")}
    depth_figure, depth_axes = create_figure(
        f"Live {label} accuracy versus depth", "How early were these unseen live outcomes predicted correctly?", rows=2
    )
    for axis, attribute in zip(depth_axes, ("accuracy", "brier_score"), strict=True):
        axis.plot([score.depth for score in scores], [getattr(score, attribute) for score in scores], marker="o", color=palette.colors[0])
        axis.set(
            xlabel="First received prediction at or beyond depth / floor depth",
            ylabel=attribute.replace("_", " "),
            ylim=(-0.04, 1.04),
        )
    artifacts["live-accuracy-depth.png"] = save_figure(depth_figure, output / "live-accuracy-depth.png")
    return artifacts
