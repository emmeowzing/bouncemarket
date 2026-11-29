"""
Compare run distributions with explicit sample sizes and shared bins.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np

from bouncemarket.studies.uncertainty import mean_interval
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bouncemarket.studies.distributions.metrics import RoundSummary
    from bouncemarket.trajectories.records import Trajectory
from bouncemarket.studies.distributions.metrics import summarize_round

__all__ = ["compare_runs", "render_distribution_metrics"]

_LOGGER = logging.getLogger(__name__)


def _speed_edges(values: tuple[float, ...], bins: int) -> NDArray[np.float64]:
    """
    Give constant or nearly constant speed samples finite-width display bins.

    Args:
        values (tuple[float, ...]): Nonempty finite nonnegative per-drop speed extrema.
        bins (int): Positive common histogram bin count.

    Returns:
        NDArray[np.float64]: Strictly increasing common edges containing every supplied value.
    """
    lower, upper = min(values), max(values)
    scale = max(abs(lower), abs(upper), 1.0)
    if upper - lower <= scale * 1e-8:
        # Numerical roundoff can make identical analytic speeds look different by only a few ULPs.
        padding = max(0.5, scale * 0.01)
        lower, upper = max(0.0, lower - padding), upper + padding
    return np.linspace(lower, upper, bins + 1)


def compare_runs(
    runs: tuple[tuple[str, tuple[Trajectory, ...]], ...],
    output: Path,
    *,
    sample_sizes: tuple[int, ...] = (),
    bins: int = 20,
    prepared_metrics: tuple[tuple[str, tuple[RoundSummary, ...]], ...] | None = None,
) -> dict[str, object]:
    """
    Plot common-bin distributions with per-run mean lines for each selected sample size.

    Args:
        runs (tuple[tuple[str, tuple[Trajectory, ...]], ...]): Labeled datasets in explicit stable sampling order.
        output (Path): New comparison directory; earlier evidence is preserved.
        sample_sizes (tuple[int, ...]): Positive prefix sizes; empty selects each run's full available sample.
        bins (int): Shared continuous histogram bin count, between two and 100.
        prepared_metrics (tuple[tuple[str, tuple[RoundSummary, ...]], ...] | None): Saved rows in exact run order for restyling.

    Returns:
        dict[str, object]: Exact sampled round metrics, means, bins, source counts, and artifact digests.

    Raises:
        ValueError: If a selected size is unavailable or comparison inputs are empty or malformed.
    """
    if not runs or not 2 <= bins <= 100 or len({label for label, _ in runs}) != len(runs):
        raise ValueError("Use uniquely labeled nonempty runs and 2-100 histogram bins")
    if any(not label.strip() or len(label) > 60 or not rounds for label, rounds in runs):
        raise ValueError("Each run needs a 1-60 character label and complete drops")
    if any(type(size) is not int or size < 1 or any(size > len(rounds) for _, rounds in runs) for size in sample_sizes):
        raise ValueError("Every requested sample size must be positive and available in each run")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new distribution-study directory")

    summaries = (
        prepared_metrics
        if prepared_metrics is not None
        else tuple((label, tuple(summarize_round(item) for item in rounds)) for label, rounds in runs)
    )
    if len(summaries) != len(runs) or any(
        label != measured_label or tuple(item.round_id for item in rounds) != tuple(item.round_id for item in measured)
        for (label, rounds), (measured_label, measured) in zip(runs, summaries, strict=True)
    ):
        raise ValueError("Prepared measurements must match every selected run and round identity")
    return render_distribution_metrics(summaries, output, sample_sizes=sample_sizes, bins=bins)


def render_distribution_metrics(
    summaries: tuple[tuple[str, tuple[RoundSummary, ...]], ...], output: Path, *, sample_sizes: tuple[int, ...] = (), bins: int = 20
) -> dict[str, object]:
    """
    Render retained independent-drop measurements without requiring unavailable raw trajectories or inferring new contacts.

    Args:
        summaries (tuple[tuple[str, tuple[RoundSummary, ...]], ...]): Source-bound per-drop rows in their original run order.
        output (Path): New owned comparison directory.
        sample_sizes (tuple[int, ...]): Original prefix sizes; empty retains each complete stored run.
        bins (int): Original continuous histogram bin count, two through 100.

    Returns:
        dict[str, object]: Original rows, means and counts with separately computed sampling intervals and plot digests.

    Raises:
        ValueError: If run ownership, finite measurements, sizes, bins or output state are invalid.
    """
    if (
        not summaries
        or not 2 <= bins <= 100
        or len({label for label, _ in summaries}) != len(summaries)
        or any(
            not label.strip() or len(label) > 60 or not rows or len({row.round_id for row in rows}) != len(rows)
            for label, rows in summaries
        )
        or any(
            not np.isfinite((row.bounces, row.landing_fraction, row.minimum_speed, row.maximum_speed)).all()
            for _, rows in summaries
            for row in rows
        )
        or any(type(size) is not int or size < 1 or any(size > len(rows) for _, rows in summaries) for size in sample_sizes)
        or output.exists()
        and any(output.iterdir())
    ):
        raise ValueError("Use unique retained drop measurements, available prefix sizes, bounded bins and a new output directory")
    selections: tuple[int | None, ...] = tuple(dict.fromkeys(sample_sizes)) if sample_sizes else (None,)
    palette = theme()
    artifacts: dict[str, str] = {}
    comparisons: list[dict[str, object]] = []
    _LOGGER.info("Comparing %d retained measurement runs across %d sample-size selections", len(summaries), len(selections))
    for selection in selections:
        chosen = tuple((label, values[:selection]) for label, values in summaries)
        # Keep all runs through numbered pages, sharing bins even when there are many labels.
        all_values = tuple(value for _, values in chosen for value in values)
        maximum_bounces = max(value.bounces for value in all_values)
        edges = (
            np.arange(-0.5, maximum_bounces + 1.5, 1),
            np.linspace(
                min(0, min(value.landing_fraction for value in all_values)),
                max(1, max(value.landing_fraction for value in all_values)),
                bins + 1,
            ),
            _speed_edges(tuple(value.minimum_speed for value in all_values), bins),
            _speed_edges(tuple(value.maximum_speed for value in all_values), bins),
        )
        selection_name = str(selection) if selection is not None else "all"
        selected_report: dict[str, object] = {"selection": selection_name, "runs": [], "bin_edges": [item.tolist() for item in edges]}
        reports: list[dict[str, object]] = []
        for page, offset in enumerate(range(0, len(chosen), 3), start=1):
            figure, axes = create_figure(
                f"Drop distributions: sample size {selection_name}",
                "How do bounces, landing positions, and speed extrema differ between runs?",
                rows=2,
                columns=2,
            )
            for index, (label, values) in enumerate(chosen[offset : offset + 3]):
                color = palette.colors[index]
                columns: tuple[list[float], ...] = (
                    [float(value.bounces) for value in values],
                    [value.landing_fraction for value in values],
                    [value.minimum_speed for value in values],
                    [value.maximum_speed for value in values],
                )
                means = [float(np.mean(column)) for column in columns]
                mean_intervals = tuple(
                    mean_interval(tuple(column), seed=7 + index * 4 + component) for component, column in enumerate(columns)
                )
                for axis, column, boundaries, mean, interval in zip(axes, columns, edges, means, mean_intervals, strict=True):
                    axis.hist(
                        column, bins=boundaries.tolist(), histtype="step", linewidth=2, color=color, label=f"{label} (n={len(values)})"
                    )
                    axis.axvline(mean, color=color, linestyle=("--", ":", "-.")[index], label=f"{label} mean {mean:.2f}")
                    if interval.lower is not None and interval.upper is not None:
                        axis.axvspan(
                            interval.lower, interval.upper, color=color, alpha=0.13, label=f"{label} mean 95% drop-bootstrap interval"
                        )
                reports.append(
                    {
                        "label": label,
                        "sample_size": len(values),
                        "source_counts": {
                            source: sum(value.source == source for value in values) for source in ("live", "historical", "synthetic")
                        },
                        "means": dict(zip(("bounces", "landing_fraction", "minimum_speed", "maximum_speed"), means, strict=True)),
                        "mean_intervals": dict(
                            zip(
                                ("bounces", "landing_fraction", "minimum_speed", "maximum_speed"),
                                cattrs.unstructure(mean_intervals),
                                strict=True,
                            )
                        ),
                        "outcome_counts": {side: sum(value.outcome == side for value in values) for side in ("left", "right")},
                        "rounds": cattrs.unstructure(values),
                    }
                )
            for axis, title, xlabel in zip(
                axes,
                ("Inferred reflections / bounces", "Where the ball ends", "Absolute minimum speed", "Absolute maximum speed"),
                ("Contact candidates per drop", "Final x / board width", "Minimum speed (pixels/second)", "Maximum speed (pixels/second)"),
                strict=True,
            ):
                axis.set(title=title, xlabel=xlabel, ylabel="Drop count")
                axis.legend(fontsize=7)
            axes[1].axvline(0.5, color=palette.foreground, alpha=0.4)
            name = f"distributions-n-{selection_name}-page-{page:02d}.png"
            artifacts[name] = save_figure(figure, output / name)
        selected_report["runs"] = reports
        comparisons.append(selected_report)
    renderer_inputs = source_digests(
        (
            "studies/distributions/rendering.py",
            "studies/distributions/metrics.py",
            "studies/uncertainty.py",
            "visualization/style.py",
            "visualization/provenance.py",
        )
    )
    report: dict[str, object] = {
        "sampling": "first N complete drops in each explicitly selected dataset's stable filename order",
        "bounce_measurement": "geometry-supported contact candidates, one-frame timing uncertainty; floor settlement is separate",
        "velocity_measurement": "speed is the nonnegative Euclidean norm of full-round finite-difference velocity, including launch",
        "uncertainty": "Shaded vertical spans are pointwise 95% independent-drop percentile-bootstrap intervals for each mean, "
        "with 1000 explicit seeded replicates. Histogram counts themselves remain the exact retained counts. "
        "These sampling intervals do not bound contact-inference, measurement-rounding or physical-model error.",
        "palette_sha256": palette.sha256,
        "renderer_sha256": renderer_inputs["studies/distributions/rendering.py"],
        "renderer_inputs": renderer_inputs,
        "comparisons": comparisons,
        "artifacts": artifacts,
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "distributions.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    _LOGGER.info("Saved distribution comparisons and exact per-drop metrics")
    return report
