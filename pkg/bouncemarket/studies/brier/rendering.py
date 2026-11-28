"""
Render Brier time panels and retain full-precision evidence receipts.
"""

from __future__ import annotations

import csv
import json
import logging
import math
from pathlib import Path

import cattrs

from bouncemarket.studies.brier.decomposition import _REFERENCE
from bouncemarket.studies.brier.records import BrierCurveIntervals, BrierReport, BrierStudy
from bouncemarket.studies.brier.uncertainty import component_intervals
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme

__all__ = ["render_brier_study"]

_LOGGER = logging.getLogger(__name__)


def render_brier_study(study: BrierStudy, output: Path, *, source_sha256: tuple[str, ...] = ()) -> Path:
    """
    Save the three time panels, exact values, causal selections, and renderer/input receipts.

    Args:
        study (BrierStudy): Pure matched-cohort measurements.
        output (Path): New directory; existing evidence is never overwritten.
        source_sha256 (tuple[str, ...]): Exact external report/model/dataset digests collected by the caller.

    Returns:
        Path: Newly written JSON report beside the PNG and full-precision CSV.

    Raises:
        ValueError: If the output already contains evidence.
    """
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new Brier-study directory")
    output.mkdir(parents=True, exist_ok=True)
    _LOGGER.info("Rendering three Brier components for %d methods and %d common drops", len(study.curves), len(study.round_ids))
    palette = theme()
    figure, axes = create_figure(
        "Brier decomposition throughout the drops",
        "How do reliability, resolution, and outcome uncertainty evolve with observed round time?",
        rows=3,
        legend_rows=math.ceil(len(study.curves) / min(3, max(1, len(study.curves)))),
        footer_lines=4,
    )
    components = (
        ("reliability", "Reliability (lower is better)"),
        ("resolution", "Resolution (subtracted from BS)"),
        ("uncertainty", "Uncertainty (outcome mix)"),
    )
    intervals = tuple(
        BrierCurveIntervals(
            curve.label, tuple(component_intervals(point, probability_decimals=study.probability_decimals) for point in curve.points)
        )
        for curve in study.curves
    )
    for axis, (attribute, label) in zip(axes, components, strict=True):
        for index, curve in enumerate(study.curves):
            bounds = [getattr(point, attribute) for point in intervals[index].points]
            axis.fill_between(
                [point.seconds for point in curve.points],
                [item.lower if item.lower is not None else math.nan for item in bounds],
                [item.upper if item.upper is not None else math.nan for item in bounds],
                color=palette.colors[index % len(palette.colors)],
                alpha=0.13,
                step="post",
            )
            axis.plot(
                [point.seconds for point in curve.points],
                [getattr(point.components, attribute) for point in curve.points],
                color=palette.colors[index % len(palette.colors)],
                linestyle=("-", "--", ":", "-.")[index % 4],
                marker="o" if len(curve.points) == 1 else None,
                drawstyle="steps-post",
                label=curve.label,
            )
        axis.set(xlabel="Observed round time since launch (seconds)", ylabel=label, ylim=(-0.015, 1.015))
        if not study.curves:
            axis.text(0.5, 0.5, study.missing_reason or "No shared evidence", ha="center", transform=axis.transAxes)
    if study.curves:
        axes[0].legend(fontsize=8, ncol=min(3, len(study.curves)), loc="lower center", bbox_to_anchor=(0.5, 1.02))
    rounding = (
        "issued probabilities" if study.probability_decimals is None else f"probabilities rounded to {study.probability_decimals} decimals"
    )
    modes = {curve.mode for curve in study.curves}
    if modes == {"online_committed"}:
        provenance = "Committed online forecasts"
    elif modes and all(mode.startswith("retrospective_") for mode in modes):
        provenance = "Retrospective fixed-model replay; training-binding coverage is recorded in JSON"
    else:
        provenance = "Source modes and missing evidence are recorded in JSON"
    figure.text(
        0.5,
        0.22 / figure.get_figheight(),
        f"BS = reliability - resolution + uncertainty; {rounding}\n"
        f"n = {len(study.round_ids)} independent drops at every cutoff; empirical terms, uncorrected for small-sample bias\n"
        f"{provenance}\n"
        "95% drop-bootstrap shading where individual forecasts are retained; legacy sampling bounds otherwise unavailable.",
        color=palette.foreground,
        ha="center",
        fontsize=9,
        va="bottom",
    )
    artifact = save_figure(figure, output / "brier-time.png")
    with (output / "brier-time.csv").open("x", encoding="utf-8") as stream:
        stream.write(
            "method,seconds,rounds,probability_groups,singleton_groups,reliability,resolution,uncertainty,brier_score,raw_brier_score,maximum_age_seconds\n"
        )
        writer = csv.writer(stream)
        for curve in study.curves:
            for point in curve.points:
                value = point.components
                writer.writerow(
                    (
                        curve.label,
                        point.seconds,
                        value.rounds,
                        value.probability_groups,
                        value.singleton_groups,
                        value.reliability,
                        value.resolution,
                        value.uncertainty,
                        value.brier_score,
                        value.raw_brier_score,
                        point.maximum_age_seconds,
                    )
                )
    # Calculations and rendering now have separate owners; retain each source binding.
    renderer_inputs = source_digests(
        (
            "studies/brier/records.py",
            "studies/brier/decomposition.py",
            "studies/brier/alignment.py",
            "studies/brier/rendering.py",
            "studies/brier/uncertainty.py",
            "studies/uncertainty.py",
            "visualization/style.py",
            "visualization/provenance.py",
        )
    )
    renderer_inputs["palette"] = palette.sha256
    report = BrierReport(
        study,
        "BS = reliability - resolution + uncertainty",
        "Identical issued probabilities; optional rounding explicitly changes the decomposed score. No approximate bin means.",
        "Latest forecast at or before each motion-time cutoff; one per shared drop, fixed cohort and common interval. "
        "No future interpolation.",
        "Outcome uncertainty stays constant for a fixed cohort. Singleton probability groups can make resolution equal uncertainty; "
        "this does not establish predictive skill. Shading is a pointwise 95% joint independent-drop bootstrap interval. "
        "Legacy reports without per-drop forecasts retain unavailable sampling bounds; "
        "bootstrap intervals do not remove small-sample bias.",
        _REFERENCE,
        source_sha256,
        renderer_inputs,
        {"brier-time.png": artifact},
        intervals,
    )
    destination = output / "brier-study.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(cattrs.unstructure(report), stream, indent=2, allow_nan=False)
        stream.write("\n")
    _LOGGER.info("Saved three Brier time panels, full-precision values, and causal frame selections")
    return destination
