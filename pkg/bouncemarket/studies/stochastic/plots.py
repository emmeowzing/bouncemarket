"""
Render saved stochastic evidence with separate model, sampling and finite-future uncertainty roles.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.studies.stochastic.provenance import study_sources
from bouncemarket.studies.stochastic.records import Estimate
from bouncemarket.studies.stochastic.storage import read_study, write_record
from bouncemarket.visualization.style import check_layout_bounds, create_figure, save_figure, theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from bouncemarket.studies.stochastic.records import StudyPlan, StudyReport

__all__ = ["render_study"]

_LOGGER = logging.getLogger(__name__)


def _curve(axis: Axes, x: list[float], values: list[Estimate], label: str, color: str, style: str = "-") -> None:
    """
    Draw supported parent-bootstrap estimates without converting unavailable evidence to zero.

    Args:
        axis (Axes): Owned styled plotting axis.
        x (list[float]): Matching physical depths or retained future budgets.
        values (list[Estimate]): Point estimates and pointwise whole-parent intervals.
        label (str): Concise legend identity.
        color (str): Reviewed palette role.
        style (str): Redundant line-style identity.

    Returns:
        None: Adds a line and its available parent-bootstrap band.
    """
    points = [value.value if value.value is not None else np.nan for value in values]
    axis.plot(x, points, style, marker="o", ms=3, color=color, label=label)
    lower = [value.lower if value.lower is not None else np.nan for value in values]
    upper = [value.upper if value.upper is not None else np.nan for value in values]
    axis.fill_between(x, lower, upper, color=color, alpha=0.13)


def _finish(figure: Figure, axes: list[Axes], caption: str, destination: Path, name: str) -> str:
    """
    Finalize readable legends and a scope caption before exclusive artifact publication.

    Args:
        figure (Figure): Owned Agg canvas.
        axes (list[Axes]): Visible data panels.
        caption (str): Short statistical qualification within reserved footer space.
        destination (Path): Existing owned output root.
        name (str): New PNG filename.

    Returns:
        str: Exact final artifact digest.
    """
    for axis in axes:
        handles, _ = axis.get_legend_handles_labels()
        if handles:
            axis.legend(fontsize=8, loc="best")
    figure.text(0.5, 0.025, caption, ha="center", va="bottom", fontsize=8, color=theme().foreground)
    check_layout_bounds(figure)
    return save_figure(figure, destination / name)


def _comparison(plan: StudyPlan, report: StudyReport, destination: Path, *, expected: bool) -> tuple[str, str]:
    """
    Compare fixed causal-input models on either original outcomes or matched fresh future distributions.

    Args:
        plan (StudyPlan): Frozen model and physical checkpoint declarations.
        report (StudyReport): Complete saved numerical evidence.
        destination (Path): New owned rendering destination.
        expected (bool): Select matched-future scores and mechanical oracle diagnostics.

    Returns:
        tuple[str, str]: Published filename and exact digest.
    """
    title = "Fresh-future predictability and model scores" if expected else "Causal observed-input comparison"
    question = (
        "How close do observed-input models come to full-state limits on the same resampled futures?"
        if expected
        else "Do causal velocity or recent observed frames improve predictions on the same held-out drops?"
    )
    figure, axes = create_figure(title, question, columns=2, footer_lines=2)
    depth = [value * 100 for value in plan.settings.checkpoints]
    for method, color, style in zip(plan.methods, theme().colors, ("-", "--", ":"), strict=True):
        scores = (
            [item for item in report.expected_scores if item.method == method.name]
            if expected
            else [item for item in report.partition_scores if item.method == method.name and item.partition == "test"]
        )
        _curve(axes[0], depth, [item.accuracy for item in scores], method.label, color, style)
        _curve(axes[1], depth, [item.brier for item in scores], method.label, color, style)
    if expected:
        for axis, field, envelope in zip(axes, ("accuracy", "brier_floor"), ("accuracy_mc", "brier_mc"), strict=True):
            _curve(axis, depth, [getattr(item, field) for item in report.ceilings], "Full-state estimate", theme().foreground, "--")
            bounds = [getattr(item, envelope) for item in report.ceilings]
            axis.fill_between(
                depth,
                [value[0] for value in bounds],
                [value[1] for value in bounds],
                color="grey",
                alpha=0.18,
                label="Finite-cohort MC envelope",
            )
        _curve(axes[0], depth, [item.crossfit_accuracy for item in report.ceilings], "Cross-fitted majority", "grey", ":")
    for axis, label in zip(axes, ("Accuracy (higher is better)", "Brier score (lower is better)"), strict=True):
        axis.set(xlabel="Observed floor depth (%)", ylabel=label)
    count = len(plan.replay_ids) if expected else len(plan.test_ids)
    caption = (
        f"{count} independent parent drops; {len(plan.settings.seeds)} fixed fits averaged within each drop. "
        "Colored bands: parent bootstrap.\n"
        + (
            "Grey: pointwise finite-state MC envelope; plugin accuracy is upward biased. Synthetic future-resampling law only."
            if expected
            else "Pointwise paired gains are retained in the report. Retained outer test reused exploratorily; no live confirmation."
        )
    )
    name = "future-predictability.png" if expected else "observed-input-ablation.png"
    return name, _finish(figure, axes, caption, destination, name)


def _contacts(report: StudyReport, destination: Path) -> tuple[str, str]:
    """
    Present one-draw sensitivity alongside target eligibility and later physical-pin alignment.

    Args:
        report (StudyReport): Saved paired replay summaries.
        destination (Path): Owned new rendering root.

    Returns:
        tuple[str, str]: Published filename and exact digest.
    """
    figure, axes = create_figure(
        "Single-contact random-draw sensitivity",
        "How often does changing one future pin draw change the landing side, and when is that draw reached?",
        columns=3,
        footer_lines=2,
    )
    for contact, color, style in zip((1, 2, 3), theme().colors, ("-", "--", ":"), strict=True):
        scores = [item for item in report.contacts if item.contact == contact]
        depth = [item.depth * 100 for item in scores]
        label = f"Future contact {contact}"
        _curve(axes[0], depth, [item.flip_rate for item in scores], label, color, style)
        axes[1].plot(depth, [item.eligible_pairs / item.total_pairs for item in scores], style, marker="o", color=color, label=label)
        axes[2].plot(
            depth,
            [item.physical_pin_match_rate if item.physical_pin_match_rate is not None else np.nan for item in scores],
            style,
            marker="o",
            color=color,
            label=label,
        )
    for axis, label in zip(
        axes, ("Side flips / eligible pairs", "Target reach / declared pairs", "Later contact-index pin match"), strict=True
    ):
        axis.set(xlabel="Observed floor depth (%)", ylabel=label, ylim=(-0.03, 1.03))
    name = "contact-sensitivity.png"
    return name, _finish(
        figure,
        axes,
        "Only the selected draw changes; later uniforms stay matched by contact index. Physical pins can diverge.\n"
        "Bands resample original parents. Sensitivity does not identify the fraction of model errors caused by randomness.",
        destination,
        name,
    )


def _convergence(report: StudyReport, destination: Path) -> tuple[str, str]:
    """
    Show retained-future budget diagnostics without resimulation or fit selection.

    Args:
        report (StudyReport): Saved prefix-budget estimates.
        destination (Path): Owned new rendering root.

    Returns:
        tuple[str, str]: Published filename and digest.
    """
    figure, axes = create_figure(
        "Finite-future replay budget",
        "How do full-state estimates change as more of the same independent futures are retained?",
        columns=2,
        footer_lines=2,
    )
    colors = (*theme().colors, theme().foreground, "#727272")
    for depth, color in zip(sorted({item.depth for item in report.convergence}), colors, strict=False):
        scores = [item for item in report.convergence if item.depth == depth]
        budgets = [float(item.replays) for item in scores]
        _curve(axes[0], budgets, [item.plugin_accuracy for item in scores], f"{depth:.0%} plugin", color)
        _curve(axes[0], budgets, [item.crossfit_accuracy for item in scores], "_crossfit", color, "--")
        _curve(axes[1], budgets, [item.unbiased_brier_floor for item in scores], f"{depth:.0%} depth", color)
    for axis, label in zip(axes, ("Accuracy (solid plugin; dashed cross-fit)", "Unbiased conditional Brier floor"), strict=True):
        axis.set(xlabel="Independent futures per state (log scale)", ylabel=label, xscale="log")
    name = "replay-convergence.png"
    return name, _finish(
        figure,
        axes,
        "Nested prefixes are correlated diagnostics, not new independent cohorts. Bands resample whole parents.\n"
        "Plugin majority accuracy is upward biased; the unbiased finite Brier estimate is deliberately unclipped.",
        destination,
        name,
    )


def _controls(plan: StudyPlan, report: StudyReport, destination: Path) -> tuple[str, str]:
    """
    Keep deterministic no-nudge controls separate from noisy future limits.

    Args:
        plan (StudyPlan): Fixed control parent support.
        report (StudyReport): Exact repeated-control and noisy summaries.
        destination (Path): Owned new output root.

    Returns:
        tuple[str, str]: Published filename and digest.
    """
    figure, axes = create_figure(
        "Noise-off mechanical controls",
        "Do repeated complete-state continuations agree exactly when all future pin nudges are disabled?",
        columns=2,
        footer_lines=2,
    )
    depth = [item.depth * 100 for item in report.ceilings]
    _curve(axes[0], depth, [item.accuracy for item in report.ceilings], "Noisy plugin ceiling", theme().colors[0])
    _curve(axes[1], depth, [item.brier_floor for item in report.ceilings], "Noisy variance floor", theme().colors[0])
    for axis, target, label in zip(axes, (1.0, 0.0), ("Accuracy ceiling", "Brier floor"), strict=True):
        axis.axhline(target, ls="--", color=theme().foreground, label="Noise-off full-state control")
        axis.set(xlabel="Observed floor depth (%)", ylabel=label)
    count = len(plan.replay_ids)
    name = "noise-off-controls.png"
    return name, _finish(
        figure,
        axes,
        "Same noisy-state future-off and separate full no-nudge paths: two exact repeats per state.\n"
        f"Same-launch noisy/no-nudge sides differ for {report.noise_off_launch_flips}/{count} parents. "
        "This is a control, not a live ceiling.",
        destination,
        name,
    )


def _velocities(report: StudyReport, destination: Path) -> tuple[str, str]:
    """
    Diagnose causal observed derivatives against hidden mechanics after fitting has frozen.

    Args:
        report (StudyReport): Saved derivative and recent-contact diagnostics.
        destination (Path): Owned new output root.

    Returns:
        tuple[str, str]: Published filename and digest.
    """
    figure, axes = create_figure(
        "Observed velocity reconstruction",
        "How much do trailing observed velocities differ from the true mechanical snapshot velocities?",
        columns=2,
        footer_lines=2,
    )
    depth = [item.depth * 100 for item in report.velocity]
    _curve(axes[0], depth, [item.vx_rmse for item in report.velocity], "vx", theme().colors[0])
    _curve(axes[0], depth, [item.vy_rmse for item in report.velocity], "vy", theme().colors[2], "--")
    axes[0].set(xlabel="Observed floor depth (%)", ylabel="Velocity RMSE (pixels / second)")
    axes[1].plot(depth, [item.near_pin_drops / item.parent_drops for item in report.velocity], "o-", color=theme().colors[1])
    axes[1].set(xlabel="Observed floor depth (%)", ylabel="Snapshots with pin in derivative window", ylim=(0, 1))
    name = "velocity-reconstruction.png"
    return name, _finish(
        figure,
        axes,
        "Trailing three timestamped served positions; no future samples. Hidden true velocity is diagnostic only.\n"
        "RMSE bands transform whole-parent mean-square bootstrap intervals; contacts can invalidate smooth derivative assumptions.",
        destination,
        name,
    )


def render_study(source: Path, destination: Path) -> dict[str, str]:
    """
    Redraw verified saved reports without fitting, collection or mechanical replay.

    Args:
        source (Path): Existing completed source-bound study.
        destination (Path): New exclusive rendering root.

    Returns:
        dict[str, str]: New artifact filenames and exact PNG digests.
    """
    plan, report = read_study(source)
    destination.mkdir(parents=True, exist_ok=False)
    _LOGGER.info("Rendering six saved-data stochastic study figures")
    artifacts = dict(
        (
            _comparison(plan, report, destination, expected=True),
            _comparison(plan, report, destination, expected=False),
            _contacts(report, destination),
            _convergence(report, destination),
            _controls(plan, report, destination),
            _velocities(report, destination),
        )
    )
    write_record(
        {
            "plan_sha256": report.plan_sha256,
            "report_sha256": hashlib.sha256((source / "data/study-report.json").read_bytes()).hexdigest(),
            "rendering_source_sha256": study_sources(),
            "palette_sha256": theme().sha256,
            "artifacts": artifacts,
            "inference_or_simulation_during_render": False,
            "canvas_bounds_checked": True,
        },
        destination / "plot-receipt.json",
        pretty=True,
    )
    _LOGGER.info("Published all six saved-data figures with numerical/source/palette receipts")
    return artifacts
