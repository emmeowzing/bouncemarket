"""
Render saved hybrid depth, reconstruction, calibration and causal revision evidence without fitting or simulation.
"""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.studies.necessity.storage import write_record
from bouncemarket.studies.uncertainty import binomial_interval, mean_interval
from bouncemarket.trajectories.serialization import load_trajectory
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from bouncemarket.studies.hybrid.records import HybridMetric, HybridObservation, HybridReport

__all__ = ["render_hybrid_report"]

_LOGGER = logging.getLogger(__name__)


def _primary(report: HybridReport, method: str, *, phase: str = "test") -> HybridMetric:
    """
    Resolve one saved primary summary without selecting a method from test outcomes.

    Args:
        report (HybridReport): Completed immutable report.
        method (str): Explicit frozen method identity.
        phase (str): Explicit retained partition or sensitivity.

    Returns:
        HybridMetric: Matching saved summary.
    """
    return next(
        item for item in report.metrics if item.phase == phase and item.method == method and item.seconds == report.settings.primary_seconds
    )


def _group(report: HybridReport, method: str, *, phase: str = "test") -> tuple[HybridObservation, ...]:
    """
    Resolve independent-drop observations for an explicit primary comparison.

    Args:
        report (HybridReport): Completed immutable report.
        method (str): Explicit fixed method identity.
        phase (str): Explicit partition or sensitivity.

    Returns:
        tuple[HybridObservation, ...]: Pre-close primary observations, including abstentions.
    """
    return tuple(
        item
        for item in report.observations
        if item.phase == phase and item.method == method and item.seconds == report.settings.primary_seconds and item.modeled_open
    )


def _losses(group: tuple[HybridObservation, ...]) -> tuple[float, ...]:
    """
    Apply the declared neutral fallback without dropping difficult or late independent examples.

    Args:
        group (tuple[HybridObservation, ...]): Unique independent-drop observations.

    Returns:
        tuple[float, ...]: One squared probability error per eligible drop.
    """
    return tuple(
        ((item.probability_right if item.probability_right is not None and item.deadline_met else 0.5) - item.outcome_right) ** 2
        for item in group
    )


def render_hybrid_report(report: HybridReport, output: Path, *, evidence: Path) -> dict[str, str]:
    """
    Render the complete retained depth study and preselected illustrations without reacquisition, inference or fitting.

    Args:
        report (HybridReport): Strictly loaded complete numerical report.
        output (Path): Owned destination for new PNGs and artifact receipts.
        evidence (Path): Original study root with its retained raw rounds, used only for illustrative measured paths.

    Returns:
        dict[str, str]: Exact PNG artifact hashes and a separate source/palette/uncertainty receipt.
    """
    palette = theme()
    artifacts = {}

    # Seed spread is model variation on shared outcomes; independent-drop sampling intervals appear in the separate control plot.
    figure, axes = create_figure(
        "How much contact-network depth helps?",
        "Does more depth improve pre-close Brier when capacity and runtime are controlled?",
        columns=2,
        footer_lines=2,
    )
    for axis, track in zip(axes, ("fixed", "matched"), strict=True):
        for depth in report.settings.depths:
            methods = tuple(item for item in report.methods if item.track == track and len(item.hidden_layers) == depth)
            values = tuple(_primary(report, item.key).brier for item in methods)
            finite = tuple(value for value in values if value is not None)
            if finite:
                axis.vlines(depth, min(finite), max(finite), color=palette.colors[0], lw=2)
                axis.scatter([depth] * len(finite), finite, color=palette.colors[2], s=24)
                axis.scatter([depth], [math.fsum(finite) / len(finite)], marker="_", color=palette.foreground, s=130)
        axis.axhline(0.25, color=palette.grid, ls="--", label="Neutral Brier 0.25")
        axis.set(
            title=f"Fixed width {report.settings.width}"
            if track == "fixed"
            else f"Exactly {report.settings.matched_parameters} parameters",
            xlabel="Hidden layers",
            ylabel="Pre-close Brier (lower is better)",
        )
        axis.set_xticks(report.settings.depths)
        axis.legend()
    figure.text(
        0.5,
        0.045,
        "Dots/ranges: initialization seeds on the same drops, not independent outcome samples. Missing/late forecasts use P=0.5.\n"
        "Previously examined outer outcomes are reused; the selected law was frozen using selection drops only.",
        ha="center",
        fontsize=9,
    )
    artifacts["depth-comparison.png"] = save_figure(figure, output / "depth-comparison.png")

    figure, axes = create_figure(
        "Contact depth and compute cost", "What capacity and measured call latency accompany each depth?", columns=2, footer_lines=1
    )
    for track, color in zip(("fixed", "matched"), palette.colors, strict=False):
        depths, counts, latencies = [], [], []
        for depth in report.settings.depths:
            methods = tuple(item for item in report.methods if item.track == track and len(item.hidden_layers) == depth)
            if not methods:
                continue
            depths.append(depth)
            counts.append(methods[0].parameters)
            latencies.append(1000 * max((_primary(report, item.key).elapsed_p95 or 0) for item in methods))
        axes[0].plot(depths, counts, "o-", label=track, color=color)
        axes[1].plot(depths, latencies, "o-", label=track, color=color)
    axes[0].set(xlabel="Hidden layers", ylabel="Actual learned scalars", yscale="log")
    axes[1].axhline(report.settings.forecast_seconds * 1000, ls="--", color=palette.grid, label="Common cap")
    axes[1].set(xlabel="Hidden layers", ylabel="Worst seed p95 full call (ms)")
    for axis in axes:
        axis.legend()
    figure.text(
        0.5,
        0.055,
        "Native inference uses portable arithmetic, including every simulated contact. Measured latency is local execution evidence.",
        ha="center",
        fontsize=9,
    )
    artifacts["depth-runtime.png"] = save_figure(figure, output / "depth-runtime.png")

    controls = tuple(
        dict.fromkeys(
            (
                "neutral-half",
                "direct-default",
                "published-physics",
                "launch-mesh",
                "raw-shallow",
                "native-scalar",
                report.selected,
                "selected-calibrated",
            )
        )
    )
    figure, axes = create_figure(
        "Selected hybrid versus simple controls",
        "Does the frozen selected law improve outcome Brier on the same eligible drops?",
        footer_lines=2,
    )
    axis = axes[0]
    for index, method in enumerate(controls):
        group = _group(report, method)
        values = _losses(group)
        interval = mean_interval(values, seed=report.settings.seeds[0], samples=report.settings.bootstrap_samples)
        point = _primary(report, method)
        if point.brier is not None and interval.lower is not None and interval.upper is not None:
            axis.errorbar(
                index,
                point.brier,
                yerr=[[point.brier - min(point.brier, interval.lower)], [max(point.brier, interval.upper) - point.brier]],
                fmt="o",
                color=palette.colors[index % 3],
                capsize=4,
            )
            axis.annotate(
                f"{point.available}/{point.eligible}",
                (index, point.brier),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    axis.set_xticks(range(len(controls)), [value.replace("-", "\n") for value in controls], fontsize=8)
    axis.set(ylabel="Brier; 95% independent-drop bootstrap", ylim=(0, 1))
    figure.text(
        0.5,
        0.045,
        "Labels: on-time supported / eligible drops. Abstentions use neutral fallback; calibration uses the same raw forecasts.\n"
        "Intervals describe held-out sampling, separately from finite state-support and contact measurement ambiguity.",
        ha="center",
        fontsize=9,
    )
    artifacts["outcome-comparison.png"] = save_figure(figure, output / "outcome-comparison.png")

    figure, axes = create_figure(
        "Calibration and usable forecast coverage",
        "How do stated probabilities compare with outcomes, and how often is there support?",
        columns=2,
        footer_lines=2,
    )
    for method, color in zip((report.selected, "selected-calibrated", "direct-default"), palette.colors, strict=True):
        group = _group(report, method)
        for index in range(4):
            selected = tuple(
                item
                for item in group
                if item.probability_right is not None and item.deadline_met and min(3, int(item.probability_right * 4)) == index
            )
            if not selected:
                continue
            probability = math.fsum(float(item.probability_right) for item in selected if item.probability_right is not None) / len(
                selected
            )
            rate = sum(item.outcome_right for item in selected) / len(selected)
            interval = binomial_interval(sum(item.outcome_right for item in selected), len(selected))
            if interval.lower is not None and interval.upper is not None:
                axes[0].errorbar(
                    probability,
                    rate,
                    yerr=[[rate - interval.lower], [interval.upper - rate]],
                    fmt="o",
                    capsize=3,
                    color=color,
                    label=method
                    if index
                    == min(
                        min(3, int(float(item.probability_right) * 4))
                        for item in group
                        if item.probability_right is not None and item.deadline_met
                    )
                    else None,
                )
                axes[0].annotate(str(len(selected)), (probability, rate), xytext=(5, 4), textcoords="offset points", fontsize=8)
        metrics = sorted((item for item in report.metrics if item.phase == "test" and item.method == method), key=lambda item: item.seconds)
        axes[1].plot(
            [item.seconds for item in metrics],
            [item.available / item.eligible if item.eligible else math.nan for item in metrics],
            "o-",
            color=color,
            label=method,
        )
    axes[0].plot((0, 1), (0, 1), "--", color=palette.grid)
    axes[0].set(xlabel="Mean issued P(right)", ylabel="Observed right fraction; exact 95% interval", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(xlabel="Motion time (s)", ylabel="On-time supported fraction", ylim=(0, 1.05))
    for axis in axes:
        axis.legend(fontsize=8)
    figure.text(
        0.5,
        0.045,
        "Calibration bins count independent drops at the primary cutoff. Sparse or empty bins do not establish calibration.\n"
        "The separate five-drop calibration partition fixed shrinkage before these exploratory test outcomes were scored.",
        ha="center",
        fontsize=9,
    )
    artifacts["calibration-and-coverage.png"] = save_figure(figure, output / "calibration-and-coverage.png")

    figure, axes = create_figure(
        "Native contact law and measurement controls",
        "How do bounded learned contact responses and native position errors differ from the old velocity proxy?",
        rows=2,
        columns=2,
        footer_lines=2,
    )
    methods_by_key = {item.key: item for item in report.methods}
    speeds, tangents = np.linspace(20, 600, 60), np.linspace(0, 400, 40)
    for axis, key in zip(axes[:3], (report.selected, "raw-shallow", "native-scalar"), strict=True):
        contact_method = methods_by_key[key]
        response = np.asarray(
            [
                [
                    contact_method.correction.coefficient(float(speed), float(tangent), "pin", 0.85)
                    if contact_method.correction is not None
                    else 0.85
                    for speed in speeds
                ]
                for tangent in tangents
            ]
        )
        shown = axis.imshow(response, origin="lower", extent=(20, 600, 0, 400), aspect="auto", vmin=0.7, vmax=1, cmap="YlGn")
        axis.set(title=key, xlabel="Incoming normal speed (px/s)", ylabel="Absolute tangent speed (px/s)")
        figure.colorbar(shown, ax=axis, label="Restitution", fraction=0.05)
    local_controls = tuple(dict.fromkeys(("published-physics", "raw-shallow", "native-scalar", report.selected)))
    local_values = [float(report.measurement_summary.get(f"test_position_mse:{key}", math.nan)) for key in local_controls]
    axes[3].bar(range(len(local_controls)), local_values, color=palette.colors[0])
    axes[3].set_xticks(range(len(local_controls)), [key.replace("-", "\n") for key in local_controls], fontsize=8)
    axes[3].set(ylabel="Held-out native position-box MSE (px squared)")
    figure.text(
        0.5,
        0.045,
        "Training minimizes reconstruction over separate sampled timing/state hypotheses; it does not average their paths.\n"
        "Local reconstruction error and outcome Brier answer different questions. A real-data measurement-bias cause is not established.",
        ha="center",
        fontsize=9,
    )
    artifacts["contact-response-and-reconstruction.png"] = save_figure(figure, output / "contact-response-and-reconstruction.png")

    figure, axes = create_figure(
        "Outcome evidence through motion time",
        "Does the apparent improvement persist when the same drops are kept at every cutoff?",
        columns=2,
        footer_lines=1,
    )
    for method, color in zip((report.selected, "selected-calibrated", "direct-default"), palette.colors, strict=True):
        for axis, phase in zip(axes, ("test", "test-fixed-cohort"), strict=True):
            metrics = sorted(
                (item for item in report.metrics if item.phase == phase and item.method == method), key=lambda item: item.seconds
            )
            axis.plot(
                [item.seconds for item in metrics],
                [item.brier if item.brier is not None else math.nan for item in metrics],
                "o-",
                color=color,
                label=method,
            )
            if method == report.selected:
                for item in metrics:
                    if item.brier is not None:
                        axis.annotate(
                            f"n={item.eligible}", (item.seconds, item.brier), xytext=(3, 6), textcoords="offset points", fontsize=8
                        )
    for axis, label in zip(axes, ("Available pre-close cohort at each time", "Common pre-close cohort at every time"), strict=True):
        axis.axhline(0.25, ls="--", color=palette.grid)
        axis.set(title=label, xlabel="Motion time (s)", ylabel="Brier with neutral abstention fallback")
        axis.legend(fontsize=8)
    figure.text(
        0.5,
        0.055,
        "Changing outcome mix can change a time curve. The right panel holds the independent-drop cohort fixed.",
        ha="center",
        fontsize=9,
    )
    artifacts["time-and-common-cohort.png"] = save_figure(figure, output / "time-and-common-cohort.png")

    figure, axes = create_figure(
        "Selected-model history and runtime sensitivity",
        "How much do support and pre-close Brier depend on retained history and compute allowance?",
        columns=2,
        footer_lines=1,
    )
    phases = ("history-6", "test", "history-120", "budget-25ms", "budget-200ms")
    labels = ("6 frames", "30 frames\n100 ms", "120 frames", "25 ms", "200 ms")
    for index, phase in enumerate(phases):
        item = _primary(report, report.selected, phase=phase)
        if item.brier is not None:
            interval = mean_interval(
                _losses(_group(report, report.selected, phase=phase)),
                seed=report.settings.seeds[0],
                samples=report.settings.bootstrap_samples,
            )
            if interval.lower is not None and interval.upper is not None:
                axes[0].errorbar(
                    index,
                    item.brier,
                    yerr=[[item.brier - min(item.brier, interval.lower)], [max(item.brier, interval.upper) - item.brier]],
                    fmt="o",
                    color=palette.colors[0],
                    capsize=4,
                )
            axes[1].bar(index, item.available / item.eligible if item.eligible else 0, color=palette.colors[2])
    for axis in axes:
        axis.set_xticks(range(len(phases)), labels, fontsize=8)
    axes[0].set(ylabel="Brier; 95% independent-drop bootstrap")
    axes[1].set(ylabel="On-time supported / eligible", ylim=(0, 1.05))
    figure.text(
        0.5,
        0.055,
        "Weights stay frozen. These test sensitivities do not select a new model, history setting or runtime budget.",
        ha="center",
        fontsize=9,
    )
    artifacts["history-and-runtime-sensitivity.png"] = save_figure(figure, output / "history-and-runtime-sensitivity.png")

    variations = []
    for ordinal, round_id in enumerate(report.partitions["test"][:3], start=1):
        trajectory = load_trajectory(evidence / "data/rounds" / f"round-{round_id}.json")
        figure, axes = create_figure(
            f"Preselected held-out example {ordinal}: {trajectory.outcome}",
            "How do separate native hypotheses revise the forecast before the modeled close?",
            columns=2,
            footer_lines=2,
        )
        axes[0].scatter([pin[0] for pin in trajectory.board.pins], [pin[1] for pin in trajectory.board.pins], s=10, color=palette.grid)
        axes[0].plot(
            [sample.x for sample in trajectory.samples], [sample.y for sample in trajectory.samples], color=palette.colors[0], lw=1
        )
        axes[0].set(
            xlim=(0, trajectory.board.width),
            ylim=(trajectory.board.height, 0),
            xlabel="Measured x (px)",
            ylabel="Measured y (px)",
            title=f"Measured path; {round_id}",
        )
        for method, color in zip((report.selected, "direct-default"), (palette.colors[2], palette.colors[0]), strict=True):
            trace_group = sorted(
                (
                    item
                    for item in report.observations
                    if item.phase == "illustration" and item.round_id == round_id and item.method == method and item.modeled_open
                ),
                key=lambda item: item.seconds,
            )
            times = [item.seconds for item in trace_group]
            probabilities = [item.probability_right if item.probability_right is not None else math.nan for item in trace_group]
            axes[1].plot(times, probabilities, label=method, color=color)
            if method == report.selected:
                axes[1].fill_between(
                    times,
                    [item.lower if item.lower is not None else math.nan for item in trace_group],
                    [item.upper if item.upper is not None else math.nan for item in trace_group],
                    color=color,
                    alpha=0.18,
                    label="Finite state-support range",
                )
                axes[1].plot(
                    times,
                    [0.5 + report.calibration_scale * (value - 0.5) for value in probabilities],
                    ":",
                    color=palette.foreground,
                    label="Selected + reserved calibration",
                )
            revisions = [
                abs(right - left)
                for left, right in zip(probabilities[:-1], probabilities[1:], strict=True)
                if math.isfinite(left) and math.isfinite(right)
            ]
            variations.append(
                (ordinal, method, math.fsum(revisions), sum(not math.isfinite(value) for value in probabilities), len(revisions))
            )
        axes[1].axhline(0.5, color=palette.grid, ls="--")
        axes[1].set(xlabel="Motion time (s)", ylabel="Issued P(right)", ylim=(-0.02, 1.02))
        axes[1].legend(fontsize=8)
        figure.text(
            0.5,
            0.045,
            "Examples are the first three sorted test IDs declared before replay, including failures and abstention gaps.\n"
            "Shading is conditional finite-state uncertainty, not a continuous enclosure or a held-out calibration confidence interval.",
            ha="center",
            fontsize=9,
        )
        name = f"held-out-example-{ordinal:02d}.png"
        artifacts[name] = save_figure(figure, output / name)
    figure, axes = create_figure(
        "Probability revisions on the preselected examples",
        "Do new observations produce large adjacent forecast changes or explicit support gaps?",
        columns=2,
        footer_lines=1,
    )
    for method, color, offset in ((report.selected, palette.colors[2], -0.18), ("direct-default", palette.colors[0], 0.18)):
        rows = tuple(item for item in variations if item[1] == method)
        axes[0].bar([item[0] + offset for item in rows], [item[2] for item in rows], width=0.36, color=color, label=method)
        axes[1].bar([item[0] + offset for item in rows], [item[3] for item in rows], width=0.36, color=color, label=method)
    axes[0].set(ylabel="Sum of adjacent absolute P(right) revisions")
    axes[1].set(ylabel="Unavailable pre-close sampled cutoffs")
    for axis in axes:
        axis.set_xticks((1, 2, 3), ("Example 1", "Example 2", "Example 3"))
        axis.legend(fontsize=8)
    figure.text(
        0.5,
        0.055,
        "No smoothing is applied. Revisions bridge only consecutive available cutoffs; support gaps are counted separately.",
        ha="center",
        fontsize=9,
    )
    artifacts["probability-revisions.png"] = save_figure(figure, output / "probability-revisions.png")
    write_record(
        {
            "artifacts": artifacts,
            "source_revision": report.source_revision,
            "runtime_sha256": report.runtime_sha256,
            "continuations": report.continuations,
            "report_sha256": hashlib.sha256((evidence / "data/hybrid-report.json").read_bytes()).hexdigest(),
            "rendering_sha256": source_digests(("studies/hybrid/rendering.py", "visualization/style.py", "studies/uncertainty.py")),
            "palette_sha256": palette.sha256,
            "retrained": False,
            "forecasts_recomputed": False,
            "uncertainty": "Independent-drop score bootstrap and exact binomial reliability intervals; separate finite native-state ranges",
            "example_selection": report.partitions["test"][:3],
        },
        output / "data/hybrid-plot-index.json",
    )
    _LOGGER.info("Rendered %d saved hybrid figures without simulation, fitting or collection", len(artifacts))
    return artifacts
