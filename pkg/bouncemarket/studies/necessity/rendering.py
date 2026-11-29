"""
Render saved physics-first comparisons without acquiring data, changing weights or rerunning timed forecasts.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
from pathlib import Path

import cattrs
import numpy as np

from bouncemarket.physics.server.records import SOURCE_REVISION
from bouncemarket.storage import publish_bytes
from bouncemarket.studies.necessity.records import MethodMetric, NecessityReport
from bouncemarket.studies.necessity.storage import read_report, write_record
from bouncemarket.trajectories.serialization import record_converter
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme

__all__ = ["render_report"]

_LOGGER = logging.getLogger(__name__)


def _number(value: float | None) -> str:
    """
    Render an unavailable measurement distinctly from zero.

    Args:
        value (float | None): Saved scalar measurement.

    Returns:
        str: Compact table value or explicit unavailable marker.
    """
    return f"{value:.4f}" if value is not None else "unavailable"


def _csv(report: NecessityReport) -> bytes:
    """
    Export every method and cutoff with its actual denominator and learned parameter count.

    Args:
        report (NecessityReport): Complete saved comparison.

    Returns:
        bytes: UTF-8 CSV containing all available-cohort score rows.
    """
    stream = io.StringIO(newline="")
    rows = []
    definitions = {method.key: method for method in report.fit.methods}
    converter = record_converter()
    for metric in report.metrics:
        # JSON admits integer spellings for number fields. Normalize through the authoritative record before CSV formatting.
        canonical = converter.structure(cattrs.unstructure(metric), MethodMetric)
        row = cattrs.unstructure(canonical)
        row["learned_parameters"] = definitions[metric.method].learned_parameters
        row["method_available"] = definitions[metric.method].available
        rows.append(row)
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _comparison_table(report: NecessityReport) -> list[str]:
    """
    Generate the primary score table in the repository's canonical GFM alignment.

    Args:
        report (NecessityReport): Saved primary-cutoff scores and fixed method labels.

    Returns:
        list[str]: Header, alignment rule and complete rows requiring no later formatting mutation.
    """
    rows = [("Method", "Fitted scalars", "Usable/eligible drops", "Brier", "Calls", "Utility/eligible drop")]
    metrics = {metric.method: metric for metric in report.metrics if metric.seconds == report.specification.settings.primary_seconds}
    for method in report.fit.methods:
        metric = metrics[method.key]
        rows.append(
            (
                method.label,
                str(method.learned_parameters),
                f"{metric.forecast_drops}/{metric.eligible_drops}",
                _number(metric.brier),
                str(metric.calls),
                _number(metric.utility_per_drop),
            )
        )
    widths = [max(3, *(len(row[index]) for row in rows)) for index in range(len(rows[0]))]
    rendered = [
        "| "
        + " | ".join(
            cell.ljust(width) if index == 0 else cell.rjust(width) for index, (cell, width) in enumerate(zip(row, widths, strict=True))
        )
        + " |"
        for row in rows
    ]
    separator = "| " + " | ".join("-" * width if index == 0 else "-" * (width - 1) + ":" for index, width in enumerate(widths)) + " |"
    return [rendered[0], separator, *rendered[1:]]


def _readme(report: NecessityReport, *, retains_rounds: bool) -> str:
    """
    Explain the primary comparison and evidence limits alongside all retained plots.

    Args:
        report (NecessityReport): Complete source-bound saved evidence.
        retains_rounds (bool): Whether this destination owns raw source copies rather than a presentation-only report.

    Returns:
        str: Study-owned Markdown with bounded navigation and independent-drop denominators.
    """
    settings = report.specification.settings
    lines = [
        "# Is a neural network needed for this decision?",
        "",
        "A physics-first ablation of published zero-weight dynamics, one shared contact coefficient, and a tiny shared contact NN.",
        "",
        "<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->",
        "",
        "- [Result](#result)",
        "- [Figures](#figures)",
        "- [Retained evidence](#retained-evidence)",
        "- [Interpretation](#interpretation)",
        "",
        "<!-- mdformat-toc end -->",
        "",
        "## Result",
        "",
        report.conclusion,
        "",
        f"The primary cutoff was fixed at {settings.primary_seconds:g} seconds before fitting. Every physics method received a "
        f"{settings.forecast_seconds * 1000:g} ms target budget per update, with a declared "
        f"{settings.deadline_slack_seconds * 1000:g} ms quantum/summary allowance. The hypothetical contract cost was "
        f"{settings.call_cost:g} and the required lower-bound edge was {settings.minimum_edge:g}.",
        "",
    ]
    lines.extend(_comparison_table(report))
    lines.extend(
        [
            "",
            report.fit.material_selection,
            "",
            "## Figures",
            "",
            "- [Primary probability error and hypothetical decision value](decision-value.png)",
            "- [Paired NN gains over both non-neural controls](paired-gains.png)",
            "- [Unresolved mass, forecast coverage and computation time](uncertainty-budget.png)",
            "- [Inner-validation and outer-test contact residuals](contact-residuals.png)",
            "",
            "## Retained evidence",
            "",
            "- [Complete report and frozen weights](data/necessity-report.json)",
            "- [Every method/cutoff score](metrics.csv)",
            "- [Original independent source drops](data/rounds/)"
            if retains_rounds
            else "- Raw source drops remain in the originating study; this export contains the saved comparison report.",
            "- [Artifact, source and palette bindings](data/necessity-artifacts.json)",
            "",
            "The complete report preserves training/validation/test assignments, motion hashes, raw forecast rows, "
            "material-selection candidates and all fitted weights. A presentation-only export copies the report; "
            "raw drops remain in the originating study.",
            "",
            "## Interpretation",
            "",
            report.limits,
            "",
            "The NN has two local speed inputs, four ReLU units and one bounded restitution residual. "
            "Its 17 parameters are reused for every pin and native step. A supported pin/wall split has 34 parameters. "
            "No pin-index embedding, global-coordinate connection or timestep-specific weight exists. "
            "Adaptive launch cells retain distinct paths and prior mass; landing is absorbing. "
            "A probability readout summarizes terminal-side mass, never an average trajectory.",
            "",
            f"The [published physics step](https://github.com/Minh-Anh/bouncemarket/blob/{SOURCE_REVISION}/app.py#L278-L336) "
            "defines the zero-weight control. "
            "[Graph Network-based Simulators](https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html) "
            "motivate shared local interactions; "
            "this small residual ablation is not a reproduction of the full graph-network architecture.",
            "",
        ]
    )
    return "\n".join(lines)


def render_report(report: NecessityReport, output: Path) -> dict[str, str]:
    """
    Publish readable tables and figures from saved measurements without inspecting or recomputing them.

    Args:
        report (NecessityReport): Complete typed report, including fixed weights and raw measured forecast budgets.
        output (Path): Owned study or new presentation directory; prior artifacts are never replaced.

    Returns:
        dict[str, str]: Exact artifact digests, with source/report/palette bindings retained in the receipt.

    Raises:
        ValueError: If a destination already contains owned artifacts or a different report.
    """
    owned = ("decision-value.png", "paired-gains.png", "uncertainty-budget.png", "contact-residuals.png", "metrics.csv", "README.md")
    if output.is_symlink() or any((output / name).exists() for name in owned):
        raise ValueError("Render necessity evidence into a new presentation directory; preserve earlier artifact bytes")
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "data/necessity-report.json"
    if report_path.exists():
        if read_report(report_path) != report:
            raise ValueError("Presentation destination contains a different necessity report")
    else:
        write_record(report, report_path)
    settings = report.specification.settings
    palette = theme()
    colors = (palette.colors[2], palette.colors[1], palette.colors[0])
    labels = [f"{method.label}\n{method.learned_parameters} fitted scalars" for method in report.fit.methods]
    primary = {item.method: item for item in report.metrics if item.seconds == settings.primary_seconds}
    artifacts = {}

    # Keep available-cohort point error separate from same-drop paired gains and hypothetical decision utility.
    figure, axes = create_figure(
        "Published physics versus learned contact corrections",
        "Does adding shared contact weights improve the predeclared held-out decision?",
        rows=2,
        footer_lines=2,
    )
    for index, method in enumerate(report.fit.methods):
        metric = primary[method.key]
        brier = metric.brier if metric.brier is not None else np.nan
        utility = metric.utility_per_drop if method.available and metric.utility_per_drop is not None else np.nan
        axes[0].bar(index, brier, color=colors[index], width=0.6)
        axes[1].bar(index, utility, color=colors[index], width=0.6)
        axes[0].annotate(
            f"n={metric.forecast_drops}",
            (index, brier if np.isfinite(brier) else 0),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
        )
    for axis in axes:
        axis.set_xticks(range(len(labels)), labels, fontsize=8)
    axes[0].set(
        ylabel="Brier score; lower is better", ylim=(0, max(0.3, max((item.brier or 0 for item in primary.values()), default=0) * 1.2))
    )
    axes[1].set(ylabel="Hypothetical utility / eligible drop")
    axes[1].axhline(0, color=palette.foreground, linewidth=0.8)
    figure.text(
        0.5,
        0.025,
        "Brier uses on-time available forecasts; denominators are shown. Utility includes zero for abstention.\n"
        "No actual quotes or orders. Paired gains use common drops in the separate comparison figure.",
        ha="center",
        fontsize=8,
    )
    artifacts["decision-value.png"] = save_figure(figure, output / "decision-value.png")

    figure, axes = create_figure(
        "Paired value of shared neural contacts",
        "Does the NN improve both probability error and decisions over simpler physics?",
        rows=2,
        footer_lines=2,
    )
    for index, reference in enumerate(("published-physics", "calibrated-contact")):
        gains = tuple(item for item in report.gains if item.reference == reference)
        label = "NN versus zero-weight physics" if index == 0 else "NN versus one contact coefficient"
        for axis, field, interval_field in (
            (axes[0], "brier_improvement", "brier_interval"),
            (axes[1], "utility_improvement", "utility_interval"),
        ):
            values = [getattr(item, field) for item in gains]
            axis.plot(
                [item.seconds for item in gains],
                [value if value is not None else np.nan for value in values],
                marker="o",
                color=colors[index],
                label=label,
            )
            for item in gains:
                interval = getattr(item, interval_field)
                if interval is not None:
                    axis.vlines(item.seconds, interval[0], interval[1], color=colors[index], linewidth=2, alpha=0.7)
    for axis in axes:
        axis.axhline(0, color=palette.foreground, linewidth=0.8)
        axis.axvline(settings.primary_seconds, color=palette.grid, linestyle="--", label="Predeclared primary cutoff")
        axis.set(xlabel="Motion time (seconds)")
        axis.legend(fontsize=8)
    axes[0].set(ylabel="Brier improvement; positive favors NN")
    axes[1].set(ylabel="Utility improvement / eligible drop")
    figure.text(
        0.5,
        0.025,
        "95% paired independent-drop bootstrap intervals at each cutoff; cutoffs are not independent trials.\n"
        "Only the predeclared primary cutoff governs the conclusion; small or missing cohorts remain explicit.",
        ha="center",
        fontsize=8,
    )
    artifacts["paired-gains.png"] = save_figure(figure, output / "paired-gains.png")

    figure, axes = create_figure(
        "Whole physics forecast: uncertainty and runtime",
        "Do adaptive branches and contact corrections produce a usable forecast within the deadline?",
        rows=3,
        footer_lines=2,
    )
    for index, method in enumerate(report.fit.methods):
        metrics = tuple(item for item in report.metrics if item.method == method.key)
        times = [item.seconds for item in metrics]
        axes[0].plot(
            times,
            [item.mean_unresolved_mass if item.mean_unresolved_mass is not None else np.nan for item in metrics],
            marker="o",
            color=colors[index],
            label=method.label,
        )
        axes[1].plot(
            times,
            [item.forecast_drops / item.eligible_drops if item.eligible_drops else np.nan for item in metrics],
            marker="o",
            color=colors[index],
        )
        axes[2].plot(
            times,
            [item.elapsed_p95 * 1000 if item.elapsed_p95 is not None else np.nan for item in metrics],
            marker="o",
            color=colors[index],
        )
    axes[0].set(ylabel="Mean unresolved possible mass", ylim=(-0.03, 1.03))
    axes[0].legend(fontsize=8)
    axes[1].set(ylabel="On-time forecast / eligible drop", ylim=(-0.03, 1.03))
    axes[2].set(ylabel="Whole physics forecast p95 (ms)", xlabel="Motion time (seconds)")
    axes[2].axhline(settings.forecast_seconds * 1000, color=palette.foreground, linestyle="--", label="Target compute budget")
    axes[2].legend(fontsize=8)
    figure.text(
        0.5,
        0.025,
        "Timing includes adaptive branches, native rollouts and interval bounds; it does not isolate neural inference.\n"
        "A cooperative quantum can exceed the target; measured late calls abstain under the declared allowance.",
        ha="center",
        fontsize=8,
    )
    artifacts["uncertainty-budget.png"] = save_figure(figure, output / "uncertainty-budget.png")

    figure, axes = create_figure(
        "Contact residual fit and generalization",
        "Does better local rebound fit survive a separate held-out cohort?",
        rows=2,
        footer_lines=1,
    )
    for axis, losses, title in (
        (axes[0], report.fit.validation_losses, "Inner validation: training-only candidate weights"),
        (axes[1], report.test_contact_losses, "Outer test: frozen development-only weights"),
    ):
        keys = tuple(dict.fromkeys(item.method for item in losses))
        for index, key in enumerate(keys):
            values = [item.normal_velocity_mse for item in losses if item.method == key]
            axis.bar(index, float(np.mean(values)), color=colors[index % len(colors)])
            axis.annotate(
                f"n={len(values)} drops",
                (index, float(np.mean(values))),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        axis.set_xticks(range(len(keys)), keys, fontsize=8)
        axis.set(ylabel="Normal-speed MSE (pixels/s squared)", title=title)
        if not keys:
            axis.text(0.5, 0.5, "No admitted contact residual evidence", transform=axis.transAxes, ha="center")
    figure.text(
        0.5,
        0.025,
        "Geometry-supported finite-frame ratios are inferred contact observations, not exact microscopic coefficients.",
        ha="center",
        fontsize=8,
    )
    artifacts["contact-residuals.png"] = save_figure(figure, output / "contact-residuals.png")
    artifacts["metrics.csv"] = publish_bytes(_csv(report), output / "metrics.csv")
    artifacts["README.md"] = publish_bytes(_readme(report, retains_rounds=(output / "data/rounds").is_dir()).encode(), output / "README.md")
    write_record(
        {
            "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "palette_sha256": palette.sha256,
            "renderer_sha256": source_digests(("studies/necessity/rendering.py", "visualization/style.py", "visualization/provenance.py")),
            "artifacts": artifacts,
            "retrained": False,
            "recollected": False,
            "forecasts_recomputed": False,
        },
        output / "data/necessity-artifacts.json",
    )
    _LOGGER.info("Rendered saved necessity evidence and all variation tables without retraining or recomputing forecasts")
    return artifacts
