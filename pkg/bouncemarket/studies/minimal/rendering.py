"""
Render the standalone-classification and local-contact tracks with distinct sampling intervals and rounding sensitivity.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from bouncemarket.studies.necessity.storage import write_record
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme
from bouncemarket.visualization.uncertainty import draw_probability_bands

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from bouncemarket.studies.minimal.records import MinimalReport
    from bouncemarket.studies.uncertainty import SamplingInterval

__all__ = ["render_minimal_report"]


def _errorbar(axis: Axes, x: float, value: float, interval: SamplingInterval, *, color: str, label: str | None = None) -> None:
    """
    Draw an asymmetric interval without implying missing evidence has zero width.

    Args:
        axis (Axes): Caller-owned score axes.
        x (float): Stable method position.
        value (float): Original point estimate.
        interval (SamplingInterval): Matching independent-drop sampling interval.
        color (str): Semantic series color.
        label (str | None): Optional first-series legend label.

    Returns:
        None: Adds one error bar or an explicit unavailable marker.
    """
    if interval.lower is not None and interval.upper is not None:
        midpoint = (interval.lower + interval.upper) / 2
        axis.errorbar(
            x,
            midpoint,
            yerr=[[midpoint - interval.lower], [interval.upper - midpoint]],
            fmt="none",
            color=color,
            capsize=4,
            label=label,
        )
        axis.scatter([x], [value], color=color, s=20)
    else:
        axis.scatter([x], [value], color=color, marker="x", label="Sampling interval unavailable" if label else None)


def _table(headers: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> list[str]:
    """
    Emit formatter-stable GFM tables with text names and right-aligned numeric columns.

    Args:
        headers (tuple[str, ...]): Nonempty display column names.
        rows (tuple[tuple[str, ...], ...]): Already formatted cells in the same signature order.

    Returns:
        list[str]: Header, alignment separator and data lines with widths computed from all retained cells.

    Raises:
        ValueError: If a row has a different number of columns.
    """
    if any(len(row) != len(headers) for row in rows):
        raise ValueError("Every Markdown table row must match the declared columns")
    widths = tuple(max(3, len(header), *(len(row[index]) for row in rows)) for index, header in enumerate(headers))
    values = (headers, *rows)
    rendered = [
        "| "
        + " | ".join(
            value.ljust(width) if index == 0 else value.rjust(width) for index, (value, width) in enumerate(zip(row, widths, strict=True))
        )
        + " |"
        for row in values
    ]
    rendered.insert(
        1, "| " + " | ".join("-" * width if index == 0 else "-" * (width - 1) + ":" for index, width in enumerate(widths)) + " |"
    )
    return rendered


def _readme(report: MinimalReport) -> str:
    """
    Explain the separate minimal-neural roles and actual exploratory results.

    Args:
        report (MinimalReport): Source-bound observed outcomes, partitions and uncertainty settings.

    Returns:
        str: Study-owned Markdown with reproducible inputs and interpretation limits.
    """
    primary = [item for item in report.classification_metrics if item.seconds == report.settings.primary_seconds]
    lines = [
        "# Minimal neural networks in two separate roles",
        "",
        "A five-parameter standalone position classifier and a separate five-parameter shared contact correction, "
        "with small feature controls.",
        "",
        "<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->",
        "",
        "- [Result](#result)",
        "- [Standalone trajectory classification](#standalone-trajectory-classification)",
        "- [Contact correction only](#contact-correction-only)",
        "- [Uncertainty and retained evidence](#uncertainty-and-retained-evidence)",
        "",
        "<!-- mdformat-toc end -->",
        "",
        "## Result",
        "",
        report.conclusion,
        "",
        "## Standalone trajectory classification",
        "",
        "Each NN has one hidden tanh neuron and a single binary output, with no physics rollout or contact inputs. "
        "Position uses five parameters; adding velocity uses seven, and adding acceleration uses nine. "
        "The one-parameter non-neural control is the development cohort's right-outcome frequency. "
        "All final weights were frozen before this follow-up evaluated the original outer-test partition.",
        "",
        f"Primary cutoff: {report.settings.primary_seconds:g} seconds, using only the common retained pre-close drops.",
        "",
    ]
    classification_rows = []
    for item in primary:
        accuracy = "Unavailable" if item.accuracy is None else f"{item.accuracy:.4f}"
        brier = "Unavailable" if item.brier is None else f"{item.brier:.4f}"
        classification_rows.append((item.method, str(item.learned_parameters), str(item.eligible_rounds), accuracy, brier))
    lines.extend(_table(("Method", "Parameters", "Eligible drops", "Accuracy", "Brier"), tuple(classification_rows)))
    lines.extend(
        (
            "",
            "[Capacity and both uncertainty sources](standalone-capacity.png). [Matched-time scores](standalone-time.png). "
            "[First preselected probability example](standalone-case-001.png).",
            "",
            "## Contact correction only",
            "",
            "The separate contact NN is a shared 2-1-1 ReLU law with five parameters. It observes only local incoming normal speed "
            "and absolute tangent speed, and changes bounded normal restitution. It has no pin identity, global position, timestep "
            "or end-to-end outcome classifier. Material splitting is disabled for this minimal comparison. "
            "Zero-weight published physics and one shared scalar correction are evaluated on the same admitted outer-test contacts. "
            "Drops receive equal aggregate fitting and evaluation weight.",
            "",
        )
    )
    contact_rows = []
    for contact_score in report.contact_metrics:
        value = "Unavailable" if contact_score.normal_velocity_mse is None else f"{contact_score.normal_velocity_mse:.2f}"
        contact_rows.append(
            (contact_score.method, str(contact_score.learned_parameters), str(contact_score.rounds), str(contact_score.contacts), value)
        )
    lines.extend(_table(("Method", "Parameters", "Independent drops", "Contacts", "Normal-speed MSE"), tuple(contact_rows)))
    lines.extend(
        (
            "",
            "[Local-contact comparison and bounds](contact-only.png). Local residual improvement is a separate result from outcome "
            "classification, market timing or trading value.",
            "",
            "## Uncertainty and retained evidence",
            "",
            f"Green ranges show conditional sensitivity to a {report.settings.quantization:g}-pixel coordinate-rounding step. "
            "Black score bars and shaded time-score bands show pointwise 95% sampling intervals: exact binomial for accuracy and "
            f"{report.settings.bootstrap_samples} seeded independent-drop percentile-bootstrap replicates for Brier and local MSE. "
            "Contacts and repeated prefixes are never counted as independent resampling units.",
            "",
            "Gray probability bands estimate retrospective held-out outcome frequency in fixed tenth-depth and tenth-probability bins. "
            "The plotted drop and training motion are excluded. Empty strata are hatched. These are cohort-frequency intervals, "
            "not per-drop probability guarantees, parameter confidence intervals or originally issued trading bounds. "
            "Contact rounding ranges hold the admitted contact, normal direction and timing fixed; normal and one-frame timing "
            "ambiguity remain outside those ranges.",
            "",
            "[Complete typed report](data/minimal-report.json), [pre-fit specification](data/specification.json), "
            "[pre-test model freeze](data/frozen-models.json), and [figure/source receipt](data/minimal-artifacts.json). "
            "Portable final and inner-validation JSON weights are retained in [data/](data/). "
            "The [prior study](../nn-necessity/README.md) retains the original raw round copies and whole-drop partition bindings.",
            "",
            "Run and replay commands are in the [minimal-NN guide](../../docs/minimal-nn.md). The packaged default is unchanged.",
            "",
        )
    )
    return "\n".join(lines)


def render_minimal_report(report: MinimalReport, output: Path) -> dict[str, str]:
    """
    Render both small-neural roles and preselected examples entirely from retained numerical evidence.

    Args:
        report (MinimalReport): Frozen typed scores, probability traces and independent uncertainty estimates.
        output (Path): Owned study directory with unused figure and README destinations.

    Returns:
        dict[str, str]: Published plot, README and receipt digests, without fitting or collecting data.
    """
    palette = theme()
    primary = [item for item in report.classification_metrics if item.seconds == report.settings.primary_seconds]
    artifacts = {}
    figure, axes = create_figure(
        "Minimal standalone trajectory classification",
        "What do five, seven or nine parameters buy at the same pre-close cutoff?",
        columns=2,
        footer_lines=2,
    )
    for index, item in enumerate(primary):
        for axis, name in zip(axes, ("accuracy", "brier"), strict=True):
            value = getattr(item, name)
            interval = getattr(item, f"{name}_interval")
            lower, upper = getattr(item, f"rounding_{name}_lower"), getattr(item, f"rounding_{name}_upper")
            if value is not None:
                _errorbar(
                    axis,
                    float(index),
                    value,
                    interval,
                    color=palette.foreground,
                    label="95% independent-drop interval" if index == 0 else None,
                )
                if lower is not None and upper is not None:
                    axis.errorbar(
                        index + 0.12,
                        value,
                        yerr=[[max(0.0, value - lower)], [max(0.0, upper - value)]],
                        fmt="s",
                        color=palette.colors[2],
                        capsize=3,
                        label="Input-rounding sensitivity" if index == 0 else None,
                    )
            axis.set_xticks(range(len(primary)), [f"{value.method}\n{value.learned_parameters} parameters" for value in primary])
            axis.set(ylabel="Accuracy" if name == "accuracy" else "Brier score", ylim=(-0.04, 1.04))
            axis.legend(fontsize=7)
    figure.text(
        0.5,
        0.03,
        f"Exploratory original outer partition; primary cutoff {report.settings.primary_seconds:g}s. No default replacement or orders.",
        ha="center",
        fontsize=8,
    )
    artifacts["standalone-capacity.png"] = save_figure(figure, output / "standalone-capacity.png")

    figure, axes = create_figure(
        "Minimal standalone scores over time", "When do tiny standalone classifiers become useful on the same held-out drops?", rows=2
    )
    for index, method in enumerate(dict.fromkeys(item.method for item in report.classification_metrics)):
        selected = [item for item in report.classification_metrics if item.method == method]
        color = palette.colors[index % len(palette.colors)]
        for axis, name in zip(axes, ("accuracy", "brier"), strict=True):
            axis.plot(
                [item.seconds for item in selected],
                [getattr(item, name) for item in selected],
                marker="o",
                color=color,
                linestyle=("-", "--", ":", "-.")[index % 4],
                label=method,
            )
            intervals = [getattr(item, f"{name}_interval") for item in selected]
            axis.fill_between(
                [item.seconds for item in selected],
                [item.lower if item.lower is not None else float("nan") for item in intervals],
                [item.upper if item.upper is not None else float("nan") for item in intervals],
                color=color,
                alpha=0.12,
            )
            axis.set(
                xlabel="Observed motion time (seconds)", ylabel="Accuracy" if name == "accuracy" else "Brier score", ylim=(-0.04, 1.04)
            )
            axis.legend(fontsize=8)
    artifacts["standalone-time.png"] = save_figure(figure, output / "standalone-time.png")

    figure, (axis,) = create_figure(
        "Minimal NN for contact correction only",
        "Can five shared local parameters improve outgoing-normal speed prediction?",
        footer_lines=3,
    )
    for index, contact_score in enumerate(report.contact_metrics):
        value = contact_score.normal_velocity_mse
        if value is not None:
            _errorbar(
                axis,
                float(index),
                value,
                contact_score.interval,
                color=palette.foreground,
                label="95% independent-drop bootstrap" if index == 0 else None,
            )
            if contact_score.rounding_lower is not None and contact_score.rounding_upper is not None:
                axis.errorbar(
                    index + 0.12,
                    value,
                    yerr=[[max(0.0, value - contact_score.rounding_lower)], [max(0.0, contact_score.rounding_upper - value)]],
                    fmt="s",
                    color=palette.colors[2],
                    capsize=4,
                    label="Fixed-contact rounding sensitivity" if index == 0 else None,
                )
    axis.set_xticks(
        range(len(report.contact_metrics)), [f"{item.method}\n{item.learned_parameters} parameters" for item in report.contact_metrics]
    )
    axis.set(ylabel="Equal-drop normal-speed MSE (pixels^2 / second^2)", ylim=(0, None))
    axis.legend(fontsize=8)
    figure.text(
        0.5,
        0.035,
        "Statistical intervals resample independent drops. Green ranges hold contact identity, normal and timing fixed.\n"
        "Local contact fit is separate from end-to-end classification and decision value.",
        ha="center",
        fontsize=8,
    )
    artifacts["contact-only.png"] = save_figure(figure, output / "contact-only.png")

    for index, trace in enumerate(report.standalone_traces, start=1):
        figure, (axis,) = create_figure(
            "A minimal standalone NN throughout one drop",
            "How do the five-parameter forecast and its two uncertainty sources evolve?",
            footer_lines=2,
        )
        times = tuple(item.seconds for item in trace.points)
        draw_probability_bands(axis, times, trace.uncertainty.rounding, trace.uncertainty.calibration)
        axis.plot(times, [item.probability_right for item in trace.points], color=palette.colors[0], label="Five-parameter P(right)")
        axis.axhline(float(trace.outcome == "right"), color=palette.foreground, linestyle="--", label=f"Observed outcome: {trace.outcome}")
        axis.set(xlabel="Observed motion time (seconds)", ylabel="P(right) / calibration frequency", ylim=(-0.04, 1.04))
        axis.legend(fontsize=7)
        figure.text(
            0.5,
            0.03,
            "Gray bands estimate held-out cohort frequency retrospectively, not a confidence interval for this one NN probability.\n"
            "Green bands condition on the fixed network and coordinate rounding; empty calibration strata are hatched.",
            ha="center",
            fontsize=8,
        )
        name = f"standalone-case-{index:03d}.png"
        artifacts[name] = save_figure(figure, output / name)
    readme = _readme(report).encode()
    from bouncemarket.storage import publish_bytes

    artifacts["README.md"] = publish_bytes(readme, output / "README.md")
    receipt = {
        "source_revision": report.source_revision,
        "source_sha256": source_digests(("studies/minimal/rendering.py", "visualization/style.py", "visualization/uncertainty.py")),
        "palette_sha256": palette.sha256,
        "artifacts": artifacts,
    }
    artifacts["data/minimal-artifacts.json"] = write_record(receipt, output / "data/minimal-artifacts.json")
    return artifacts
