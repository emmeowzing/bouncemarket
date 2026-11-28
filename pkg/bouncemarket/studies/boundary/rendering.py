"""
Render saved boundary measurements with explicit sampled support and common-score denominators.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
from pathlib import Path

import cattrs

from bouncemarket.storage import publish_bytes
from bouncemarket.studies.boundary.records import BoundaryMetric, BoundaryReport
from bouncemarket.studies.boundary.storage import read_report
from bouncemarket.studies.necessity.storage import write_record
from bouncemarket.trajectories.serialization import record_converter
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme

__all__ = ["render_report"]

_LOGGER = logging.getLogger(__name__)
_METHODS = ("uniform-single", "uniform-mass", "boundary-single", "boundary-mass")


def _scores(report: BoundaryReport, output: Path) -> str:
    """
    Show Brier against actual runtime at the sole primary cutoff across all fixed allowances.

    Args:
        report (BoundaryReport): Saved complete numerical measurements.
        output (Path): New figure destination.

    Returns:
        str: Exact PNG artifact digest.
    """
    figure, axes = create_figure(
        "Launch-boundary strategy value",
        "Does boundary resolution reduce Brier before close at the same runtime allowance?",
        rows=2,
        legend_rows=1,
        footer_lines=2,
    )
    palette = theme()
    for index, method in enumerate(_METHODS):
        selected = [
            item
            for item in report.metrics
            if item.method == method
            and item.seconds == report.settings.primary_seconds
            and item.brier is not None
            and item.mean_elapsed is not None
        ]
        color = palette.colors[0 if method.startswith("uniform") else 2]
        style = "--" if method.endswith("single") else "-"
        axes[0].plot(
            [item.budget * 1000 for item in selected],
            [item.brier for item in selected if item.brier is not None],
            style,
            marker="o" if index % 2 else "s",
            color=color,
            label=method,
        )
        axes[1].plot(
            [item.budget * 1000 for item in selected],
            [item.mean_elapsed * 1000 if item.mean_elapsed is not None else 0 for item in selected],
            style,
            marker="o",
            color=color,
        )
    axes[0].axhline(0.25, color=palette.foreground, linewidth=1, linestyle=":", label="neutral fallback")
    axes[0].set(ylabel="Brier, all eligible drops", xlabel="Runtime allowance per update (ms)")
    axes[0].legend(ncols=2, fontsize=8)
    axes[1].set(ylabel="Measured update + readout (ms)", xlabel="Runtime allowance per update (ms)")
    axes[1].plot(
        [value * 1000 for value in report.settings.budgets],
        [value * 1000 for value in report.settings.budgets],
        ":",
        color=palette.foreground,
    )
    figure.text(
        0.1,
        0.035,
        f"Primary cutoff {report.settings.primary_seconds:g}s. Paired readouts share one computed posterior per policy.\n"
        "Missing/late forecasts use P(right)=0.5; retrospective close eligibility includes the full allowance.",
        fontsize=9,
    )
    return save_figure(figure, output)


def _maps(report: BoundaryReport, output: Path) -> str:
    """
    Draw only sampled points and preserve every selected validation drop and unobserved gap.

    Args:
        report (BoundaryReport): Saved nested launch maps.
        output (Path): New figure destination.

    Returns:
        str: Exact PNG artifact digest.
    """
    ids = tuple(dict.fromkeys(item.round_id for item in report.maps))
    figure, axes = create_figure(
        "Initial position to terminal side",
        "Do nearby prefix-consistent launch points alternate between left and right as we zoom?",
        rows=max(1, len(ids)),
        columns=report.settings.map_levels,
        footer_lines=2,
    )
    palette = theme()
    for row, round_id in enumerate(ids):
        selected = [item for item in report.maps if item.round_id == round_id]
        for column in range(report.settings.map_levels):
            axis = axes[row * report.settings.map_levels + column]
            current = next((item for item in selected if item.level == column), None)
            if current is None:
                axis.text(
                    0.5, 0.5, "No sampled matching\nopposite-side pair", ha="center", va="center", transform=axis.transAxes, fontsize=8
                )
                axis.set_axis_off()
                continue
            origin = current.samples[0].start_x
            for side, y, color, marker in (("left", 0.0, palette.colors[0], "<"), ("right", 1.0, palette.colors[2], ">")):
                values = [sample.start_x - origin for sample in current.samples if sample.matching and sample.outcome == side]
                axis.scatter(values, [y] * len(values), color=color, marker=marker, s=16)
            unknown = [sample.start_x - origin for sample in current.samples if not sample.matching or sample.outcome is None]
            axis.scatter(unknown, [0.5] * len(unknown), color=palette.foreground, marker="x", s=12)
            axis.set(
                ylim=(-0.25, 1.25),
                yticks=(0, 0.5, 1),
                yticklabels=("L", "?", "R"),
                xlabel=f"Initial x - {origin:.12g} (px)",
                title=f"Drop {row + 1}, zoom {column}\nPrior mass {(current.upper - current.lower) / current.original_count:.2g}",
            )
            axis.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useOffset=False)
            axis.tick_params(labelsize=7)
            axis.xaxis.label.set_fontsize(8)
            axis.title.set_fontsize(9)
    figure.text(
        0.1,
        0.035,
        f"First {len(ids)} validation drops in retained order; prefix through {report.settings.map_seconds:g}s. "
        "Points are actual simulations.\n? marks prefix contradictions or unlanded paths. "
        "Unprobed gaps have no assigned side; zoom mass retains the original launch prior.",
        fontsize=9,
    )
    return save_figure(figure, output)


def _sensitivity(report: BoundaryReport, output: Path) -> str:
    """
    Preserve actual finite-time distances and contact-branch differences without claiming asymptotic chaos.

    Args:
        report (BoundaryReport): Saved validation-only neighboring-pair distances.
        output (Path): New figure destination.

    Returns:
        str: Exact PNG artifact digest.
    """
    figure, axes = create_figure(
        "Finite-time hybrid sensitivity",
        "How much do neighboring opposite-side paths separate before either landing?",
        rows=2,
        footer_lines=2,
    )
    palette = theme()
    for index, item in enumerate(report.sensitivity):
        times = [frame / 60 for frame in range(len(item.separation))]
        initial = item.right_start - item.left_start
        color = palette.colors[index % len(palette.colors)]
        axes[0].plot(times, item.separation, color=color, label=f"Validation drop {index + 1}; initial dx={initial:.3g}px")
        axes[1].plot(times, [value / initial for value in item.separation], color=color)
        if item.first_contact_difference is not None:
            for axis in axes:
                axis.axvline(item.first_contact_difference, color=color, alpha=0.6, linestyle=":", linewidth=1)
    if report.sensitivity:
        axes[0].legend(fontsize=8)
        axes[1].set_yscale("log")
    else:
        axes[0].text(0.5, 0.5, "No sampled prefix-consistent opposite-side pair", transform=axes[0].transAxes, ha="center")
    axes[0].set(xlabel="Motion time (s)", ylabel="Euclidean path separation (px)")
    axes[1].set(xlabel="Motion time (s)", ylabel="Separation / initial separation")
    figure.text(
        0.1,
        0.035,
        "Distances end at the first path's terminal-frame boundary. Dotted ticks mark the first sampled contact-signature difference.\n"
        "Finite-time sensitivity under pinned hybrid dynamics is separate from a Lyapunov, fractal-dimension or textbook-chaos claim.",
        fontsize=9,
    )
    return save_figure(figure, output)


def _readme(report: BoundaryReport, *, retains_rounds: bool) -> str:
    """
    Explain the primary result, complete retained evidence and numerical interpretation.

    Args:
        report (BoundaryReport): Validated saved study.
        retains_rounds (bool): Whether this destination owns raw source copies rather than only the presentation.

    Returns:
        str: Study-owned Markdown with stable navigation and canonical GFM score table.
    """
    rows = [("Method", "Available / eligible", "Brier with fallback", "Formal unknown", "Sample unknown")]
    for item in report.metrics:
        if item.seconds == report.settings.primary_seconds and item.budget == report.settings.primary_budget:
            rows.append(
                (
                    item.method,
                    f"{item.available} / {item.eligible}",
                    f"{item.brier:.4f}" if item.brier is not None else "unavailable",
                    f"{item.mean_formal_unknown:.4f}" if item.mean_formal_unknown is not None else "unavailable",
                    f"{item.mean_sample_unknown:.4f}" if item.mean_sample_unknown is not None else "unavailable",
                )
            )
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    rendered = [
        "| "
        + " | ".join(
            value.ljust(width) if index == 0 else value.rjust(width) for index, (value, width) in enumerate(zip(row, widths, strict=True))
        )
        + " |"
        for row in rows
    ]
    separator = "| " + " | ".join("-" * width if index == 0 else "-" * (width - 1) + ":" for index, width in enumerate(widths)) + " |"
    primary = next(
        item
        for item in report.metrics
        if item.method == "boundary-mass"
        and item.seconds == report.settings.primary_seconds
        and item.budget == report.settings.primary_budget
    )
    benchmark = "Neutral P(right)=0.5 scores 0.25 on every drop."
    if primary.brier is not None and primary.brier >= 0.25:
        benchmark += (
            " The boundary-mass score remains worse than that benchmark, so its paired refinement gain does not establish decision value."
        )
    gain = next(
        item
        for item in report.gains
        if item.candidate == "boundary-mass"
        and item.reference == "uniform-mass"
        and item.seconds == report.settings.primary_seconds
        and item.budget == report.settings.primary_budget
    )
    if gain.interval is not None:
        benchmark += f" The paired gain's independent-drop 95% bootstrap interval is [{gain.interval[0]:.4f}, {gain.interval[1]:.4f}]."
    lines = [
        "# Launch-boundary resolution and finite-time sensitivity",
        "",
        "A zero-weight strategy factorial using the published hybrid solver, retained real drops and equal per-update runtime allowances.",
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
        f"Primary: {report.settings.primary_seconds:g}s motion, {report.settings.primary_budget * 1000:g} ms per update, "
        f"with {report.settings.slack_seconds * 1000:g} ms measured quantum/readout allowance. "
        "All arms have zero trained parameters. Neutral fallback scores every common eligible drop "
        "when a sampled forecast is missing or late.",
        "",
        rendered[0],
        separator,
        *rendered[1:],
        "",
        benchmark,
        "",
        "## Figures",
        "",
        "- [Brier versus equal runtime allowance and actual measured cost](runtime-brier.png)",
        "- [Initial x to landing side, with nested validation-only zooms](launch-boundaries.png)",
        "- [Finite-time separation and contact-branch changes](finite-sensitivity.png)",
        "",
        "## Retained evidence",
        "",
        "- [Complete report, all per-drop probabilities and sampled launch points](data/boundary-report.json)",
        "- [All four arms, cutoffs, budgets and denominators](metrics.csv)",
        "- [Copied original independent drops](data/rounds/)"
        if retains_rounds
        else "- Original independent drops remain in the originating study's data/rounds/ directory.",
        "- [Source, palette and artifact receipts](data/boundary-artifacts.json)",
        "",
        "## Interpretation",
        "",
        "Gravity evolves smoothly between contacts; velocity corrections at pins, walls and the divider create discrete branches. "
        "Nearby launch positions can therefore follow different contact sequences and terminal sides within a finite drop. "
        "Sampled alternating outcomes and finite-time amplification describe that behavior without proving textbook chaos.",
        "",
        "Uniform refinement splits the widest unresolved interval. Boundary refinement prioritizes prefix-consistent probes with opposing "
        "terminal sides and reserves every fourth split for widest-cell exploration. Both retain interval support, identical integration "
        "quanta and the same work limits. Sample agreement never certifies a whole cell or prunes its prior mass.",
        "",
        "The single-path control uses the lowest-x fully prefix-consistent landed probe, with stable tie-breaking. The mass readout sums "
        "cell-width-weighted compatible point strata, carries unfinished paths as unknown, and uses their probability interval midpoint. "
        "Its finite quadrature is approximate. Formal interval bounds and unresolved mass remain separate; neither a zoomed map nor a "
        "sampled path mixture changes the original launch prior. Each policy computes one posterior, then both readouts use it.",
        "",
        "Every runtime allowance starts an independent posterior and carries work through increasing cutoffs. Both policies use the same "
        "eligible cohort per allowance: cutoff plus allowance and slack must precede the published-rule close. Actual late updates fall "
        "back to 0.5. Earlier update costs are additional computation between observation cutoffs. Separate live matrix arms each own "
        "their own 100-ms update, so their runtime is measured independently.",
        "",
        "The test partition comes from the earlier necessity study and was already analyzed. Bootstrap intervals resample whole drops; "
        "only the predeclared primary comparison governs the conclusion. Validation illustrations use the first declared drops, "
        "and zoom only between adjacent matching opposite-side samples. Empty opposition remains explicit. All other budget/cutoff "
        "comparisons are exploratory. Close eligibility is retrospective, not observed live execution or an executable market quote. "
        "This is one measured timed execution; bootstrap intervals resample drops and do not measure scheduler variability. "
        "No collection, neural fitting, orders or default-model replacement occurred.",
        "",
    ]
    return "\n".join(lines)


def render_report(report: BoundaryReport, output: Path) -> dict[str, str]:
    """
    Publish an exclusive saved-data presentation with source and artifact receipts.

    Args:
        report (BoundaryReport): Complete saved measurements; no numerical forecast is recomputed.
        output (Path): Original study or new empty presentation destination.

    Returns:
        dict[str, str]: Exact final output digests keyed by study-relative path.

    Raises:
        ValueError: If a saved report differs from the supplied measurement generation.
    """
    output.mkdir(parents=True, exist_ok=True)
    path = output / "data/boundary-report.json"
    if path.exists():
        if read_report(path) != report:
            raise ValueError("Boundary presentation does not match its retained report")
    else:
        write_record(report, path)
    _LOGGER.info("Rendering saved boundary measurements without simulation or collection")
    artifacts = {
        "runtime-brier.png": _scores(report, output / "runtime-brier.png"),
        "launch-boundaries.png": _maps(report, output / "launch-boundaries.png"),
        "finite-sensitivity.png": _sensitivity(report, output / "finite-sensitivity.png"),
    }
    stream = io.StringIO(newline="")
    rows = [cattrs.unstructure(record_converter().structure(cattrs.unstructure(item), BoundaryMetric)) for item in report.metrics]
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    artifacts["metrics.csv"] = publish_bytes(stream.getvalue().encode(), output / "metrics.csv")
    artifacts["README.md"] = publish_bytes(_readme(report, retains_rounds=(output / "data/rounds").is_dir()).encode(), output / "README.md")
    artifacts["data/boundary-report.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_record(
        {
            "artifacts": artifacts,
            "palette_sha256": theme().sha256,
            "render_sources": source_digests(("studies/boundary/rendering.py", "visualization/style.py")),
            "forecasts_recomputed": False,
        },
        output / "data/boundary-artifacts.json",
    )
    _LOGGER.info("Retained %d boundary presentation artifacts", len(artifacts))
    return artifacts
