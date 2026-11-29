"""
Render saved opportunity measurements with separate quote, calibration, numerical-sensitivity and paper-wealth views.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.storage import publish_bytes
from bouncemarket.studies.opportunity.operations import read_opportunity_report
from bouncemarket.trajectories.serialization import load_trajectory
from bouncemarket.visualization.board import draw_board
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from bouncemarket.game.board import Board
    from bouncemarket.studies.opportunity.records import OpportunityReport, OpportunitySettings

__all__ = ["render_opportunity_report", "replay_opportunity_report"]

_LOGGER = logging.getLogger(__name__)
_SOURCES = ("studies/opportunity/rendering.py", "visualization/style.py", "visualization/board.py")


def _map(
    axis: Axes,
    board: Board,
    settings: OpportunitySettings,
    values: tuple[tuple[int, int, float | None], ...],
    title: str,
    *,
    limits: tuple[float, float] | None = None,
) -> None:
    """
    Show observed cell values and leave unknown cells white over the canonical board.

    Args:
        axis (Axes): Caller-owned map axes.
        board (Board): Admitted original physical geometry.
        settings (OpportunitySettings): Fine descriptive cell dimensions.
        values (tuple[tuple[int, int, float | None], ...]): Column, row and observed numeric value.
        title (str): Metric name and units.
        limits (tuple[float, float] | None): Optional shared comparison scale.

    Returns:
        None: Adds a masked heat map, labeled color bar and canonical geometry.
    """
    from matplotlib.colors import LinearSegmentedColormap

    data = np.full((settings.map_rows, settings.map_columns), np.nan)
    for column, row, value in values:
        if value is not None:
            data[row, column] = value
    palette = theme()
    colors = LinearSegmentedColormap.from_list(
        "opportunity", ("#fff8e5", palette.colors[1], palette.colors[0], palette.colors[2])
    ).with_extremes(bad="white")
    image = axis.imshow(
        np.ma.masked_invalid(data),
        extent=(0, board.width, board.height, 0),
        origin="upper",
        cmap=colors,
        vmin=limits[0] if limits else None,
        vmax=limits[1] if limits else None,
    )
    draw_board(axis, board)
    axis.set_title(title, fontsize=10)
    axis.figure.colorbar(image, ax=axis, fraction=0.05, pad=0.03)


def _readme(report: OpportunityReport) -> str:
    """
    Explain actual results and their inference limits using the retained numerical report.

    Args:
        report (OpportunityReport): Source-bound fixed-policy evidence.

    Returns:
        str: Concise study guide with reproducible commands and links to every plot.
    """
    primary = tuple(item for item in report.confirmation if item.seconds == report.settings.primary_seconds)
    candidate = next(item for item in primary if item.policy == report.selected)
    current = next(item for item in primary if item.policy.key == "current-nn")
    interval = report.paired_interval
    lines = [
        "# Map prices, uncertainty and betting opportunity",
        "",
        "[Study guide](../README.md) / 4. Evaluate forecasts before decisions",
        "",
        "A fixed basic-NN study of recorded one-share costs, calibration support and bounded paper exposure.",
        "",
        "<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->",
        "<!-- mdformat-toc end -->",
        "",
        "## Result",
        "",
        f"The conservative policy {'passes' if report.qualifies else 'does not pass'} the declared qualification gates. "
        "The basic position NN and live buyer remain unchanged.",
        "",
        f"Whole-drop cohorts: {len(report.partitions['calibration'])} calibration, "
        f"{len(report.partitions['selection'])} policy selection and {len(report.partitions['confirmation'])} later evaluation. "
        f"{report.excluded_partial} incomplete source rounds were excluded before assignment.",
        "",
        f"Primary entry: first actual announcement at or after {report.settings.primary_seconds:g}s, "
        f"within {report.settings.maximum_delay:g}s and actually open with both costs supplied. "
        f"There are {candidate.eligible} open primary entries out of {candidate.rounds} assigned drops.",
        "",
        f"Frozen policy: {report.selected.key}. Selection support/drawdown gate: {report.selection_eligible}. "
        f"Each path starts with {report.settings.initial_points:g} hypothetical points and buys at most one share per drop.",
        "",
        "| Policy | Trades | Quoted net points | Maximum drawdown |",
        "| --- | ---: | ---: | ---: |",
        *(f"| {item.policy.key} | {item.trades} | {item.net_points:.4f} | {item.maximum_drawdown:.2%} |" for item in primary),
        "",
        f"Candidate minus current NN edge rule: {candidate.net_points - current.net_points:.4f} total quoted points; "
        f"{report.paired_gain or 0:.4f} points per assigned drop, including abstentions.",
        "",
        f"Descriptive paired-drop bootstrap 95% interval: {interval}. "
        f"Fixed-look bounded conditional-mean gain interval: {report.bounded_gain_interval}. "
        "These have different targets. The bootstrap conditions on the observed cash-dependent decisions; "
        "the bounded interval allows adaptive abstention and is deliberately wide.",
        "",
        *(["Unmet gates:", "", *(f"- {reason}." for reason in report.reasons), ""] if report.reasons else []),
        "## Figures",
        "",
        "- [Displayed prices and executable one-share costs](prices.png)",
        "- [Independent-drop map support](support.png)",
        "- [Raw edge, screened edge and information sensitivity](opportunity.png)",
        "- [Calibration frequencies and exact intervals](calibration.png)",
        "- [All selection candidates](selection.png)",
        "- [Later evaluation across entry times](policies.png)",
        "- [Primary-entry cash and drawdown](wealth.png)",
        "",
        "## Evidence and reproduction",
        "",
        "- [Complete report and all decisions](data/opportunity-report.json)",
        "- [Pre-confirmation frozen advisory policy](data/policy.json)",
        "- [Public quote projections](data/public-quotes.jsonl)",
        "- [Calibration-only training priorities](data/training-priorities.csv)",
        "- [Declared experiment and exact input hashes](data/specification.json)",
        "- [Renderer, palette and figure receipt](data/opportunity-plot-index.json)",
        "",
        "From the repository root with its locked Poetry environment:",
        "",
        chr(96) * 3 + "bash",
        "poetry run bouncemarket opportunity-study results",
        "poetry run bouncemarket opportunity-study priorities --limit 20",
        "poetry run bouncemarket opportunity-study render --destination build/opportunity-replay",
        chr(96) * 3,
        "",
        "## Interpretation",
        "",
        "Prices average each development drop's first open visit to a fine cell. Calibration uses one first-crossing "
        "entry per independent drop and nominal time, with five fixed probability bins or a separate 2 by 3 spatial grid. "
        "Pointwise Clopper-Pearson intervals describe cohort outcome frequencies under independent, stable sampling. "
        "Family-adjusted intervals divide error across all declared times and both stratifications. "
        "Neither supplies a confidence guarantee for an individual frame or for a price-selected subgroup.",
        "",
        "The conservative screen requires both the fixed NN coordinate-sensitivity endpoint and the selected "
        "calibration-frequency endpoint to clear the price and reserve. Coordinate rounding measures numerical "
        "sensitivity, not model-error coverage. White map cells lack support; they do not have zero uncertainty.",
        "",
        "The calibration-only targeting score weights interval/price crossings by observed cell frequency. It is a "
        "decision-sensitivity heuristic, not expected value of information or a training allocation proven to help. "
        "No priorities are applied to the NN. The exposure cap limits one observed quote plus reserve relative to "
        "current paper cash; its guarantee concerns that hypothetical entry loss, not future drawdown.",
        "",
        "Policy choices use development data only. The later recorded cohort was reserved from opportunity-policy "
        "selection, but had already been collected for other research. This is offline reused-data evidence, "
        "not a prospective trial. The current-NN control is its edge rule at matched fixed entries, not a replay "
        "of the original live buyer's earlier purchase timing. Other entry times are separate exploratory scenarios.",
        "",
        "Paper settlement charges the recorded quote. Reserves screen decisions and exposure; they are not observed "
        "fees. No actual fills, market impact or account profit are inferred. No collection, fitting, orders, "
        "new accounts or default-model replacement occurred.",
        "",
        "See [the method and statistical sources](../../docs/opportunity-study.md) for the declared gates and limitations.",
        "",
    ]
    return "\n".join(lines)


def render_opportunity_report(report: OpportunityReport, output: Path) -> dict[str, str]:
    """
    Render seven complementary figures from saved measurements, with exact data and source receipts.

    Args:
        report (OpportunityReport): Validated saved numerical evidence.
        output (Path): Study root containing the report and allowlisted numerical inputs.

    Returns:
        dict[str, str]: Figure names and SHA-256 digests.

    Raises:
        ValueError: If the numerical evidence or renderer changes while figures are produced.
    """
    if read_opportunity_report(output) != report:
        raise ValueError("Render only the unchanged validated opportunity report")
    bindings = source_digests(_SOURCES)
    report_sha = hashlib.sha256((output / "data/opportunity-report.json").read_bytes()).hexdigest()
    first = report.partitions["calibration"][0]
    board = load_trajectory(output / "data/calibration/rounds" / f"round-{first}.json").board
    settings = report.settings
    artifacts: dict[str, str] = {}
    _LOGGER.info("Rendering opportunity maps and independent-drop policy evidence")
    figure, axes = create_figure(
        "Observed market prices",
        "How do displayed prices and executable one-share costs vary across development visits?",
        rows=2,
        columns=2,
    )
    for axis, name, title in zip(
        axes,
        ("left_price", "right_price", "left_cost", "right_cost"),
        ("Left marginal price", "Right marginal price", "Left executable cost", "Right executable cost"),
        strict=True,
    ):
        _map(axis, board, settings, tuple((item.column, item.row, getattr(item, name)) for item in report.prices), title, limits=(0, 1))
    artifacts["prices.png"] = save_figure(figure, output / "prices.png")

    figure, axes = create_figure(
        "Independent support for board maps", "Which regions have development visits and primary-entry calibration evidence?", columns=2
    )
    _map(
        axes[0],
        board,
        settings,
        tuple((item.column, item.row, float(item.drops)) for item in report.prices),
        "Development first visits per drop",
    )
    _map(
        axes[1],
        board,
        settings,
        tuple((item.column, item.row, float(item.drops) if item.drops else None) for item in report.priorities),
        "Calibration drops at primary entry",
    )
    artifacts["support.png"] = save_figure(figure, output / "support.png")

    figure, axes = create_figure(
        "Quoted opportunity and decision sensitivity",
        "Where is raw NN edge supported, and where could additional independent evidence affect a decision?",
        rows=2,
        columns=3,
        footer_lines=2,
    )
    metrics = (
        ("mean_raw_edge", "Raw NN edge (points)", (-1.0, 1.0)),
        ("mean_screen_edge", "Conservative screen edge (points)", (-1.0, 1.0)),
        ("mean_frequency_width", "Cohort-frequency interval width", (0.0, 1.0)),
        ("mean_rounding_width", "NN coordinate sensitivity width", None),
        ("sensitivity", "Frequency-weighted crossing proxy", None),
        ("supported_drops", "Supported calibration entries", None),
    )
    for axis, (name, title, limits) in zip(axes, metrics, strict=True):
        values = tuple(
            (item.column, item.row, getattr(item, name) if name != "supported_drops" or item.drops else None) for item in report.priorities
        )
        _map(axis, board, settings, values, title, limits=limits)
    figure.text(
        0.5,
        0.055,
        "Calibration-only views. White = unavailable. Frequency intervals are not per-frame bounds.\n"
        "Crossing proxy is advisory; it is not expected information value.",
        ha="center",
        fontsize=9,
    )
    artifacts["opportunity.png"] = save_figure(figure, output / "opportunity.png")

    figure, axes = create_figure(
        "Calibration support for the basic NN",
        "How do independent outcome frequencies compare with frozen NN probabilities at each entry time?",
        columns=2,
        footer_lines=1,
    )
    palette = theme()
    colors = (*palette.colors, palette.foreground)
    for axis, scope in zip(axes, ("probability", "spatial"), strict=True):
        for seconds, color in zip(settings.times, colors * 2, strict=False):
            groups = [item for item in report.calibration if item.scope == scope and item.seconds == seconds and item.drops]
            for index, cohort in enumerate(groups):
                if cohort.mean_prediction is None or cohort.frequency is None:
                    continue
                axis.plot(
                    [cohort.mean_prediction] * 2,
                    [cohort.simultaneous_lower, cohort.simultaneous_upper],
                    color=color,
                    alpha=0.25,
                    linewidth=5,
                )
                axis.plot([cohort.mean_prediction] * 2, [cohort.lower, cohort.upper], color=color, linewidth=1.5)
                axis.scatter([cohort.mean_prediction], [cohort.frequency], color=color, s=20, label=f"{seconds:g}s" if index == 0 else None)
        axis.plot([0, 1], [0, 1], color=palette.grid, linestyle="--")
        axis.set(
            xlim=(0, 1), ylim=(0, 1), xlabel="Mean frozen NN P(right)", ylabel="Observed right frequency", title=f"{scope.title()} strata"
        )
        axis.legend(loc="upper left", fontsize=8)
    figure.text(
        0.5,
        0.055,
        "Thin: pointwise exact interval. Thick pale: family-adjusted interval. One drop per cutoff; empty strata omitted.",
        ha="center",
        fontsize=9,
    )
    artifacts["calibration.png"] = save_figure(figure, output / "calibration.png")

    figure, axes = create_figure(
        "Development-only policy selection",
        "Which declared uncertainty screens and exposure caps earned support before later evaluation?",
        columns=2,
    )
    for index, item in enumerate(report.selection):
        selected = item.policy == report.selected
        marker = "*" if selected else "o"
        for axis, value in zip(axes, (item.net_points, item.maximum_drawdown), strict=True):
            axis.scatter(
                [index + 1], [value], s=35 + item.trades * 4, marker=marker, color=palette.colors[0] if selected else palette.colors[2]
            )
    axes[0].set(xlabel="Declared candidate index", ylabel="Quoted net points")
    axes[1].set(xlabel="Declared candidate index", ylabel="Maximum observed drawdown")
    axes[1].axhline(settings.selection_drawdown_limit, color=palette.foreground, linestyle="--", label="Declared limit")
    axes[1].legend(loc="upper right", fontsize=8)
    figure.text(
        0.5,
        0.055,
        "Star: frozen choice. Marker area grows with trades. Full candidate keys and failed gates remain in the numerical report.",
        ha="center",
        fontsize=9,
    )
    artifacts["selection.png"] = save_figure(figure, output / "selection.png")

    figure, axes = create_figure(
        "Later recorded policy evaluation", "How do fixed conservative and raw NN rules compare at matched entry times?", columns=2
    )
    primary = tuple(item for item in report.confirmation if item.seconds == settings.primary_seconds)
    for item, color in zip(primary, palette.colors, strict=True):
        series = [value for value in report.confirmation if value.policy == item.policy]
        label = "Conservative choice" if item.policy == report.selected else item.policy.key
        axes[0].plot([value.seconds for value in series], [value.net_points for value in series], marker="o", label=label, color=color)
        axes[1].plot([value.seconds for value in series], [value.trades for value in series], marker="o", label=label, color=color)
    axes[0].set(xlabel="Separate entry scenario (seconds)", ylabel="Quoted net points")
    axes[1].set(xlabel="Separate entry scenario (seconds)", ylabel="Hypothetical shares")
    for axis in axes:
        axis.legend(loc="upper left", fontsize=8)
    artifacts["policies.png"] = save_figure(figure, output / "policies.png")

    figure, axes = create_figure(
        "Primary-entry paper wealth", "What cash paths and drawdowns did the frozen rules produce on later recorded drops?", rows=2
    )
    for item, color in zip(primary, palette.colors, strict=True):
        label = "Conservative choice" if item.policy == report.selected else item.policy.key
        axes[0].plot(range(item.rounds + 1), [settings.initial_points, *(step.cash for step in item.steps)], color=color, label=label)
        axes[1].plot(range(item.rounds + 1), [0.0, *(step.drawdown for step in item.steps)], color=color, label=label)
    axes[0].set(ylabel="Paper cash (quoted points)", xlabel="Assigned independent drop")
    axes[1].set(ylabel="Fraction below running peak", xlabel="Assigned independent drop")
    axes[0].legend(loc="upper left", fontsize=8)
    artifacts["wealth.png"] = save_figure(figure, output / "wealth.png")
    publish_bytes(_readme(report).encode(), output / "README.md")
    if (
        source_digests(_SOURCES) != bindings
        or hashlib.sha256((output / "data/opportunity-report.json").read_bytes()).hexdigest() != report_sha
    ):
        raise ValueError("Opportunity renderer or report changed during export")
    receipt = {
        "report_sha256": report_sha,
        "policy_sha256": report.policy_sha256,
        "source_sha256": bindings,
        "palette_sha256": palette.sha256,
        "artifacts_sha256": artifacts,
    }
    publish_bytes((json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode(), output / "data/opportunity-plot-index.json")
    _LOGGER.info("Retained %d opportunity figures with source and palette bindings", len(artifacts))
    return artifacts


def replay_opportunity_report(source: Path, destination: Path) -> dict[str, str]:
    """
    Copy only validated declared numerical evidence and render into an unused study directory.

    Args:
        source (Path): Existing source-bound study root.
        destination (Path): Unused replay root; unknown neighboring files are never copied.

    Returns:
        dict[str, str]: Re-rendered figure digests.

    Raises:
        ValueError: If the destination exists or is a symbolic link.
    """
    report = read_opportunity_report(source)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose an unused opportunity replay directory")
    for name in (*report.data_sha256, "data/opportunity-report.json"):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        publish_bytes((source / name).read_bytes(), target)
    return render_opportunity_report(report, destination)
