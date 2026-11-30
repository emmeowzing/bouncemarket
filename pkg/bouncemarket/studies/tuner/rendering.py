"""
Render saved investor objectives, neural loss estimates and sequential runtime-control evidence without refitting.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from bouncemarket.storage import publish_bytes
from bouncemarket.studies.tuner.operations import read_tuner_report
from bouncemarket.studies.tuner.records import TunerInput, TunerStudyReport
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme

__all__ = ["render_tuner_report", "replay_tuner_report"]

_LOGGER = logging.getLogger(__name__)
_SOURCES = ("studies/tuner/rendering.py", "visualization/style.py")
_LABELS = {"fixed": "Fixed starting controls", "neural": "NN tuner", "grid": "Grid tuner", "cash": "Cash"}


def _number(value: float | None, *, percent: bool = False) -> str:
    """
    Format a measurement without inventing missing growth or a zero-spend ROI.

    Args:
        value (float | None): Original measurement or explicit absence.
        percent (bool): Whether to render a ratio as a percentage.

    Returns:
        str: Concise actual measurement or unavailable.
    """
    return "unavailable" if value is None else f"{100 * value:.2f}%" if percent else f"{value:.6f}"


def _readme(report: TunerStudyReport, data: TunerInput) -> str:
    """
    Explain the actual primary comparison, chosen cost function and offline execution limits.

    Args:
        report (TunerStudyReport): Complete source-bound study.
        data (TunerInput): Fixed forecasts and source classification.

    Returns:
        str: Study-owned Markdown with actual results, plots and replay commands.
    """
    primary = [arm for arm in report.arms if arm.phase == "confirmation" and arm.seed == report.settings.seeds[0]]
    settings, objective = report.settings, report.settings.tuner.objective
    lines = [
        "# Tune purchase controls from runtime starting points",
        "",
        "[Study guide](../README.md) / 4. Evaluate forecasts before decisions",
        "",
        "A separate study of a secondary five-input, sixteen-hidden-unit loss-surrogate NN. The outcome classifier stays fixed.",
        "",
        "<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->",
        "<!-- mdformat-toc end -->",
        "",
        "## Result",
        "",
        f"The primary NN tuner {'passes' if report.qualifies else 'does not pass'} the declared evidence gates. "
        "Runtime tuning remains an explicit experimental option.",
        "",
        f"Source: {data.source_kind}. Earlier campaign: {len(data.development)} independent drops; later: "
        f"{len(data.confirmation)}. Each campaign initializes the tuner and controls afresh. "
        f"Seeds: {', '.join(str(seed) for seed in settings.seeds)}. "
        f"Only first seed {settings.seeds[0]} owns the primary comparison; seeds reuse the same drops.",
        "",
        "| Policy | Trades | Net points | Capital ROI | Return on cost | Drawdown | Investor loss | Adoptions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| {_LABELS[arm.method]} | {arm.path.score.trades} | {arm.path.score.net:.4f} | "
            f"{_number(arm.path.score.capital_roi, percent=True)} | {_number(arm.path.score.return_on_cost, percent=True)} | "
            f"{_number(arm.path.score.maximum_drawdown, percent=True)} | {_number(arm.path.score.loss)} | {arm.adoptions} |"
            for arm in primary
        ),
        "",
        f"NN minus fixed mean stressed quoted net: {report.paired_gain:.6f} points per assigned later drop. "
        f"Descriptive paired 95% interval: {report.paired_interval}. "
        f"Fixed-look conditional-mean interval: {report.bounded_gain_interval}.",
        "",
        *(["Unmet gates:", "", *(f"- {reason}." for reason in report.reasons), ""] if report.reasons else []),
        "## Investor cost function",
        "",
        "Loss is negative mean log wealth growth, plus squared maximum settled drawdown and mean squared negative "
        "one-drop capital returns. All assigned drops count, including abstentions. All cash scores zero; "
        "ROI on zero spending is unavailable.",
        "",
        f"Declared weights: drawdown {objective.drawdown_weight:g}, downside {objective.downside_weight:g}. "
        f"Starting shadow capital: {objective.initial_points:g} points. "
        f"Each quote is stressed by {objective.cost_reserve:g} points, capped at one, and hypothetical completion takes "
        f"{objective.completion_delay:g}s before cooldown starts.",
        "",
        "The secondary NN estimates economic loss from five normalized controls. Its regression MSE is distinct from "
        "investor loss. Projected input optimization proposes local settings; exact replay must improve a separate "
        "historical validation suffix within the drawdown limit before use on the next drop.",
        "",
        "## Figures",
        "",
        "- [Exact and neural-estimated training loss surface](cost-function.png)",
        "- [Later capital and settled drawdown](wealth.png)",
        "- [Five control trajectories](controls.png)",
        "- [Investor-loss components](loss-components.png)",
        "- [Capital ROI and return on spent points](roi.png)",
        "- [Historical validation and surrogate diagnostics](validation.png)",
        "- [Measured completed-fit CPU latency](latency.png)",
        "- [Seed variation on shared drops](seed-comparison.png)",
        "",
        "## Retained evidence and replay",
        "",
        "- [Complete report and every sequential decision](data/tuner-report.json)",
        "- [Public causal forecasts and receipt clocks](data/tuner-input.json)",
        "- [Frozen experiment](data/specification.json)",
        "- [Runtime-compatible grouped configuration](data/tuner-settings.json)",
        "- [All sequential paths as CSV](data/sequential-paths.csv)",
        "- [Renderer, palette and artifact hashes](data/tuner-plot-index.json)",
        "",
        "From the repository root with its locked Poetry environment:",
        "",
        chr(96) * 3 + "bash",
        "poetry run bouncemarket tuner-study results",
        "poetry run bouncemarket tuner-study results --phase development",
        "poetry run bouncemarket tuner-study render --destination build/runtime-tuner-replay",
        chr(96) * 3,
        "",
        "## Interpretation",
        "",
        "The tuner adjusts minimum win probability, minimum edge, maximum quoted price, completion-time bet interval "
        "and minimum quoted stake. Share caps, point reservations and the per-drop cap stay fixed. Every control change "
        "precedes a new drop. A completed drop enters training only after its previously issued controls have been scored.",
        "",
        "Each fit separates an earlier training prefix from a historical validation suffix in a bounded rolling window. "
        "Those past validation drops may enter later fits; these gates are engineering controls. The later full campaign "
        "scores the fixed adaptive algorithm prequentially. These reused captures are not prospective confirmation.",
        "",
        "Shared hard filters, fresh-frame checks, cash availability, reservations and cross-drop cooldown use all "
        "observed announcements. Fills, order-induced prices and counterfactual market responses are unobserved. "
        "Cost and completion-delay reserves are stress assumptions. Runtime execution metrics retain actual attributable "
        "profit separately from shadow utility.",
        "",
        "The secondary NN has 113 trainable parameters and performs bounded local search. It cannot establish globally "
        "maximum ROI or guaranteed profit. Settled drawdown penalties do not bound future drawdown probability. A final "
        "accepted proposal may have no later drop on which to issue it; adoptions count changes actually used.",
        "",
        "See [runtime tuning and its cost function](../../docs/runtime-tuner.md) for the formula, lifecycle and sources.",
        "",
    ]
    return "\n".join(lines)


def render_tuner_report(report: TunerStudyReport, output: Path) -> dict[str, str]:
    """
    Render eight measured figures with exact report, renderer and palette bindings.

    Args:
        report (TunerStudyReport): Validated immutable study.
        output (Path): Root containing its numerical inventory.

    Returns:
        dict[str, str]: Figure names and final PNG digests.

    Raises:
        ValueError: If the numerical report or renderer changes during export.
    """
    checked, data = read_tuner_report(output)
    if checked != report:
        raise ValueError("Render only the unchanged validated tuner report")
    bindings = source_digests(_SOURCES)
    report_sha = hashlib.sha256((output / "data/tuner-report.json").read_bytes()).hexdigest()
    palette = theme()
    colors = {"fixed": palette.foreground, "neural": palette.colors[0], "grid": palette.colors[2], "cash": palette.colors[1]}
    primary = tuple(arm for arm in report.arms if arm.phase == "confirmation" and arm.seed == report.settings.seeds[0])
    artifacts: dict[str, str] = {}
    _LOGGER.info("Rendering separate runtime-tuner investor and control evidence")

    # The surface owns only the first development fit's training prefix.
    figure, axes = create_figure(
        "Investor loss around the starting controls",
        "Can the secondary NN approximate an exact training-only loss slice?",
        columns=2,
        footer_lines=1,
    )
    if report.surface:
        from matplotlib.colors import LinearSegmentedColormap

        xs = sorted({point.min_probability for point in report.surface})
        ys = sorted({point.min_edge for point in report.surface})
        values = [value for point in report.surface for value in (point.exact_loss, point.predicted_loss) if value is not None]
        lower, upper = min(values), max(values)
        if upper <= lower:
            lower, upper = lower - 1e-6, upper + 1e-6
        cmap = LinearSegmentedColormap.from_list("investor-loss", (palette.colors[2], "#fff8e5", palette.colors[0])).with_extremes(
            bad="white"
        )
        for axis, field, title in zip(
            axes,
            ("exact_loss", "predicted_loss"),
            ("Exact hard-filter replay", "Secondary NN estimate"),
            strict=True,
        ):
            grid = np.full((len(ys), len(xs)), np.nan)
            for point in report.surface:
                value = getattr(point, field)
                if value is not None:
                    grid[ys.index(point.min_edge), xs.index(point.min_probability)] = value
            surface = axis.imshow(
                np.ma.masked_invalid(grid),
                origin="lower",
                aspect="auto",
                extent=(xs[0], xs[-1], ys[0], ys[-1]),
                cmap=cmap,
                vmin=lower,
                vmax=upper,
            )
            axis.set(xlabel="Minimum modeled win probability", ylabel="Minimum quoted edge", title=title)
            figure.colorbar(surface, ax=axis, fraction=0.05, pad=0.03)
    else:
        for axis in axes:
            axis.text(0.5, 0.5, "No supported neural fit", transform=axis.transAxes, ha="center")
    figure.text(
        0.5,
        0.055,
        f"Lower is better. Other filters stay at their start; {len(report.surface_round_ids)} training drops. White = unavailable.",
        ha="center",
        fontsize=9,
    )
    artifacts["cost-function.png"] = save_figure(figure, output / "cost-function.png")

    figure, axes = create_figure(
        "Cold-start later shadow capital",
        "How did fixed and adaptive controls affect allocated capital and settled drawdown?",
        rows=2,
    )
    for arm in primary:
        axes[0].plot(
            range(len(arm.path.steps) + 1),
            [report.settings.tuner.objective.initial_points, *(step.cash for step in arm.path.steps)],
            color=colors[arm.method],
            label=_LABELS[arm.method],
        )
        axes[1].plot(range(len(arm.path.steps) + 1), [0.0, *(step.drawdown for step in arm.path.steps)], color=colors[arm.method])
    axes[0].set(xlabel="Independent later drop", ylabel="Shadow capital (stressed points)")
    axes[1].set(xlabel="Independent later drop", ylabel="Settled drawdown fraction")
    axes[0].legend(loc="upper left", fontsize=8)
    artifacts["wealth.png"] = save_figure(figure, output / "wealth.png")

    figure, axes = create_figure(
        "Controls issued before each later drop",
        "Which starting parameters did the adaptive methods actually change?",
        rows=3,
        columns=2,
    )
    names = ("Minimum win probability", "Minimum edge", "Maximum quoted price", "Bet interval (seconds)", "Minimum quoted stake")
    for index, (axis, name, start) in enumerate(zip(axes[:5], names, report.settings.start.values(), strict=True)):
        axis.axhline(start, linestyle="--", color=palette.foreground, label="Command start")
        for arm in primary:
            if arm.method in {"neural", "grid"}:
                axis.step(
                    range(1, len(arm.path.steps) + 1),
                    [step.parameters.values()[index] for step in arm.path.steps],
                    where="post",
                    color=colors[arm.method],
                    label=_LABELS[arm.method],
                )
        axis.set(xlabel="Independent later drop", ylabel=name)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].axis("off")
    axes[5].legend(handles, labels, loc="center")
    artifacts["controls.png"] = save_figure(figure, output / "controls.png")

    figure, axes = create_figure(
        "Investor objective components",
        "How much loss comes from growth, drawdown and downside?",
    )
    objective = report.settings.tuner.objective
    positions = np.arange(len(primary))
    components = (
        (
            "Negative mean log growth",
            tuple(-arm.path.score.mean_log_growth if arm.path.score.mean_log_growth is not None else np.nan for arm in primary),
        ),
        ("Squared drawdown penalty", tuple(objective.drawdown_weight * arm.path.score.maximum_drawdown**2 for arm in primary)),
        ("Squared downside penalty", tuple(objective.downside_weight * arm.path.score.downside_mean for arm in primary)),
    )
    for index, ((label, component_values), color) in enumerate(zip(components, palette.colors, strict=True)):
        axes[0].bar(positions + (index - 1) * 0.22, component_values, width=0.22, label=label, color=color)
    axes[0].axhline(0, color=palette.grid)
    axes[0].set_xticks(positions, [_LABELS[arm.method] for arm in primary])
    axes[0].set(ylabel="Economic-loss component (lower is better)")
    axes[0].legend(loc="upper right", fontsize=8)
    artifacts["loss-components.png"] = save_figure(figure, output / "loss-components.png")

    figure, axes = create_figure(
        "Two different return denominators", "Did high return on spending also grow the whole bankroll?", columns=2
    )
    for axis, metric, title in zip(
        axes,
        ("capital_roi", "return_on_cost"),
        ("Net / initial capital", "Net / positive spending"),
        strict=True,
    ):
        for index, arm in enumerate(primary):
            value = getattr(arm.path.score, metric)
            if value is None:
                axis.text(index, 0, "Unavailable", rotation=90, ha="center", va="bottom", fontsize=8)
            else:
                axis.bar(index, 100 * value, color=colors[arm.method])
        axis.set_xticks(range(len(primary)), [_LABELS[arm.method] for arm in primary], rotation=15)
        axis.axhline(0, color=palette.grid)
        axis.set(ylabel="Return (%)", title=title)
    artifacts["roi.png"] = save_figure(figure, output / "roi.png")

    figure, axes = create_figure(
        "Historical validation gates", "Did proposals improve exact past utility, and how well did the NN fit?", columns=2
    )
    for arm in primary:
        if arm.method not in {"neural", "grid"}:
            continue
        changes = [
            proposal.reference.loss - proposal.validation.loss
            if proposal.reference.loss is not None and proposal.validation.loss is not None
            else np.nan
            for proposal in arm.proposals
        ]
        axes[0].plot(range(1, len(changes) + 1), changes, marker="o", color=colors[arm.method], label=_LABELS[arm.method])
        if arm.method == "neural":
            axes[1].plot(
                range(1, len(arm.proposals) + 1),
                [proposal.fit_mse if proposal.fit_mse is not None else np.nan for proposal in arm.proposals],
                color=colors[arm.method],
                marker="o",
            )
    axes[0].axhline(0, color=palette.grid)
    axes[0].set(xlabel="Completed proposal", ylabel="Reference loss - proposed loss")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].set(xlabel="Completed NN proposal", ylabel="Standardized training MSE")
    artifacts["validation.png"] = save_figure(figure, output / "validation.png")

    figure, axes = create_figure("Measured CPU proposal cost", "What completed-fit latency accompanied the two search methods?", columns=2)
    for axis, phase in zip(axes, ("development", "confirmation"), strict=True):
        for method in ("neural", "grid"):
            samples = [elapsed for arm in report.arms if arm.phase == phase and arm.method == method for elapsed in arm.fit_seconds]
            axis.scatter(range(1, len(samples) + 1), samples, s=18, color=colors[method], label=_LABELS[method])
        axis.set(xlabel="Completed fit across declared seeds", ylabel="CPU fit duration (seconds)", title=phase.title())
        axis.legend(loc="upper left", fontsize=8)
    artifacts["latency.png"] = save_figure(figure, output / "latency.png")

    figure, axes = create_figure(
        "Growth and drawdown across declared seeds",
        "Does the result persist across initialization and probe seeds on shared cohorts?",
        columns=2,
        footer_lines=1,
    )
    markers = ("o", "s", "^", "D", "v")
    for axis, phase in zip(axes, ("development", "confirmation"), strict=True):
        for arm in report.arms:
            if arm.phase == phase:
                seed_index = report.settings.seeds.index(arm.seed)
                axis.scatter(
                    100 * arm.path.score.maximum_drawdown,
                    100 * arm.path.score.capital_roi,
                    color=colors[arm.method],
                    marker=markers[seed_index],
                    s=45,
                    label=_LABELS[arm.method] if seed_index == 0 else None,
                )
        axis.set(xlabel="Maximum settled drawdown (%)", ylabel="Capital ROI (%)", title=phase.title())
        axis.legend(loc="upper right", fontsize=8)
    figure.text(
        0.5,
        0.055,
        "Markers are seeds, not additional independent drops. Coincident points retain their actual coordinates.",
        ha="center",
        fontsize=9,
    )
    artifacts["seed-comparison.png"] = save_figure(figure, output / "seed-comparison.png")
    publish_bytes(_readme(report, data).encode(), output / "README.md")
    if source_digests(_SOURCES) != bindings or hashlib.sha256((output / "data/tuner-report.json").read_bytes()).hexdigest() != report_sha:
        raise ValueError("Tuner report or renderer changed during export")
    receipt = {"report_sha256": report_sha, "source_sha256": bindings, "palette_sha256": palette.sha256, "artifacts_sha256": artifacts}
    publish_bytes((json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode(), output / "data/tuner-plot-index.json")
    _LOGGER.info("Retained %d tuner study figures with exact numerical and source receipts", len(artifacts))
    return artifacts


def replay_tuner_report(source: Path, destination: Path) -> dict[str, str]:
    """
    Copy only validated numerical evidence and render into a new root.

    Args:
        source (Path): Existing source-bound study.
        destination (Path): Unused replay directory.

    Returns:
        dict[str, str]: Re-rendered measured figure digests.

    Raises:
        ValueError: If the destination exists or is symbolic.
    """
    report, _ = read_tuner_report(source)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Choose an unused runtime-tuner replay directory")
    for name in (*report.data_sha256, "data/tuner-report.json"):
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        publish_bytes((source / name).read_bytes(), path)
    return render_tuner_report(report, destination)
