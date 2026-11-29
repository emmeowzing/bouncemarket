"""
Render frozen live-session cash, betting and independent-drop accuracy measurements.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from attrs import asdict

from bouncemarket.studies.uncertainty import bounded_score_interval
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from bouncemarket.studies.live.session import SessionSample, SessionSnapshot

__all__ = ["render_session"]


def _series(snapshot: SessionSnapshot, select: Callable[[SessionSample], float | None]) -> tuple[list[float], list[float]]:
    """
    Preserve the complete changed-state timeline and represent unavailable metrics with gaps.

    Args:
        snapshot (SessionSnapshot): Immutable full session history.
        select (Callable[[SessionSample], float | None]): Explicit metric selector.

    Returns:
        tuple[list[float], list[float]]: Session minutes and metric values, with NaN gaps for unavailable evidence.
    """
    values = [select(sample) for sample in snapshot.samples]
    return [sample.elapsed_seconds / 60 for sample in snapshot.samples], [value if value is not None else math.nan for value in values]


def _line(axis: Axes, snapshot: SessionSnapshot, select: Callable[[SessionSample], float | None], label: str, index: int) -> None:
    """
    Draw one descriptive timeline using both a label and distinguishable line style.

    Args:
        axis (Axes): Caller-owned target axes.
        snapshot (SessionSnapshot): Frozen session measurements.
        select (Callable[[SessionSample], float | None]): Metric accessor without external state.
        label (str): Meaning and units of the selected series.
        index (int): Stable semantic palette and line-style index.

    Returns:
        None: Adds a complete timeline with unavailable observations left as gaps.
    """
    palette = theme()
    minutes, values = _series(snapshot, select)
    axis.step(
        minutes,
        values,
        where="post",
        label=label,
        color=palette.colors[index % len(palette.colors)],
        linestyle=("-", "--", ":", "-.")[index % 4],
    )


def _accuracy(snapshot: SessionSnapshot, output: Path) -> str:
    """
    Plot cumulative model scores with one pre-close prediction per eligible independent drop.

    Args:
        snapshot (SessionSnapshot): Frozen selected forecasts and their independently observed outcomes.
        output (Path): Exclusive PNG destination.

    Returns:
        str: Digest of the saved accuracy/Brier figure.
    """
    figure, axes = create_figure(
        "Session forecast accuracy",
        "How accurate were the last observed pre-close forecasts on completed non-training drops?",
        rows=2,
        footer_lines=2,
    )
    palette = theme()
    indices = [item.settlement_index for item in snapshot.forecasts]
    correct = 0
    brier_total = 0.0
    accuracy = []
    brier = []
    for count, outcome in enumerate(snapshot.forecasts, start=1):
        correct += outcome.correct
        brier_total += outcome.brier_score
        accuracy.append(correct / count)
        brier.append(brier_total / count)
    for axis, values, label, scores in zip(
        axes,
        (accuracy, brier),
        ("Forecast accuracy", "Mean Brier score (lower is better)"),
        (tuple(float(item.correct) for item in snapshot.forecasts), tuple(item.brier_score for item in snapshot.forecasts)),
        strict=True,
    ):
        axis.plot(indices, values, color=palette.colors[0], marker="o" if len(indices) < 30 else None, label=label)
        if indices and len(scores) <= 10000:
            interval = bounded_score_interval(scores)
            assert interval.lower is not None and interval.upper is not None
            axis.errorbar(
                indices[-1],
                values[-1],
                yerr=[[values[-1] - interval.lower], [interval.upper - values[-1]]],
                fmt="none",
                ecolor=palette.colors[2],
                capsize=4,
                label="Current 95% sequential bound",
            )
        if not indices:
            axis.text(0.5, 0.5, "Awaiting eligible settled forecasts", transform=axis.transAxes, ha="center")
        axis.set(xlabel="Observed settled drop index", ylabel=label, ylim=(-0.04, 1.04))
        axis.legend(fontsize=8)
    summary = snapshot.samples[-1].forecast
    figure.text(
        0.1,
        0.035,
        f"Scored drops: {summary.scored_rounds}; excluded incomplete: {summary.incomplete_rounds}; "
        f"training overlap: {summary.training_overlap_rounds}; no open forecast: {summary.missing_forecast_rounds}.\n"
        "Bounds apply to each curve's average conditional score risk over repeated looks, not jointly across metrics or to future runs.",
        fontsize=8,
        color=palette.foreground,
    )
    return save_figure(figure, output)


def _balance(snapshot: SessionSnapshot, output: Path) -> str:
    """
    Separate observed account cash from attributable settled bot returns.

    Args:
        snapshot (SessionSnapshot): Frozen account and priced-share observations.
        output (Path): Exclusive PNG destination.

    Returns:
        str: Digest of the saved balance and return figure.
    """
    figure, axes = create_figure(
        f"{'Hypothetical' if snapshot.mode == 'dry-run' else 'Live'} session points",
        "How did observed account cash and this session's settled betting returns change?",
        rows=2,
        footer_lines=2,
    )
    _line(axes[0], snapshot, lambda sample: sample.betting.account.current_points if sample.betting.account else None, "Server cash", 0)
    _line(axes[0], snapshot, lambda sample: sample.betting.account.starting_points if sample.betting.account else None, "Starting cash", 1)
    _line(
        axes[1], snapshot, lambda sample: sample.betting.account.change_points if sample.betting.account else None, "Account cash change", 0
    )
    _line(
        axes[1],
        snapshot,
        lambda sample: sample.betting.performance.settled_net_points if sample.betting.performance else None,
        "Hypothetical quote-based net" if snapshot.mode == "dry-run" else "Bot settled net (reconciled charges)",
        2,
    )
    for axis in axes:
        axis.set(xlabel="Session time (minutes)", ylabel="Game points")
        axis.legend(fontsize=8)
    if not any(sample.betting.account is not None for sample in snapshot.samples):
        axes[0].text(0.5, 0.5, "Awaiting numerical account update", transform=axes[0].transAxes, ha="center")
    performance = snapshot.samples[-1].betting.performance
    coverage = f"{performance.priced_settled_orders}/{performance.settled_orders}" if performance is not None else "unavailable"
    figure.text(
        0.1,
        0.035,
        "Cash is the latest received server snapshot and includes open positions and other activity on the same account.\n"
        f"Settled-cost coverage: {coverage}. Missing execution charges remain unavailable; dry-run never changes actual account cash.",
        fontsize=8,
        color=theme().foreground,
    )
    return save_figure(figure, output)


def _betting(snapshot: SessionSnapshot, output: Path) -> str:
    """
    Plot outcome counts, descriptive share win rate, average returns and return on settled cost.

    Args:
        snapshot (SessionSnapshot): Frozen live or hypothetical betting measurements.
        output (Path): Exclusive PNG destination.

    Returns:
        str: Digest of the saved betting-performance figure.
    """
    figure, axes = create_figure(
        f"{'Hypothetical' if snapshot.mode == 'dry-run' else 'Live'} betting performance",
        "How often did purchased shares win, and what were their average gains and losses?",
        rows=2,
        columns=2,
        footer_lines=2,
    )
    _line(
        axes[0],
        snapshot,
        lambda sample: float(sample.betting.hypothetical.wins if sample.betting.hypothetical else sample.betting.wins),
        "Won",
        2,
    )
    _line(
        axes[0],
        snapshot,
        lambda sample: float(sample.betting.hypothetical.losses if sample.betting.hypothetical else sample.betting.losses),
        "Lost",
        0,
    )
    _line(
        axes[0],
        snapshot,
        lambda sample: float(
            sample.betting.hypothetical.unsettled_shares if sample.betting.hypothetical else sample.betting.unsettled_orders
        ),
        "Pending",
        1,
    )
    _line(axes[0], snapshot, lambda sample: float(sample.betting.failed_or_unknown_orders), "Failed/unknown acceptance", 3)
    _line(
        axes[1], snapshot, lambda sample: sample.betting.performance.win_rate if sample.betting.performance else None, "Share win rate", 0
    )
    _line(
        axes[2],
        snapshot,
        lambda sample: sample.betting.performance.average_win_points if sample.betting.performance else None,
        "Mean winning share net",
        2,
    )
    _line(
        axes[2],
        snapshot,
        lambda sample: sample.betting.performance.average_loss_points if sample.betting.performance else None,
        "Mean losing share net",
        0,
    )
    _line(
        axes[2],
        snapshot,
        lambda sample: sample.betting.performance.average_net_points if sample.betting.performance else None,
        "Mean net per settled share",
        1,
    )
    _line(
        axes[3],
        snapshot,
        lambda sample: sample.betting.performance.return_on_cost if sample.betting.performance else None,
        "Settled net / settled cost",
        0,
    )
    for axis, label in zip(axes, ("Share count", "Winning fraction", "Net game points per share", "Return on cost (ratio)"), strict=True):
        axis.set(xlabel="Session time (minutes)", ylabel=label)
        axis.legend(fontsize=8)
    axes[1].set_ylim(-0.04, 1.04)
    figure.text(
        0.1,
        0.035,
        "Repeated shares in one drop share an outcome; share win rate is descriptive and differs from independent-drop forecast accuracy.\n"
        "Live net returns require reconciled execution costs. Hypothetical returns use quotes; unpriced live returns stay missing.",
        fontsize=8,
        color=theme().foreground,
    )
    return save_figure(figure, output)


def render_session(snapshot: SessionSnapshot, output: Path) -> dict[str, str]:
    """
    Refresh owned session figures atomically per file and publish the final matching numerical receipt last.

    Local I/O errors propagate; a previous file remains available until its replacement is ready.

    Args:
        snapshot (SessionSnapshot): Immutable changed-state history; no model, transport or credential is supplied.
        output (Path): Existing exclusively owned private plot directory.

    Returns:
        dict[str, str]: Final PNG filenames and exact saved digests; all current inputs remain in session-metrics.json.

    Raises:
        ValueError: If no session sample exists.
    """
    if not snapshot.samples:
        raise ValueError("Session plots require at least one numerical sample")
    with TemporaryDirectory(prefix=".refresh-", dir=output) as directory:
        temporary = Path(directory)
        artifacts = {
            "accuracy.png": _accuracy(snapshot, temporary / "accuracy.png"),
            "balance.png": _balance(snapshot, temporary / "balance.png"),
            "betting.png": _betting(snapshot, temporary / "betting.png"),
        }
        report = {
            "format_version": 1,
            "session": asdict(snapshot),
            "artifacts": artifacts,
            "palette_sha256": theme().sha256,
            "forecast_selection": "Last actually observed open-market forecast per complete non-training drop",
            "account_scope": "Latest numeric account snapshots; cash change can include open positions and external account activity",
        }
        receipt = temporary / "session-metrics.json"
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        receipt.chmod(0o600)
        for name in (*artifacts, receipt.name):
            os.replace(temporary / name, output / name)
    return artifacts
