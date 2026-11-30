"""
Show the same measured frame timings as labeled stage timelines and absolute latency/bucket distributions.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import cattrs
import numpy as np
from matplotlib.patches import Patch

from bouncemarket.latency import Bucket, FrameTiming, exclusive_buckets
from bouncemarket.storage import publish_bytes
from bouncemarket.studies.latency import latency_sources, read_timings, timing_summary
from bouncemarket.visualization.style import check_layout_bounds, create_figure, save_figure, theme

__all__ = ["render_latency"]

_LOGGER = logging.getLogger(__name__)
_BUCKETS: tuple[Bucket, ...] = ("cpu", "gpu", "transfer", "wait", "overhead")
_LABELS = ("CPU wall", "GPU completion", "Transfer completion", "Buffer / wait", "Trace / unattributed")
_HATCHES = ("", "//", "..", "xx", "\\\\")


def _colors() -> tuple[str, ...]:
    """
    Apply reviewed brand roles with neutral waiting and instrumentation colors.

    Returns:
        tuple[str, ...]: Ordered CPU/GPU/transfer/wait/overhead colors.
    """
    palette = theme()
    return (*palette.colors, "#999999", palette.foreground)


def _timeline(rows: tuple[FrameTiming, ...], devices: tuple[str, ...], output: Path) -> str:
    """
    Plot complete measured median and tail frames with every stage labeled from receipt to completion.

    Args:
        rows (tuple[FrameTiming, ...]): Valid completed inference-frame evidence.
        devices (tuple[str, ...]): Bounded actual backend identities.
        output (Path): New PNG destination.

    Returns:
        str: Exact saved artifact digest.
    """
    figure, axes = create_figure(
        "Receive-to-decision frame timelines",
        "Which labeled CPU, GPU, transfer and waiting stages account for complete frame latency?",
        rows=len(devices),
        columns=2,
        footer_lines=2,
        legend_rows=1,
    )
    figure.set_size_inches(17, 5.2 * len(devices) + 2.2)
    figure.subplots_adjust(left=0.23, right=0.98, wspace=1.15, hspace=0.65)
    colors = dict(zip(_BUCKETS, _colors(), strict=True))
    hatches = dict(zip(_BUCKETS, _HATCHES, strict=True))
    for index, device in enumerate(devices):
        selected = sorted((item for item in rows if item.device == device), key=lambda item: (item.total_ns, item.sequence))
        for column, quantile in enumerate((0.5, 0.95)):
            item = selected[round((len(selected) - 1) * quantile)]
            axis = axes[index * 2 + column]
            stages = sorted(item.spans, key=lambda span: (span.start_ns, span.depth, span.end_ns))
            labels = []
            for position, span in enumerate(stages):
                duration = (span.end_ns - span.start_ns) / 1e6
                axis.barh(
                    position,
                    duration,
                    left=span.start_ns / 1e6,
                    height=0.7,
                    color=colors[span.bucket],
                    hatch=hatches[span.bucket],
                    edgecolor="white",
                    linewidth=0.5,
                )
                labels.append(f"{'  ' * span.depth}{span.stage} ({duration:.3f} ms)")
            total = item.total_ns / 1e6
            axis.axvline(total, color=theme().foreground, ls="--", lw=1)
            axis.set(
                yticks=list(range(len(labels))),
                yticklabels=labels,
                xlabel="Absolute milliseconds since local receipt",
                xlim=(0, max(0.001, total * 1.08)),
                title=f"{device.upper()} observed p{quantile * 100:.0f} frame {item.frame}: {total:.3f} ms end-to-end",
            )
            axis.invert_yaxis()
            axis.tick_params(axis="y", labelsize=7)
            values = ", ".join(f"{name}={value:.3g}" for name, value in zip(("x", "y", "vx", "vy", "ax", "ay"), item.values, strict=False))
            axis.text(0, -0.25, f"Model inputs (normalized): {values}", transform=axis.transAxes, fontsize=7, va="top")
    figure.legend(
        handles=[
            Patch(facecolor=color, hatch=hatch, label=label) for color, hatch, label in zip(_colors(), _HATCHES, _LABELS, strict=True)
        ],
        loc="upper center",
        bbox_to_anchor=(0.6, 0.88),
        ncols=3,
        fontsize=8,
    )
    figure.text(
        0.5,
        0.02,
        "Nested intervals show responsibility; parent bars include their children. Exclusive bucket totals count each instant once.\n"
        "GPU phases are synchronized profiling measurements. Device-event intervals remain separate from wall time. "
        "Trace output serialization is excluded.",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    check_layout_bounds(figure)
    return save_figure(figure, output)


def _distribution(rows: tuple[FrameTiming, ...], devices: tuple[str, ...], output: Path) -> str:
    """
    Show frame spread and the absolute contribution of every exclusive bucket using the same retained rows.

    Args:
        rows (tuple[FrameTiming, ...]): Valid completed inference-frame evidence.
        devices (tuple[str, ...]): Actual backend identities.
        output (Path): New PNG destination.

    Returns:
        str: Exact final artifact digest.
    """
    figure, axes = create_figure(
        "Absolute frame latency and bucket spread",
        "How much does receive-to-decision latency vary across frames, and where does each frame spend that time?",
        rows=len(devices),
        columns=2,
        footer_lines=2,
        legend_rows=1,
    )
    for index, device in enumerate(devices):
        selected = tuple(item for item in rows if item.device == device)
        total = np.asarray([item.total_ns / 1e6 for item in selected])
        buckets = [exclusive_buckets(item) for item in selected]
        left, right = axes[index * 2 : index * 2 + 2]
        ranks = np.arange(1, len(selected) + 1) / len(selected)
        left.plot(np.sort(total), ranks, color=theme().foreground, lw=2, label="End-to-end")
        values = np.asarray([[row[bucket] / 1e6 for row in buckets] for bucket in _BUCKETS])
        for bucket, color, style, label in zip(values, _colors(), ("-", "--", ":", "-.", "--"), _LABELS, strict=True):
            left.plot(np.sort(bucket), ranks, color=color, ls=style, label=label, alpha=0.9)
        left.set(
            xlabel="Absolute latency (ms; symlog near zero)",
            ylabel="Fraction of measured frames at or below",
            xscale="symlog",
            title=f"{device.upper()}: n={len(selected)}; p50 {np.median(total):.3f}, p95 {np.percentile(total, 95):.3f} ms",
        )
        left.set_xscale("symlog", linthresh=0.1)
        left.legend(fontsize=7, loc="lower right")
        right.stackplot(np.arange(len(selected)), *values, labels=_LABELS, colors=_colors(), alpha=0.85)
        right.plot(np.arange(len(selected)), total, color=theme().foreground, lw=0.7, label="End-to-end")
        right.set(
            xlabel="Measured decision-frame order (first measured call included)",
            ylabel="Absolute latency (ms)",
            title=f"{device.upper()}: mean {total.mean():.3f}, maximum {total.max():.3f} ms",
        )
        right.legend(fontsize=7, loc="upper right")
    figure.text(
        0.5,
        0.02,
        "Same complete decision frames in both views; no warmup frames removed. Bucket sums equal each frame's end-to-end wall time.\n"
        "Local stored replay excludes remote transport and order execution; live traces retain measured buffering/callback waits. "
        "Model preload is excluded.",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    check_layout_bounds(figure)
    return save_figure(figure, output)


def render_latency(trace: Path, output: Path) -> dict[str, str]:
    """
    Render both complementary views from exactly one existing raw timing source, with no model or network work.

    Args:
        trace (Path): Existing structured per-frame JSONL evidence from local replay or an explicitly traced live session.
        output (Path): New exclusive figure directory.

    Returns:
        dict[str, str]: Both PNG names and exact artifact digests.

    Raises:
        ValueError: If no complete decision frames exist or more than three backend identities are supplied.
    """
    timings = read_timings(trace)
    rows = tuple(item for item in timings if item.complete and item.values)
    devices = tuple(sorted({item.device for item in rows}))
    if not rows or not 1 <= len(devices) <= 3:
        raise ValueError("Latency figures require complete decision frames from one through three actual backends")
    output.mkdir(parents=True, exist_ok=False)
    _LOGGER.info("Rendering timeline and latency distributions from %d identical decision records", len(rows))
    artifacts = {
        "frame-timeline.png": _timeline(rows, devices, output / "frame-timeline.png"),
        "latency-distribution.png": _distribution(rows, devices, output / "latency-distribution.png"),
    }
    receipt = {
        "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "rendering_sources": latency_sources(),
        "palette_sha256": theme().sha256,
        "artifacts": artifacts,
        "summary": cattrs.unstructure(timing_summary(timings)),
        "same_rows_in_both_views": True,
        "inference_during_render": False,
        "canvas_bounds_checked": True,
    }
    publish_bytes((json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode(), output / "latency-plot-receipt.json")
    _LOGGER.info("Published both latency views and exact source/measurement bindings")
    return artifacts
