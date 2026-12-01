"""
Animate exact learned connection weights and neuron biases with fixed scales across a training replay.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.storage import publish_bytes
from bouncemarket.visualization.gif import TimedGifWriter
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, theme

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from bouncemarket.studies.weight_training import WeightHistory

__all__ = ["render_weights"]

_LOGGER = logging.getLogger(__name__)
_POSITIVE_COLOR = "#0072B2"
_SOURCES = (
    "studies/weight_training.py",
    "learning/network.py",
    "learning/kernels.py",
    "learning/examples.py",
    "learning/features.py",
    "visualization/weights.py",
    "visualization/gif.py",
    "visualization/style.py",
    "visualization/provenance.py",
)


def _check_text_bounds(figure: Figure) -> None:
    """
    Reject clipped labels mechanically without reopening an exported image.

    Args:
        figure (Figure): Agg figure whose current frame has already rendered.

    Returns:
        None: Every visible nonempty label lies inside the exported canvas.

    Raises:
        ValueError: If a label is outside the raster or the expected Agg canvas is unavailable.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.text import Text

    if not isinstance(figure.canvas, FigureCanvasAgg):
        raise ValueError("Weight rendering requires an owned Agg canvas")
    bounds = figure.bbox
    for artist in figure.findobj(Text):
        if isinstance(artist, Text) and artist.get_visible() and artist.get_text():
            box = artist.get_window_extent()
            if box.x0 < bounds.x0 or box.y0 < bounds.y0 or box.x1 > bounds.x1 or box.y1 > bounds.y1:
                raise ValueError("A weight-animation label extends outside the exported canvas")


def render_weights(history: WeightHistory, output: Path, *, history_sha256: str, duration_ms: int = 160) -> dict[str, str]:
    """
    Render every retained checkpoint without retraining, interpolating weights or changing neuron order.

    Orange/white/blue gives sign and magnitude on one fixed symmetric-log scale; thickness uses fixed log1p magnitude.
    Negative connections are also dashed so their sign does not depend on distinguishing colors.
    Biases color destination nodes, and five matrix panels retain all 722 individual connection values.

    Args:
        history (WeightHistory): Validated initial and post-drop numerical snapshots.
        output (Path): Destination for new GIF, final PNG and data receipt; existing unrelated files remain untouched.
        history_sha256 (str): Digest of the exact saved compressed snapshot artifact.
        duration_ms (int): Uniform positive ten-millisecond-quantized display duration; endpoints pause longer.

    Returns:
        dict[str, str]: Exact GIF and final PNG digests.

    Raises:
        ValueError: If timing or exclusive artifact destinations are invalid.
    """
    if not 40 <= duration_ms <= 2000 or duration_ms % 10:
        raise ValueError("Select a GIF frame duration from 40 through 2000 in ten-millisecond units")
    paths = (output / "cascade-weights.gif", output / "cascade-weights-final.png", output / "data/weights-plot-receipt.json")
    if any(path.exists() for path in paths):
        raise ValueError("Render weights to unused artifact paths")
    output.mkdir(parents=True, exist_ok=True)
    (output / "data").mkdir(exist_ok=True)
    figure, axes = create_figure(
        "Watch the cascade learn 100 recorded drops" if len(history.replay_ids) == 100 else "Watch the cascade learn recorded drops",
        "How do learned connection weights and neuron biases change after each complete drop?",
    )
    figure.delaxes(axes[0])
    figure.set_size_inches(14, 10)

    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
    from matplotlib.ticker import StrMethodFormatter

    palette = theme()
    # Retain project orange but pair it with blue rather than requiring red-green discrimination.
    signed_colors = (palette.colors[0], "#FFFFFF", _POSITIVE_COLOR)
    # An odd lookup-table size keeps the zero midpoint exactly white.
    colormap = LinearSegmentedColormap.from_list("signed_project_weights", signed_colors, N=257)
    widths = (len(history.snapshots[0].layers[0].weights), *(len(layer.biases) for layer in history.snapshots[0].layers))
    maximum = max(
        abs(value)
        for snapshot in history.snapshots
        for layer in snapshot.layers
        for values in (*layer.weights, layer.biases)
        for value in values
    )
    scale = max(maximum, 1e-12)
    linear_threshold = 0.1
    normalization = SymLogNorm(linear_threshold, vmin=-scale, vmax=scale)
    diagram = figure.add_axes((0.045, 0.34, 0.91, 0.48))
    diagram.set_xlim(-0.35, len(widths) - 0.65)
    diagram.set_ylim(-1.12, 1.17)
    diagram.axis("off")
    positions = tuple(
        np.column_stack((np.full(width, number), np.linspace(0.92, -0.92, width) if width > 1 else np.zeros(1)))
        for number, width in enumerate(widths)
    )

    # Stable neuron indices and a single global scale make movement reflect actual tensor changes across all frames.
    segments = [
        (positions[layer][left], positions[layer + 1][right])
        for layer in range(len(widths) - 1)
        for left in range(widths[layer])
        for right in range(widths[layer + 1])
    ]
    connections = LineCollection(segments, zorder=1)
    diagram.add_collection(connections)
    nodes = []
    names = ("Position", "Hidden 1", "Hidden 2", "Hidden 3", "Hidden 4", "Right logit")
    for index, (points, name) in enumerate(zip(positions, names, strict=True)):
        nodes.append(diagram.scatter(points[:, 0], points[:, 1], s=50, edgecolors=palette.foreground, linewidths=0.55, zorder=2))
        diagram.text(index, 1.07, f"{name}\n{widths[index]} neurons" if index != 5 else f"{name}\n1 neuron", ha="center", fontsize=10)
    diagram.text(-0.18, positions[0][0, 1], "x", ha="right", va="center", fontsize=10)
    diagram.text(-0.18, positions[0][1, 1], "y", ha="right", va="center", fontsize=10)
    nodes[0].set_facecolor("white")
    status = figure.text(0.5, 0.858, "", ha="center", fontsize=12, color=palette.foreground)
    figure.text(
        0.5,
        0.315,
        "Dashed = negative; solid = nonnegative; thickness = magnitude; node fill = bias. All 722 weights and 59 biases retained.",
        ha="center",
        fontsize=10,
        color=palette.foreground,
    )
    heatmaps = []
    for index, layer in enumerate(history.snapshots[0].layers):
        axis = figure.add_axes((0.055 + index * 0.184, 0.13, 0.155, 0.135))
        heatmaps.append(axis.imshow(np.asarray(layer.weights).T, cmap=colormap, norm=normalization, aspect="auto", interpolation="nearest"))
        axis.set_title(f"{widths[index]} to {widths[index + 1]} weights", fontsize=10)
        axis.set_xlabel("Source neuron", fontsize=8)
        axis.set_ylabel("Destination", fontsize=8)
        axis.tick_params(labelsize=7)
    bar = figure.colorbar(
        heatmaps[0],
        cax=figure.add_axes((0.33, 0.063, 0.34, 0.014)),
        orientation="horizontal",
        ticks=sorted({-scale, -min(scale, linear_threshold), 0, min(scale, linear_threshold), scale}),
        format=StrMethodFormatter("{x:.3g}"),
    )
    bar.set_label("Signed scalar value; fixed symmetric-log scale (linear within +/-0.1)", fontsize=9)
    figure.text(0.05, 0.073, "Orange: negative", fontsize=9, color=palette.foreground)
    figure.text(0.79, 0.073, "Blue: positive", fontsize=9, color=palette.foreground)
    figure.text(
        0.5,
        0.012,
        f"Retrospective replay | {history.epochs_per_drop} Adam epochs/drop, fresh optimizer | original training pinned | research copy",
        ha="center",
        fontsize=9,
        color=palette.foreground,
    )
    durations = (1200, *(duration_ms for _ in history.snapshots[1:-1]), 2400)
    writer = TimedGifWriter(durations)
    _LOGGER.info("Rendering %d actual parameter states with a fixed signed scale", len(history.snapshots))
    try:
        with writer.saving(figure, str(paths[0]), dpi=100):
            for snapshot in history.snapshots:
                values = np.asarray([value for layer in snapshot.layers for row in layer.weights for value in row])
                magnitudes = np.log1p(np.abs(values) / linear_threshold) / np.log1p(scale / linear_threshold)
                colors = colormap(normalization(values))
                colors[:, 3] = 0.15 + 0.7 * magnitudes
                connections.set_colors(colors)
                connections.set_linestyle(["dashed" if value < 0 else "solid" for value in values])
                connections.set_linewidth([float(value) for value in 0.12 + 1.7 * magnitudes])
                for node, heatmap, layer in zip(nodes[1:], heatmaps, snapshot.layers, strict=True):
                    node.set_facecolor(colormap(normalization(np.asarray(layer.biases))))
                    heatmap.set_data(np.asarray(layer.weights).T)
                status.set_text(
                    f"Drop {snapshot.drop}/{len(history.replay_ids)} learned | {snapshot.training_drops} training drops, "
                    f"{snapshot.training_prefixes} prefixes | training cross-entropy {snapshot.cross_entropy:.4f}"
                )
                writer.grab_frame()
                if snapshot.drop in {0, len(history.replay_ids)}:
                    _check_text_bounds(figure)
            with paths[1].open("xb") as stream:
                figure.savefig(stream, format="png", dpi=100, facecolor="white")
    finally:
        figure.clear()
    artifacts = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths[:2]}
    receipt = {
        "history_sha256": history_sha256,
        "source_revision": history.source_revision,
        "source_sha256": source_digests(_SOURCES),
        "palette_sha256": palette.sha256,
        "artifacts": artifacts,
        "frames": len(history.snapshots),
        "frame_durations_ms": durations,
        "signed_scale": [-scale, scale],
        "color_scale": "symmetric-log",
        "signed_colors": {"negative": signed_colors[0], "zero": signed_colors[1], "positive": signed_colors[2]},
        "connection_sign_styles": {"negative": "dashed", "zero_or_positive": "solid"},
        "linear_threshold": linear_threshold,
        "thickness_scale": "log1p(abs(weight) / 0.1), normalized by the global maximum",
        "connections": len(segments),
        "biases": sum(widths[1:]),
        "interpolated_frames": 0,
        "endpoint_label_bounds_checked": True,
        "neuron_order": "original tensor index, unchanged across frames",
    }
    publish_bytes((json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode(), paths[2])
    _LOGGER.info("Saved weight animation and final architecture frame")
    return artifacts
