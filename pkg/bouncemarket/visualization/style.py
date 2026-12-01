"""
Share the cached Tiger Lily Plants palette and readable CPU figure layout across studies.
"""

from __future__ import annotations

import hashlib
import json
import textwrap
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

from attrs import frozen

from bouncemarket import configure_plot_cache

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["Theme", "create_figure", "save_figure", "theme", "check_layout_bounds"]


@frozen
class Theme:
    """
    Retain the reviewed palette roles and exact source asset binding.

    Attributes:
        foreground (str): Dark text and annotation color on white.
        background (str): White figure and axes background.
        colors (tuple[str, ...]): Orange, gold, and leaf-green data roles.
        grid (str): Quiet warm grid and spine color.
        sha256 (str): Digest of the packaged palette and its upstream provenance.
    """

    foreground: str
    background: str
    colors: tuple[str, ...]
    grid: str
    sha256: str


@lru_cache(maxsize=1)
def theme() -> Theme:
    """
    Load the packaged palette once without fetching the brand site during rendering.

    Returns:
        Theme: Immutable color roles with a source-asset digest.
    """
    data = files("bouncemarket").joinpath("assets/palette.json").read_bytes()
    payload = json.loads(data)
    return Theme(
        payload["foreground"],
        payload["background"],
        tuple(payload[key] for key in ("primary", "secondary", "tertiary")),
        payload["grid"],
        hashlib.sha256(data).hexdigest(),
    )


def create_figure(
    title: str, question: str, *, rows: int = 1, columns: int = 1, legend_rows: int = 0, footer_lines: int = 0
) -> tuple[Figure, list[Axes]]:
    """
    Reserve header space and apply consistent readable plot styling.

    Args:
        title (str): Concise scientific figure title.
        question (str): Evidence question immediately beneath the title.
        rows (int): Positive subplot row count.
        columns (int): Positive subplot column count.
        legend_rows (int): Extra reserved header rows for legends drawn above the first axes.
        footer_lines (int): Reserved caption lines below axes, ticks and horizontal labels.

    Returns:
        tuple[Figure, list[Axes]]: Owned Agg figure and row-major styled axes.
    """
    configure_plot_cache(Path.cwd() / ".cache/matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    palette = theme()
    wrapped_title = textwrap.fill(title, width=68 if columns == 1 else 86)
    wrapped_question = textwrap.fill(question, width=96 if columns == 1 else 124)
    title_lines = len(wrapped_title.splitlines())
    question_lines = len(wrapped_question.splitlines())
    header = 0.72 + 0.29 * title_lines + 0.18 * question_lines + 0.2 * legend_rows
    footer = 0.9 + 0.3 * footer_lines
    height = 3.2 * rows + header + footer
    result = Figure(figsize=(10 if columns == 1 else 13, height), facecolor=palette.background)
    FigureCanvasAgg(result)
    result.suptitle(wrapped_title, y=1 - 0.16 / height, fontsize=16, color=palette.foreground, va="top")
    result.text(
        0.5, 1 - (0.25 + 0.29 * title_lines) / height, wrapped_question, ha="center", va="top", fontsize=10, color=palette.foreground
    )
    axes = [result.add_subplot(rows, columns, index + 1) for index in range(rows * columns)]
    result.subplots_adjust(top=1 - header / height, bottom=footer / height, left=0.1, right=0.97, hspace=0.65, wspace=0.33)
    for axis in axes:
        axis.set_facecolor(palette.background)
        axis.tick_params(colors=palette.foreground)
        axis.xaxis.label.set_color(palette.foreground)
        axis.yaxis.label.set_color(palette.foreground)
        axis.title.set_color(palette.foreground)
        axis.grid(alpha=0.45, color=palette.grid)
        for spine in axis.spines.values():
            spine.set_color(palette.grid)
    return result, axes


def check_layout_bounds(figure: Figure) -> None:
    """
    Check rendered axes, labels, captions and legends against the owned canvas without opening exported images.

    Args:
        figure (Figure): Owned Agg figure with its final text and layout.

    Returns:
        None: Draws the canvas and verifies every visible layout bounding rectangle within a one-pixel rounding tolerance.

    Raises:
        ValueError: If the canvas is unsupported or a visible layout element extends outside it.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    if not isinstance(figure.canvas, FigureCanvasAgg):
        raise ValueError("Layout verification requires an owned Agg canvas")
    figure.draw_without_rendering()
    bounds = figure.bbox
    boxes = [axis.get_tightbbox() for axis in figure.axes if axis.get_visible()]
    boxes.extend(artist.get_window_extent() for artist in (*figure.texts, *figure.legends) if artist.get_visible())
    if any(
        box is not None and (box.x0 < bounds.x0 - 1 or box.y0 < bounds.y0 - 1 or box.x1 > bounds.x1 + 1 or box.y1 > bounds.y1 + 1)
        for box in boxes
    ):
        raise ValueError("A visible plot label or panel extends outside the exported canvas")


def save_figure(figure: Figure, path: Path) -> str:
    """
    Save an exclusively created PNG and return its exact artifact digest.

    Args:
        figure (Figure): Owned fully specified CPU figure.
        path (Path): New PNG output destination.

    Returns:
        str: SHA-256 of the final PNG bytes; the figure is cleared after saving.
    """
    palette = theme()
    # Explicit legend colors remain legible without changing process-wide Matplotlib settings.
    for axis in figure.axes:
        legend = axis.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor(palette.background)
            legend.get_frame().set_edgecolor(palette.grid)
            for text in legend.get_texts():
                text.set_color(palette.foreground)
        for text in axis.texts:
            text.set_color(palette.foreground)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=150)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    figure.clear()
    return digest
