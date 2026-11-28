"""
Share the cached Tiger Lily Plants palette and readable CPU figure layout across studies.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

from attrs import frozen

from bouncemarket import configure_plot_cache

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["Theme", "create_figure", "save_figure", "theme"]


@frozen
class Theme:
    """
    Retain the reviewed palette roles and exact source asset binding.

    Attributes:
        foreground (str): Warm light text and annotation color.
        background (str): Dark brown figure and axes background.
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


def create_figure(title: str, question: str, *, rows: int = 1, columns: int = 1) -> tuple[Figure, list[Axes]]:
    """
    Reserve header space and apply consistent readable plot styling.

    Args:
        title (str): Concise scientific figure title.
        question (str): Evidence question immediately beneath the title.
        rows (int): Positive subplot row count.
        columns (int): Positive subplot column count.

    Returns:
        tuple[Figure, list[Axes]]: Owned Agg figure and row-major styled axes.
    """
    configure_plot_cache(Path.cwd() / ".cache/matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    palette = theme()
    result = Figure(figsize=(10 if columns == 1 else 13, 3.2 * rows + 2), facecolor=palette.background)
    FigureCanvasAgg(result)
    result.suptitle(title, y=0.975, fontsize=16, color=palette.foreground)
    result.text(0.5, 0.925, question, ha="center", fontsize=10, color=palette.foreground)
    axes = [result.add_subplot(rows, columns, index + 1) for index in range(rows * columns)]
    result.subplots_adjust(top=0.85, bottom=0.13, left=0.1, right=0.97, hspace=0.5, wspace=0.28)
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
