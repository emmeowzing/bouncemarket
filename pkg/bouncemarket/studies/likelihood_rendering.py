"""
Render centered endpoint maps and independent-run uncertainty from retained simulation records without rerunning physics.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
from attrs import fields, frozen

from bouncemarket.game.board import Board
from bouncemarket.studies.uncertainty import binomial_interval, mean_interval
from bouncemarket.trajectories.serialization import record_converter
from bouncemarket.visualization.board import draw_board
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from matplotlib.colors import Colormap, Normalize
    from numpy.typing import NDArray

__all__ = ["EndpointRun", "EndpointEvidence", "render_endpoint_evidence", "replay_likelihood_study"]

_LOGGER = logging.getLogger(__name__)


@frozen
class EndpointRun:
    """
    Retain one independent launch's final outcome and unique pre-close cell visits.

    Attributes:
        run (int): Stable zero-based simulation identity.
        start_x (float): Original launch coordinate in pixels.
        endpoint_x (float | None): Final horizontal center; None when unresolved.
        outcome (str | None): Published-solver outcome, or None when unresolved.
        close_seconds (float | None): Modeled close time, or None when unavailable.
        visited_cells (tuple[int, ...]): Unique row-major cells observed before modeled close.
        retained_states (int): Original synthetic-state count.
        landed (bool): Original terminal-completion evidence.
    """

    run: int
    start_x: float
    endpoint_x: float | None
    outcome: str | None
    close_seconds: float | None
    visited_cells: tuple[int, ...]
    retained_states: int
    landed: bool


@frozen
class EndpointEvidence:
    """
    Bind map geometry, independent simulation records and original support thresholds.

    Attributes:
        runs (int): Total independent launches, including unresolved runs.
        seed (int): Original simulation seed, reused as the explicit bootstrap seed.
        sample_hz (int): Original synthetic-state cadence.
        columns (int): Original horizontal grid-cell count.
        rows (int): Original vertical grid-cell count.
        minimum_visits (int): Original support threshold for conditional map colors.
        board (Board): Original simulation geometry.
        visiting_runs (tuple[tuple[int, ...], ...]): Original independent support counts, checked against raw run ownership.
        right_endpoint_runs (tuple[tuple[int, ...], ...]): Original right-outcome support counts.
        run_records (tuple[EndpointRun, ...]): Complete retained launch outcomes and unique visited cells.
    """

    runs: int
    seed: int
    sample_hz: int
    columns: int
    rows: int
    minimum_visits: int
    board: Board
    visiting_runs: tuple[tuple[int, ...], ...]
    right_endpoint_runs: tuple[tuple[int, ...], ...]
    run_records: tuple[EndpointRun, ...]

    def __attrs_post_init__(self) -> None:
        """
        Reject inconsistent support or repeated launch/cell ownership before estimating any interval.

        Returns:
            None: Validates a bounded independent-run inventory.

        Raises:
            ValueError: If settings, run identities, endpoints or unique cell ownership are invalid.
        """
        if (
            not 2 <= self.runs <= 10000
            or not 0 <= self.seed < 2**32
            or self.sample_hz not in {60, 120, 240}
            or not 8 <= self.columns <= 256
            or not 8 <= self.rows <= 256
            or not 1 <= self.minimum_visits <= self.runs
            or len(self.run_records) != self.runs
            or tuple(item.run for item in self.run_records) != tuple(range(self.runs))
            or any(
                len(grid) != self.rows or any(len(row) != self.columns for row in grid)
                for grid in (self.visiting_runs, self.right_endpoint_runs)
            )
            or any(
                len(set(item.visited_cells)) != len(item.visited_cells)
                or any(not 0 <= cell < self.rows * self.columns for cell in item.visited_cells)
                or item.endpoint_x is not None
                and (not math.isfinite(item.endpoint_x) or not 0 <= item.endpoint_x <= self.board.width)
                or item.visited_cells
                and (not item.landed or item.endpoint_x is None or item.close_seconds is None or item.outcome not in {"left", "right"})
                for item in self.run_records
            )
        ):
            raise ValueError("Endpoint maps require bounded settings and one unique pre-close visit per independent run/cell")


def _maps(evidence: EndpointEvidence, *, bootstrap_samples: int) -> tuple[tuple[NDArray[np.float64], ...], dict[str, object]]:
    """
    Derive original point maps and separate sampling-width maps from exact retained per-run endpoints.

    Args:
        evidence (EndpointEvidence): Validated original independent launches.
        bootstrap_samples (int): Explicit independent-run resampling count.

    Returns:
        tuple[tuple[NDArray[np.float64], ...], dict[str, object]]: Three point fields, three interval-width fields and retained endpoints.

    Raises:
        ValueError: If retained aggregate support differs from unique run/cell ownership.
    """
    shape = (evidence.rows, evidence.columns)
    visits = np.zeros(shape, dtype=np.int64)
    right = np.zeros(shape, dtype=np.int64)
    total = np.zeros(shape, dtype=np.float64)
    endpoints: dict[int, list[float]] = {}
    for record in evidence.run_records:
        if record.endpoint_x is not None:
            for cell in record.visited_cells:
                row, column = divmod(cell, evidence.columns)
                visits[row, column] += 1
                right[row, column] += int(record.outcome == "right")
                total[row, column] += record.endpoint_x
                endpoints.setdefault(cell, []).append(record.endpoint_x)
    if not np.array_equal(visits, evidence.visiting_runs) or not np.array_equal(right, evidence.right_endpoint_runs):
        raise ValueError("Saved endpoint support counts disagree with retained independent-run cell ownership")
    frequency = np.where(visits > 0, visits / evidence.runs, np.nan)
    probability = np.divide(right, visits, out=np.full(shape, np.nan), where=visits >= evidence.minimum_visits)
    mean = np.divide(total, visits, out=np.full(shape, np.nan), where=visits >= evidence.minimum_visits)
    widths = tuple(np.full(shape, np.nan) for _ in range(3))
    zero_visit = binomial_interval(0, evidence.runs)
    if zero_visit.lower is not None and zero_visit.upper is not None:
        widths[0][:] = zero_visit.upper - zero_visit.lower
    intervals: dict[str, object] = {}

    # Every interval resamples independent launches. Adjacent cells share runs, so these are pointwise rather than simultaneous bands.
    for cell, values in sorted(endpoints.items()):
        row, column = divmod(cell, evidence.columns)
        visit_interval = binomial_interval(len(values), evidence.runs)
        right_interval = binomial_interval(int(right[row, column]), len(values))
        mean_bounds = mean_interval(tuple(values), seed=(evidence.seed + cell) % 2**32, samples=bootstrap_samples)
        for index, interval in enumerate((visit_interval, right_interval, mean_bounds)):
            if interval.lower is not None and interval.upper is not None and (index == 0 or len(values) >= evidence.minimum_visits):
                widths[index][row, column] = interval.upper - interval.lower
        intervals[str(cell)] = {
            "visits": cattrs.unstructure(visit_interval),
            "right_fraction": cattrs.unstructure(right_interval),
            "mean_endpoint": cattrs.unstructure(mean_bounds),
        }
    return (
        (frequency, probability, mean, *widths),
        {
            "pointwise_confidence": 0.95,
            "bootstrap_samples": bootstrap_samples,
            "seed": evidence.seed,
            "cells": intervals,
            "unvisited_cell_visit_interval": cattrs.unstructure(zero_visit),
            "scope": "Visit and conditional-right frequencies use exact binomial intervals. Mean endpoint uses an independent-run "
            "percentile bootstrap. These are sampling intervals under the fixed synthetic launch prior and solver; model error, "
            "live calibration and simultaneous coverage across cells are not estimated. White conditional cells lack the original "
            "minimum support. These synthetic maps do not condition on a rounded live-state observation; live measurement-rounding "
            "sensitivity is not estimated here.",
        },
    )


def _map_figure(
    evidence: EndpointEvidence,
    values: tuple[NDArray[np.float64], ...],
    labels: tuple[str, ...],
    titles: tuple[str, ...],
    colors: tuple[Colormap, ...],
    normalizers: tuple[Normalize | None, ...],
    limits: tuple[float, ...],
    path: Path,
) -> str:
    """
    Center equal-aspect boards in explicit slots with independent horizontal colorbars.

    Args:
        evidence (EndpointEvidence): Original geometry and support caption.
        values (tuple[NDArray[np.float64], ...]): One, three or six map fields in row-major order.
        labels (tuple[str, ...]): Matching color-scale labels and units.
        titles (tuple[str, ...]): Matching concise panel titles.
        colors (tuple[Colormap, ...]): Matching reviewed or statistically sequential color maps.
        normalizers (tuple[Normalize | None, ...]): Explicit logarithmic or default linear scales.
        limits (tuple[float, ...]): Linear upper limits, unused for explicit normalizers.
        path (Path): Exclusive PNG destination.

    Returns:
        str: Exact published image digest.

    Raises:
        ValueError: If an equal-aspect board is not centered in its declared column.
    """
    columns = 1 if len(values) == 1 else 3
    rows = 2 if len(values) == 6 else 1
    figure, axes = create_figure(
        "Pre-close positions and simulated outcomes",
        "How do visit frequency, right-side outcomes and mean landing position compare, and how uncertain are they?",
        rows=rows,
        columns=columns,
        footer_lines=2,
    )
    figure.set_size_inches(7 if columns == 1 else 13.5, 8.5 if rows == 1 else 14)
    palette = theme()
    for index, (axis, field, label, title, cmap, normalizer, maximum) in enumerate(
        zip(axes, values, labels, titles, colors, normalizers, limits, strict=True)
    ):
        column, row = index % columns, index // columns
        center = 0.5 if columns == 1 else 0.18 + 0.32 * column
        bottom = 0.23 if rows == 1 else 0.575 - 0.445 * row
        width, height = (0.68, 0.59) if columns == 1 else (0.26, 0.59 if rows == 1 else 0.32)
        axis.set_position((center - width / 2, bottom, width, height))
        axis.set_anchor("C")
        draw_board(axis, evidence.board)
        image = axis.imshow(
            field,
            extent=(0, evidence.board.width, evidence.board.height, 0),
            cmap=cmap,
            norm=normalizer,
            vmin=None if normalizer is not None else 0,
            vmax=None if normalizer is not None else maximum,
            interpolation="nearest",
            zorder=0,
        )
        axis.set_title(title, fontsize=10, pad=10)
        axis.apply_aspect()
        box = axis.get_position()
        colorbar = figure.add_axes((box.x0, bottom - (0.075 if rows == 1 else 0.055), box.width, 0.012))
        figure.colorbar(image, cax=colorbar, orientation="horizontal", label=label)
        colorbar.tick_params(labelsize=8)
        colorbar.xaxis.label.set_fontsize(8)
        if not math.isclose((box.x0 + box.x1) / 2, center, abs_tol=1e-8):
            raise ValueError("Endpoint panel is not centered in its declared column")
    figure.text(
        0.5,
        0.012,
        f"{evidence.runs} independent launches; {evidence.sample_hz} Hz synthetic states; each run counts once per cell.\n"
        f"Conditional maps require {evidence.minimum_visits} visits. Bounds are pointwise sampling intervals, not live-model guarantees.",
        ha="center",
        va="bottom",
        fontsize=8,
        color=palette.foreground,
    )
    return save_figure(figure, path)


def render_endpoint_evidence(evidence: EndpointEvidence, output: Path, *, bootstrap_samples: int = 1000) -> dict[str, object]:
    """
    Render centered original maps and one complete six-panel point/uncertainty matrix from stored numerical evidence.

    Args:
        evidence (EndpointEvidence): Original independent simulation records and geometry.
        output (Path): New output directory; existing figure names are never overwritten.
        bootstrap_samples (int): Fixed independent-run bootstrap replicate count.

    Returns:
        dict[str, object]: Artifact digests and numerical uncertainty evidence for the source report.
    """
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    fields, uncertainty = _maps(evidence, bootstrap_samples=bootstrap_samples)
    palette = theme()
    density: Colormap = LinearSegmentedColormap.from_list(
        "visit_density", [palette.colors[2], palette.colors[1], palette.colors[0], "#7D2100"]
    )
    side: Colormap = LinearSegmentedColormap.from_list("endpoint_side", ["#2F6B2E", "#E8DBAC", palette.colors[0]])
    sequential: Colormap = LinearSegmentedColormap.from_list("sampling_width", ["#F7F4EC", palette.colors[1], palette.colors[0]])
    density, side, sequential = (item.with_extremes(bad="white") for item in (density, side, sequential))
    labels = (
        "Visit fraction (log scale)",
        "P(right endpoint | cell visit)",
        "Mean terminal x (pixels)",
        "95% interval width: visit fraction",
        "95% interval width: right fraction",
        "95% interval width: mean x (pixels)",
    )
    titles = (
        "Visit frequency",
        "Right-endpoint likelihood",
        "Mean endpoint",
        "Visit uncertainty",
        "Outcome uncertainty",
        "Mean-endpoint uncertainty",
    )
    colors = (density, side, side, sequential, sequential, sequential)
    normalizers = (LogNorm(vmin=1 / evidence.runs, vmax=1), None, None, None, None, None)
    width_limits = tuple(float(np.nanmax(field)) if bool(np.isfinite(field).any()) else 1.0 for field in fields[3:])
    limits = (1.0, 1.0, evidence.board.width, *(max(value, 1e-12) for value in width_limits))
    artifacts = {}
    for index, name in enumerate(("visit-likelihood.png", "right-endpoint-likelihood.png", "mean-endpoint.png")):
        artifacts["../" + name] = _map_figure(
            evidence,
            (fields[index],),
            (labels[index],),
            (titles[index],),
            (colors[index],),
            (normalizers[index],),
            (limits[index],),
            output / name,
        )
    artifacts["../endpoint-summary.png"] = _map_figure(
        evidence, fields, labels, titles, colors, normalizers, limits, output / "endpoint-summary.png"
    )
    _LOGGER.info("Rendered three centered endpoint maps and a six-panel outcome/uncertainty matrix from retained launches")
    return {"artifacts": artifacts, "uncertainty": uncertainty}


def replay_likelihood_study(path: Path, output: Path, *, bootstrap_samples: int = 1000) -> dict[str, object]:
    """
    Restyle a bounded existing endpoint study without acquiring data or executing the physical solver.

    Args:
        path (Path): Original retained likelihood.json report.
        output (Path): New empty output directory for maps and its updated report.
        bootstrap_samples (int): Explicit independent-run bootstrap replicate count.

    Returns:
        dict[str, object]: Original scientific records with new source-bound presentation and interval evidence.

    Raises:
        ValueError: If report ownership, size, shape, support counts or output state is invalid.
    """
    if path.is_symlink() or output.exists() and any(output.iterdir()):
        raise ValueError("Use a regular endpoint report and a new empty presentation directory")
    with path.open("rb") as stream:
        data = stream.read(64 * 1024 * 1024 + 1)
    if len(data) > 64 * 1024 * 1024:
        raise ValueError("Retained endpoint report exceeds 64 MiB")
    try:
        payload: dict[str, object] = json.loads(data)
        if not isinstance(payload, dict):
            raise ValueError("Endpoint report must be an object")
        evidence = record_converter().structure({item.name: payload[item.name] for item in fields(EndpointEvidence)}, EndpointEvidence)
    except (ValueError, TypeError, KeyError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid retained endpoint evidence; preserve original settings, unique runs and support counts") from error
    output.mkdir(parents=True, exist_ok=True)
    rendered = render_endpoint_evidence(evidence, output, bootstrap_samples=bootstrap_samples)
    payload.update(rendered)
    from bouncemarket.visualization.provenance import source_digests

    payload["presentation_source_sha256"] = source_digests(
        ("studies/likelihood_rendering.py", "studies/uncertainty.py", "visualization/style.py")
    )
    (output / "data").mkdir(exist_ok=True)
    with (output / "data/likelihood.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False)
        stream.write("\n")
    return payload
