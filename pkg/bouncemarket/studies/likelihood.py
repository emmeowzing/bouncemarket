"""
Estimate independent-run endpoint likelihoods at observable board positions before market close.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np

from bouncemarket.physics.server.prior import LaunchPrior
from bouncemarket.physics.server.records import SOURCE_REVISION, ServerParameters
from bouncemarket.physics.server.solver import simulate_server
from bouncemarket.visualization.mesh import _board
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from bouncemarket.game.board import Board

__all__ = ["render_likelihood_study"]

_LOGGER = logging.getLogger(__name__)
_DEFAULT_PARAMETERS = ServerParameters()


def render_likelihood_study(
    board: Board,
    output: Path,
    *,
    runs: int = 1000,
    seed: int = 7,
    sample_hz: int = 240,
    columns: int = 64,
    rows: int = 96,
    minimum_visits: int = 5,
    parameters: ServerParameters = _DEFAULT_PARAMETERS,
) -> dict[str, object]:
    """
    Simulate independent launches and count each run once per visited pre-close cell.

    Args:
        board (Board): Explicit observed geometry; no live motion or outcomes enter these simulations.
        output (Path): New named study with direct plots and nested numerical evidence.
        runs (int): Independent launches, two through ten thousand.
        seed (int): Base seed for stable per-run random substreams.
        sample_hz (int): Synthetic retained cadence, 60, 120 or native 240 Hz.
        columns (int): Board grid width, eight through 256 cells.
        rows (int): Board grid height, eight through 256 cells.
        minimum_visits (int): Minimum independent support for conditional endpoint colors.
        parameters (ServerParameters): Explicit fixed-solver gravity and restitution assumptions.

    Returns:
        dict[str, object]: Per-run visits, endpoint histograms, support counts and artifact/source bindings.

    Raises:
        ValueError: If budgets, support threshold or output ownership are invalid.
    """
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    if (
        not 2 <= runs <= 10000
        or not 0 <= seed < 2**32
        or sample_hz not in {60, 120, 240}
        or not 8 <= columns <= 256
        or not 8 <= rows <= 256
        or not 1 <= minimum_visits <= runs
        or output.exists()
        and any(output.iterdir())
    ):
        raise ValueError("Use bounded independent runs, grid/support settings and an empty likelihood-study directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "data").mkdir()
    visits = np.zeros((rows, columns), dtype=np.int64)
    right = np.zeros_like(visits)
    endpoints = np.zeros((rows, columns, 40), dtype=np.int64)
    endpoint_sum = np.zeros((rows, columns), dtype=np.float64)
    prior = LaunchPrior(board.width)
    records = []
    unresolved = 0
    _LOGGER.info("Starting %d independent synthetic drops at %d Hz; counting runs rather than frames", runs, sample_hz)
    for index in range(runs):
        random = np.random.default_rng(np.random.SeedSequence([seed, index]))
        start = prior.start(int(random.integers(0, 2**53)))
        trace = simulate_server(board, start, parameters, frames=10000, sample_hz=sample_hz)
        cells: set[tuple[int, int]] = set()
        if trace.landed and trace.close_frame is not None and trace.floor_x is not None:
            for state in trace.states[: trace.close_frame]:
                column = min(columns - 1, max(0, int(state.x / board.width * columns)))
                row = min(rows - 1, max(0, int(state.y / board.height * rows)))
                cells.add((row, column))
            endpoint_bin = min(39, max(0, int(trace.floor_x / board.width * 40)))
            for row, column in cells:
                visits[row, column] += 1
                right[row, column] += int(trace.outcome == "right")
                endpoint_sum[row, column] += trace.floor_x
                endpoints[row, column, endpoint_bin] += 1
        else:
            unresolved += 1
        records.append(
            {
                "run": index,
                "start_x": start,
                "endpoint_x": trace.floor_x,
                "outcome": trace.outcome,
                "close_seconds": trace.close_frame / sample_hz if trace.close_frame is not None else None,
                "visited_cells": [row * columns + column for row, column in sorted(cells)],
                "retained_states": len(trace.states),
                "landed": trace.landed,
            }
        )
        if (index + 1) % 100 == 0:
            _LOGGER.info("Completed %d of %d independent endpoint simulations", index + 1, runs)

    # Keep sparse support separate from probability. Unvisited cells are evidence gaps, not impossible states.
    probability = np.divide(right, visits, out=np.zeros_like(endpoint_sum), where=visits > 0)
    mean_endpoint = np.divide(endpoint_sum, visits, out=np.zeros_like(endpoint_sum), where=visits > 0)
    palette = theme()
    density_map = LinearSegmentedColormap.from_list(
        "visit_density", [palette.colors[2], palette.colors[1], palette.colors[0], "#7D2100"]
    ).with_extremes(bad="white")
    side_map = LinearSegmentedColormap.from_list("endpoint_side", ["#2F6B2E", "#E8DBAC", palette.colors[0]]).with_extremes(bad="white")
    artifacts = {}
    fields = (
        (
            "visit-likelihood.png",
            "Independent-run visit likelihood",
            "Which observable pre-close positions are common, rare or unvisited?",
            np.where(visits > 0, visits / runs, np.nan),
            density_map,
            LogNorm(vmin=1 / runs, vmax=1),
            "Fraction of all launched runs visiting cell, log scale",
        ),
        (
            "right-endpoint-likelihood.png",
            "Endpoint likelihood at the call position",
            "How often did a right endpoint follow a pre-close visit to this cell?",
            np.where(visits >= minimum_visits, probability, np.nan),
            side_map,
            None,
            "P(right endpoint | cell visit)",
        ),
        (
            "mean-endpoint.png",
            "Mean endpoint from each call position",
            "Where did independent runs land after visiting this cell before close?",
            np.where(visits >= minimum_visits, mean_endpoint, np.nan),
            side_map,
            None,
            "Mean terminal center x (pixels)",
        ),
    )
    for filename, title, question, values, colors, normalizer, label in fields:
        figure, (axis,) = create_figure(title, question, footer_lines=2)
        figure.subplots_adjust(right=0.77)
        _board(axis, board)
        image = axis.imshow(
            values,
            extent=(0, board.width, board.height, 0),
            cmap=colors,
            norm=normalizer,
            vmin=None if normalizer is not None else 0,
            vmax=None if normalizer is not None else (1 if filename.startswith("right") else board.width),
            interpolation="nearest",
            zorder=0,
        )
        figure.colorbar(image, ax=axis, label=label, fraction=0.04, pad=0.08)
        figure.text(
            0.5,
            0.2 / figure.get_figheight(),
            f"{runs} independent launches; {sample_hz} Hz synthetic states; each run counts once per cell.\n"
            f"Conditional colors require {minimum_visits} visits. White gaps are unobserved or below support, not proof of impossibility.",
            ha="center",
            va="bottom",
            fontsize=8,
            color=palette.foreground,
        )
        artifacts["../" + filename] = save_figure(figure, output / filename)
    report: dict[str, object] = {
        "runs": runs,
        "unresolved_runs": unresolved,
        "seed": seed,
        "sample_hz": sample_hz,
        "physics_hz": 240,
        "columns": columns,
        "rows": rows,
        "minimum_visits": minimum_visits,
        "board": cattrs.unstructure(board),
        "parameters": cattrs.unstructure(parameters),
        "source_revision": SOURCE_REVISION,
        "visiting_runs": visits.tolist(),
        "right_endpoint_runs": right.tolist(),
        "endpoint_histogram": endpoints.tolist(),
        "endpoint_bin_edges": np.linspace(0, board.width, 41).tolist(),
        "run_records": records,
        "artifacts": artifacts,
        "source_sha256": source_digests(("studies/likelihood.py", "physics/server/solver.py", "visualization/style.py")),
        "scope": "Independent synthetic launch prior; complete known endpoints; positions strictly before modeled betting close. "
        "Counts do not use live outcomes, repeated frames as independent trials, or final outcome to admit a call position. "
        "Conditional probabilities describe runs visiting a cell. Live calibration, time, velocity and quote cost remain separate inputs.",
    }
    with (output / "data/likelihood.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False)
        stream.write("\n")
    _LOGGER.info("Saved endpoint likelihood study: %d runs, %d unresolved", runs, unresolved)
    return report
