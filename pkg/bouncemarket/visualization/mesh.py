"""
Animate conservative launch-mesh refinement and sampled spatial probability on a white board.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
from attrs import evolve, frozen

from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.physics.server.endpoints import EndpointForecast, current_state_endpoints, sample_launch_paths
from bouncemarket.physics.server.mesh import AdaptiveStartMesh
from bouncemarket.physics.server.mesh_records import MeshCellView, MeshConfig, MeshForecast, MeshParticlePath
from bouncemarket.physics.server.records import SOURCE_REVISION, ServerParameters
from bouncemarket.visualization.board import draw_board as _board
from bouncemarket.visualization.gif import TimedGifWriter
from bouncemarket.visualization.mesh_dashboard import (
    draw_decision,
    draw_endpoint_comparison,
    draw_endpoint_distribution,
    draw_landing_distribution,
    draw_mesh_cells,
    draw_motion_vectors,
    draw_probability_history,
    draw_sample_support,
    motion_frames,
)
from bouncemarket.visualization.mesh_history import launch_history_forecasts
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, theme

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bouncemarket.game.board import Board
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["SpatialCell", "spatial_cells", "probability_field", "render_mesh_animations"]

_LOGGER = logging.getLogger(__name__)
_DEFAULT_PARAMETERS = ServerParameters()


@frozen
class _AnimationInputs:
    """
    Freeze sampled computation separately from color, layout and raster encoding.

    Attributes:
        round_id (str): Exact recorded round identity.
        motion_sha256 (str): Numeric-normalized geometry and motion binding.
        source_revision (str): Published solver revision used by the numerical model.
        parameters (ServerParameters): Original fixed physical assumptions.
        config (MeshConfig): Executed refinement and hypothesis budgets.
        resolution (int): Requested numerical resolution multiplier.
        speed (float): Original physical-time playback multiplier.
        animation_fps (int): Requested display cadence.
        selected (tuple[int, ...]): Actual display cutoffs.
        durations (tuple[int, ...]): Encoded ten-millisecond frame durations.
        paths (tuple[MeshParticlePath, ...]): Frozen launch-conditioned spatial quadrature.
        measurements (tuple[tuple[MeshForecast, tuple[MeshCellView, ...]], ...]): Successive causal mesh snapshots.
        endpoints (tuple[EndpointForecast, ...]): Independent current-state endpoint simulations at the same causal cutoffs.
        launch_samples (int): Explicit finer frozen launch-grid count; zero identifies legacy adaptive launch samples.
    """

    round_id: str
    motion_sha256: str
    source_revision: str
    parameters: ServerParameters
    config: MeshConfig
    resolution: int
    speed: float
    animation_fps: int
    selected: tuple[int, ...]
    durations: tuple[int, ...]
    paths: tuple[MeshParticlePath, ...]
    measurements: tuple[tuple[MeshForecast, tuple[MeshCellView, ...]], ...]
    endpoints: tuple[EndpointForecast, ...] = ()
    launch_samples: int = 0


def _replay_inputs(path: Path, trajectory: Trajectory) -> _AnimationInputs:
    """
    Load bounded saved computation and validate its round and display ownership.

    Args:
        path (Path): Existing non-executable numerical snapshot.
        trajectory (Trajectory): Original stored motion required for exact binding.

    Returns:
        _AnimationInputs: Frozen computations without running a solver or updating the mesh.

    Raises:
        ValueError: If the snapshot is oversized, changed, unsupported or structurally inconsistent.
    """
    with path.open("rb") as stream:
        data = stream.read(64 * 1024 * 1024 + 1)
    if len(data) > 64 * 1024 * 1024:
        raise ValueError("Saved mesh inputs exceed 64 MiB")
    saved = cattrs.structure(json.loads(data), _AnimationInputs)
    if (
        saved.round_id != trajectory.round_id
        or saved.motion_sha256 != motion_fingerprint(trajectory)
        or saved.source_revision != SOURCE_REVISION
        or not 1 <= saved.resolution <= 16
        or not 0.05 <= saved.speed <= 10
        or not 1 <= saved.animation_fps <= 30
        or not 2 <= len(saved.selected) <= 480
        or saved.selected != tuple(sorted(set(saved.selected)))
        or saved.selected[0] < 2
        or saved.selected[-1] >= len(trajectory.samples)
        or len(saved.durations) != len(saved.selected)
        or len(saved.measurements) != len(saved.selected)
        or any(value < 10 or value % 10 for value in saved.durations)
        or any(item[0].frame != frame for item, frame in zip(saved.measurements, saved.selected, strict=True))
        or len(saved.paths) > max(saved.config.max_points, saved.launch_samples)
        or saved.launch_samples != 0
        and not 16 <= saved.launch_samples <= 4096
        or saved.endpoints
        and (
            len(saved.endpoints) != len(saved.selected)
            or any(item.frame != frame for item, frame in zip(saved.endpoints, saved.selected, strict=True))
        )
        or any(not math.isfinite(item.weight) or item.weight < 0 or not item.positions for item in saved.paths)
        or saved.paths
        and not math.isclose(math.fsum(item.weight for item in saved.paths), 1, abs_tol=1e-10)
    ):
        raise ValueError("Saved mesh inputs do not match this round, source or bounded display contract")
    return saved


def probability_field(
    points: tuple[tuple[float, float], ...], weights: tuple[float, ...], board: Board, *, resolution: float = 10, bandwidth: float = 8.0
) -> NDArray[np.float64]:
    """
    Calculate a normalized kernel-smoothed sampled density on the actual configured grid.

    Args:
        points (tuple[tuple[float, float], ...]): Sampled ball centers in pixels.
        weights (tuple[float, ...]): Matching nonnegative quadrature weights.
        board (Board): Explicit wall, floor, divider and pin exclusions.
        resolution (float): Effective multiplier of the 24 by 32 computational grid, one through thirty-two.
        bandwidth (float): Gaussian display bandwidth in physical pixels, greater than zero through fifty.

    Returns:
        NDArray[np.float64]: Row-major probability density in inverse square pixels; zero when no matching samples exist.

    Raises:
        ValueError: If resolution, bandwidth or sampled mass is invalid.
    """
    from scipy.ndimage import gaussian_filter

    if not math.isfinite(resolution) or not 1 <= resolution <= 32 or not math.isfinite(bandwidth) or not 0 < bandwidth <= 50:
        raise ValueError("Use 1-16x grid resolution and a finite positive bandwidth up to fifty pixels")
    spatial_cells(points, weights, board.width, board.height, max_depth=1)
    columns, rows = math.ceil(24 * resolution), math.ceil(32 * resolution)
    if not points:
        return np.zeros((rows, columns), dtype=np.float64)
    xs, ys = zip(*points, strict=True)
    mass, _, _ = np.histogram2d(xs, ys, bins=(columns, rows), range=((0, board.width), (0, board.height)), weights=weights)
    dx, dy = board.width / columns, board.height / rows
    field = gaussian_filter(mass.T, sigma=(bandwidth / dy, bandwidth / dx), mode="constant")
    x, y = np.meshgrid((np.arange(columns) + 0.5) * dx, (np.arange(rows) + 0.5) * dy)
    length = math.sqrt(board.height**2 + board.wall_slant**2)
    valid = (
        ((x * board.height - y * board.wall_slant) / length >= board.ball_r)
        & (((board.width - x) * board.height - y * board.wall_slant) / length >= board.ball_r)
        & (y <= board.height - board.ball_r)
        & ((y <= board.last_row_y) | (np.abs(x - board.width / 2) >= board.ball_r))
    )
    for pin_x, pin_y in board.pins:
        valid &= (x - pin_x) ** 2 + (y - pin_y) ** 2 >= (board.ball_r + board.pin_r) ** 2
    field = np.where(valid, field, 0.0)
    total = float(field.sum()) * dx * dy
    if total <= 0:
        raise ValueError("No sampled kernel mass remains inside the supported ball-center geometry")
    return np.asarray(field / total, dtype=np.float64)


@frozen
class SpatialCell:
    """
    Carry one display quadtree cell without claiming a rigorous posterior enclosure.

    Attributes:
        x (float): Left coordinate in pixels.
        y (float): Top coordinate in pixels.
        width (float): Horizontal extent in pixels.
        height (float): Vertical extent in pixels.
        mass (float): Sum of sampled trajectory quadrature weights in this cell.
        depth (int): Display subdivision depth.
    """

    x: float
    y: float
    width: float
    height: float
    mass: float
    depth: int


def spatial_cells(
    points: tuple[tuple[float, float], ...], weights: tuple[float, ...], width: float, height: float, *, max_depth: int = 6
) -> tuple[SpatialCell, ...]:
    """
    Partition a board adaptively while assigning each sampled weight exactly once.

    Args:
        points (tuple[tuple[float, float], ...]): In-board sampled center positions.
        weights (tuple[float, ...]): Matching nonnegative finite quadrature weights.
        width (float): Positive board width.
        height (float): Positive board height.
        max_depth (int): Bounded display refinement depth, one through twelve.

    Returns:
        tuple[SpatialCell, ...]: Disjoint leaves covering the board, including empty cells.

    Raises:
        ValueError: If geometry, weights, positions or depth are invalid.
    """
    if (
        not 1 <= max_depth <= 12
        or not math.isfinite(width)
        or not math.isfinite(height)
        or min(width, height) <= 0
        or len(points) != len(weights)
        or any(not math.isfinite(weight) or weight < 0 for weight in weights)
        or any(not math.isfinite(x) or not math.isfinite(y) or not 0 <= x <= width or not 0 <= y <= height for x, y in points)
    ):
        raise ValueError("Use matching finite in-board points and nonnegative weights with bounded positive geometry")
    pending = [(0.0, 0.0, width, height, tuple(range(len(points))), 0)]
    result = []
    while pending:
        x, y, w, h, indices, depth = pending.pop()
        if len(indices) <= 3 or depth >= max_depth:
            result.append(SpatialCell(x, y, w, h, math.fsum(weights[index] for index in indices), depth))
            continue
        # Half-open quadrant ownership, with the outermost board edges admitted, prevents duplicate mass.
        for vertical in (0, 1):
            for horizontal in (0, 1):
                selected = tuple(
                    index
                    for index in indices
                    if int(points[index][0] >= x + w / 2) == horizontal and int(points[index][1] >= y + h / 2) == vertical
                )
                pending.append((x + horizontal * w / 2, y + vertical * h / 2, w / 2, h / 2, selected, depth + 1))
    return tuple(result)


def _positions(paths: tuple[MeshParticlePath, ...], frame: int, board: Board) -> tuple[tuple[float, float], ...]:
    """
    Advance frozen paths without admitting new observations to their launch-conditioned weights.

    Args:
        paths (tuple[MeshParticlePath, ...]): Fixed matching-probe ensemble.
        frame (int): Absolute simulation frame to display.
        board (Board): Terminal floor and supported display bounds.

    Returns:
        tuple[tuple[float, float], ...]: One position per path, retaining landed mass at the floor.
    """
    result = []
    for path in paths:
        if frame < len(path.positions):
            point = path.positions[frame]
        elif path.floor_x is not None:
            point = (path.floor_x, board.height - board.ball_r)
        else:
            point = path.positions[-1]
        result.append((min(board.width, max(0.0, point[0])), min(board.height, max(0.0, point[1]))))
    return tuple(result)


def render_mesh_animations(
    trajectory: Trajectory,
    output: Path,
    *,
    parameters: ServerParameters = _DEFAULT_PARAMETERS,
    every: int = 3,
    animation_fps: int = 20,
    max_frames: int = 160,
    points: int = 128,
    resolution: int = 10,
    speed: float = 1.0,
    bandwidth: float = 8.0,
    name: str = "mesh",
    density_decades: float = 5.0,
    replay: Path | None = None,
    launch_samples: int | None = None,
    endpoint_samples: int = 16,
) -> dict[str, object]:
    """
    Save flat GIFs for observed-prefix refinement and a separate sampled forward distribution.

    Args:
        trajectory (Trajectory): Stored contiguous 60 Hz motion; later truth never conditions the frozen forward ensemble.
        output (Path): Flat destination for new GIFs and their JSON receipt.
        parameters (ServerParameters): Explicit fixed-solver assumptions.
        every (int): Observed/simulated frame spacing before the bounded display selection.
        animation_fps (int): GIF playback frames per second, one through thirty.
        max_frames (int): Maximum display frames per animation, two through 240.
        points (int): Maximum sampled trajectories per mesh, sixteen through 1024.
        resolution (int): One-to-sixteen multiplier for hypothesis budgets and each spatial-grid axis.
        speed (float): Positive playback multiplier relative to physical motion time, 0.05 through ten.
        bandwidth (float): Gaussian probability-field display bandwidth in pixels.
        name (str): Safe filename prefix distinguishing independent examples.
        density_decades (float): Logarithmic density range below the global peak, one through twelve decades.
        replay (Path | None): Optional frozen numerical inputs; preserves original sampling and timing without recomputation.
        launch_samples (int | None): Finer independent launch quadrature, 16-4096; None derives at most 2048 from numerical resolution.
        endpoint_samples (int): Four through 64 independent current-state endpoint simulations at every displayed cutoff.

    Returns:
        dict[str, object]: Frame selections, conditional assumptions, sampled mass, cell evidence and GIF digests.

    Raises:
        ValueError: If motion, work budgets, prefix ownership or output names are invalid.
    """
    import re

    # Native-rate synthetic records retain all physics steps; the source-matched prefix mesh still observes 60 Hz.
    source_fps = trajectory.fps
    if trajectory.source == "synthetic" and source_fps in {120, 240}:
        from bouncemarket.trajectories.records import Sample

        stride = int(source_fps // 60)
        trajectory = evolve(
            trajectory,
            samples=tuple(Sample(index, item.x, item.y) for index, item in enumerate(trajectory.samples[::stride])),
            fps=60,
            complete=False,
            result_added=False,
            outcome=None,
            incomplete_reason="60 Hz projection of native synthetic evidence",
        )
    if (
        trajectory.fps != 60
        or len(trajectory.samples) < 3
        or [sample.frame for sample in trajectory.samples] != list(range(len(trajectory.samples)))
        or every < 1
        or not 1 <= animation_fps <= 30
        or not 2 <= max_frames <= 240
        or not 16 <= points <= 1024
        or not 1 <= resolution <= 16
        or not math.isfinite(speed)
        or not 0.05 <= speed <= 10
        or not math.isfinite(bandwidth)
        or not 0 < bandwidth <= 50
        or not math.isfinite(density_decades)
        or not 1 <= density_decades <= 12
        or launch_samples is not None
        and (type(launch_samples) is not int or not 16 <= launch_samples <= 4096)
        or type(endpoint_samples) is not int
        or not 4 <= endpoint_samples <= 64
        or name != ""
        and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name)
    ):
        raise ValueError("Use contiguous 60 Hz launch motion, bounded animation settings and a safe filename prefix")
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{name}-" if name else ""
    (output / "data").mkdir(exist_ok=True)
    targets = [output / f"{stem}{suffix}" for suffix in ("adaptive-mesh.gif", "board-probability.gif")]
    targets.append(output / "data" / f"{stem}mesh.json")
    inputs_path = output / "data" / f"{stem}mesh-inputs.json"
    if any(path.exists() for path in (*targets, inputs_path)):
        raise ValueError("Choose unused mesh animation filenames")
    detail = max(1.0, 1 / speed)
    effective_resolution = resolution * detail
    if effective_resolution > 32 or math.ceil(max_frames * detail) > 480 or math.ceil(points * effective_resolution) > 65536:
        raise ValueError("Slowdown-scaled resolution exceeds the supported grid, frame or hypothesis budget")
    step = max(float(every), 60 / animation_fps, (len(trajectory.samples) - 3) / (max_frames - 1)) / detail
    selected = sorted(
        {int(round(value)) for value in np.arange(2, len(trajectory.samples), step) if round(value) < len(trajectory.samples)}
    )
    if selected[-1] != trajectory.samples[-1].frame:
        selected.append(trajectory.samples[-1].frame)
    durations = tuple(
        max(10, round((right - left) / trajectory.fps / speed * 100) * 10) for left, right in zip(selected, selected[1:], strict=False)
    )
    durations = (*durations, durations[-1] if durations else 100)
    duration_ms = durations[0]
    config = MeshConfig(
        new_points_per_update=min(1024, math.ceil(min(points, 64) * effective_resolution)),
        max_points=math.ceil(points * effective_resolution),
        max_cells=min(32768, math.ceil(256 * effective_resolution)),
    )
    if replay is None:
        launch_count = launch_samples if launch_samples is not None else min(2048, config.max_points)
        _LOGGER.info(
            "Simulating %d finer initial launch strata and %d current-state endpoint samples per cutoff", launch_count, endpoint_samples
        )
        paths = sample_launch_paths(trajectory, parameters, samples=launch_count, horizon=config.horizon)
        mesh = AdaptiveStartMesh(trajectory.board, parameters, config)
        computed = []
        frame_bound = math.ceil(max_frames * detail)
        spent = 0
        for index, frame in enumerate(selected):
            # Reserve the bounded point cache across configured display cutoffs instead of spending it before informative motion arrives.
            target = max(3 * config.initial_cells, config.max_points * min(index + 1, frame_bound) // frame_bound)
            allowance = min(config.new_points_per_update, max(0, target - spent))
            forecast = mesh.update(trajectory, frame, new_points_limit=allowance)
            computed.append((forecast, mesh.cells()))
            spent = forecast.simulated_starts
        endpoint_forecasts = tuple(
            current_state_endpoints(trajectory, frame, parameters, samples=endpoint_samples, horizon=config.horizon) for frame in selected
        )
        inputs = _AnimationInputs(
            trajectory.round_id,
            motion_fingerprint(trajectory),
            SOURCE_REVISION,
            parameters,
            config,
            resolution,
            speed,
            animation_fps,
            tuple(selected),
            durations,
            paths,
            tuple(computed),
            endpoint_forecasts,
            launch_count,
        )
    else:
        inputs = _replay_inputs(replay, trajectory)
        parameters, config, resolution, speed, animation_fps = (
            inputs.parameters,
            inputs.config,
            inputs.resolution,
            inputs.speed,
            inputs.animation_fps,
        )
        selected, durations, paths = list(inputs.selected), inputs.durations, inputs.paths
        detail = max(1.0, 1 / speed)
        effective_resolution = resolution * detail
        _LOGGER.info("Replaying frozen mesh inputs without simulation or refinement")
    measurements = inputs.measurements
    endpoints = inputs.endpoints
    history_forecasts = launch_history_forecasts(paths, trajectory, tuple(selected)) if inputs.launch_samples else ()
    duration_ms = durations[0]
    weights = tuple(path.weight for path in paths)
    encoded = (json.dumps(cattrs.unstructure(inputs), allow_nan=False) + "\n").encode("utf-8")
    if len(encoded) > 64 * 1024**2:
        raise ValueError("Saved mesh inputs exceed the replayable 64-MiB bound; reduce the launch grid or horizon")
    with inputs_path.open("xb") as stream:
        stream.write(encoded)

    # The two animations answer different questions: posterior refinement uses successive prefixes;
    # spatial rollout keeps its frame-two sampled weights fixed and never learns from later truth.
    _LOGGER.info("Rendering %d white-background mesh frames from %d frozen sampled paths", len(selected), len(paths))
    motion = motion_frames(trajectory, tuple(selected))
    all_forecasts = tuple(value[0] for value in measurements)
    renderer_inputs = source_digests(
        (
            "visualization/mesh.py",
            "visualization/mesh_dashboard.py",
            "visualization/mesh_history.py",
            "visualization/board.py",
            "visualization/gif.py",
            "visualization/style.py",
            "physics/observations.py",
            "trajectories/kinematics.py",
            "physics/server/endpoints.py",
        )
    )
    figure, axes = create_figure(
        "Adaptive launch and live forecast dashboard",
        "How do observed motion, simulated outcomes and a conservative directional call evolve together?",
        rows=5,
        columns=2,
        footer_lines=2,
    )
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    palette = theme()
    figure.text(0.97, 0.015, f"Playback {speed:g}x", ha="right", fontsize=8, color=palette.foreground)
    figure.text(
        0.5,
        0.025,
        "Vectors use only three observed positions; green boxes show 0.1 px rounding sensitivity.\n"
        "Model bounds are conditional; statistical live calibration and actual quote costs are unavailable.",
        ha="center",
        fontsize=8,
        color=palette.foreground,
    )
    decision_rows = []
    writer = TimedGifWriter(durations)
    with writer.saving(figure, str(targets[0]), dpi=85):
        for index, (forecast, cells) in enumerate(measurements):
            for axis in axes:
                axis.clear()
                axis.set_facecolor("white")
                axis.grid(color=palette.grid, alpha=0.45)
            draw_mesh_cells(axes[0], forecast, cells, trajectory.samples[0].x)
            draw_probability_history(axes[1], all_forecasts[: index + 1], final_seconds=selected[-1] / 60)
            history = history_forecasts[index] if history_forecasts else None
            draw_landing_distribution(axes[2], forecast, paths, trajectory.board.width, history)
            draw_sample_support(axes[3], forecast, config.max_points, history)
            endpoint = endpoints[index] if endpoints else None
            landed = history.landings if history is not None else forecast.landing_distribution
            draw_endpoint_distribution(axes[4], endpoint, trajectory.board.width, active=not landed)
            draw_endpoint_comparison(
                axes[5],
                all_forecasts[: index + 1],
                endpoints[: index + 1],
                final_seconds=selected[-1] / 60,
                launch_history=history_forecasts[: index + 1],
            )
            decision_rows.append(draw_decision(axes[6], trajectory, forecast, motion[index], endpoint, history))
            axes[7].set_axis_off()
            axes[7].text(
                0.02,
                0.9,
                "Rows compare launch history with\nindependent current-state endpoints.\n\n"
                "Fallback changes the conditioning:\nrecent state replaces the exhausted\nfinite launch sample.\n\n"
                "Neither is a calibrated live guarantee.",
                transform=axes[7].transAxes,
                va="top",
                fontsize=8,
            )
            draw_motion_vectors(axes[8], motion, index, component="velocity")
            draw_motion_vectors(axes[9], motion, index, component="acceleration")
            writer.grab_frame(facecolor="white")
    figure.clear()

    figure, axes = create_figure(
        "Ball motion, simulated outcomes and current decisions",
        "How do spatial probability, outcome likelihood and ball-centered motion vectors evolve throughout the drop?",
        rows=4,
        columns=3,
        footer_lines=3,
    )
    from matplotlib.colors import LogNorm

    fields = [
        probability_field(
            _positions(paths, frame, trajectory.board), weights, trajectory.board, resolution=effective_resolution, bandwidth=bandwidth
        )
        for frame in selected
    ]
    maximum = max(float(field.max()) for field in fields)
    maximum = max(maximum, 1e-12)
    density_floor = maximum * 10**-density_decades
    normalizer = LogNorm(vmin=density_floor, vmax=maximum, clip=True)
    cmap = LinearSegmentedColormap.from_list(
        "board_probability", [palette.colors[2], "#2F6B2E", palette.colors[1], palette.colors[0], "#7D2100"]
    ).with_extremes(bad="white")
    # Reserve the full colorbar label inside the raster, including at the GIF's lower DPI.
    figure.subplots_adjust(hspace=0.9)
    top_row = [axis.get_position() for axis in axes[:3]]
    bar_bottom = min(box.y0 for box in top_row) - 0.065
    colorbar_axis = figure.add_axes((0.43, bar_bottom, 0.5, 0.009))
    figure.colorbar(
        ScalarMappable(norm=normalizer, cmap=cmap),
        cax=colorbar_axis,
        orientation="horizontal",
        label="Sampled density (log scale; 1 / pixel squared)",
    )
    figure.text(
        0.5,
        0.025,
        "Top-row sampled rollout conditions only through frame two; the hollow observed ball is a reference.\n"
        "Outcome/decision row uses successive observed prefixes. Vectors are causal estimates with 0.1 px rounding boxes.\n"
        "Betting status follows a retrospective modeled rule; statistical live calibration and actual quote costs are unavailable.",
        ha="center",
        fontsize=8,
        color=palette.foreground,
    )
    figure.text(0.97, 0.015, f"Playback {speed:g}x", ha="right", fontsize=8, color=palette.foreground)
    writer = TimedGifWriter(durations)
    cell_counts = []
    with writer.saving(figure, str(targets[1]), dpi=85):
        for index, (frame, field) in enumerate(zip(selected, fields, strict=True)):
            for axis in axes:
                axis.clear()
                axis.set_facecolor("white")
                axis.grid(color=palette.grid, alpha=0.45)
            for axis in axes[:3]:
                _board(axis, trajectory.board)
            positions = _positions(paths, frame, trajectory.board)
            for axis in axes[1:3]:
                axis.imshow(
                    np.where(field > 0, np.maximum(field, density_floor), np.nan),
                    extent=(0, trajectory.board.width, trajectory.board.height, 0),
                    cmap=cmap,
                    norm=normalizer,
                    interpolation="bilinear",
                    zorder=0,
                )
            board_cells = spatial_cells(
                positions,
                weights,
                trajectory.board.width,
                trajectory.board.height,
                max_depth=6 + math.ceil(math.log2(effective_resolution)),
            )
            cell_counts.append(len(board_cells))
            for spatial in board_cells:
                if spatial.mass <= 0:
                    continue
                axes[1].add_patch(
                    Rectangle(
                        (spatial.x, spatial.y),
                        spatial.width,
                        spatial.height,
                        facecolor="none",
                        edgecolor=cmap(normalizer(spatial.mass / (spatial.width * spatial.height))),
                        linewidth=0.35,
                        alpha=0.45,
                    )
                )
            actual = trajectory.samples[frame]
            for axis in axes[:3]:
                axis.scatter([actual.x], [actual.y], facecolors="none", edgecolors=palette.foreground, s=45, linewidth=1.3, zorder=5)
            observed = trajectory.samples[: frame + 1]
            axes[0].plot([item.x for item in observed], [item.y for item in observed], color=palette.colors[0], linewidth=1)
            axes[0].set_title(f"Observed prefix; t={frame / 60:.2f}s", fontsize=9)
            axes[1].set_title("Active sampled spatial mesh", fontsize=9)
            axes[2].set_title(f"Smoothed density; paths={len(paths)}", fontsize=9)
            forecast, cells = measurements[index]
            history = history_forecasts[index] if history_forecasts else None
            draw_landing_distribution(axes[3], forecast, paths, trajectory.board.width, history)
            draw_probability_history(axes[4], all_forecasts[: index + 1], final_seconds=selected[-1] / 60)
            draw_sample_support(axes[5], forecast, config.max_points, history)
            endpoint = endpoints[index] if endpoints else None
            landed = history.landings if history is not None else forecast.landing_distribution
            draw_endpoint_distribution(axes[6], endpoint, trajectory.board.width, active=not landed)
            draw_endpoint_comparison(
                axes[7],
                all_forecasts[: index + 1],
                endpoints[: index + 1],
                final_seconds=selected[-1] / 60,
                launch_history=history_forecasts[: index + 1],
            )
            draw_decision(axes[8], trajectory, forecast, motion[index], endpoint, history)
            draw_motion_vectors(axes[9], motion, index, component="velocity")
            draw_motion_vectors(axes[10], motion, index, component="acceleration")
            draw_mesh_cells(axes[11], forecast, cells, trajectory.samples[0].x)
            writer.grab_frame(facecolor="white")
    figure.clear()
    report: dict[str, object] = {
        "round_id": trajectory.round_id,
        "source": trajectory.source,
        "source_measurement_hz": source_fps,
        "mesh_observation_hz": 60,
        "parameters": cattrs.unstructure(parameters),
        "mesh_config": cattrs.unstructure(config),
        "resolution": resolution,
        "slowdown_detail_multiplier": detail,
        "effective_resolution": effective_resolution,
        "probability_grid": {"columns": math.ceil(24 * effective_resolution), "rows": math.ceil(32 * effective_resolution)},
        "probability_bandwidth_pixels": bandwidth,
        "density_scale": "logarithmic",
        "density_decades": density_decades,
        "density_floor": density_floor,
        "density_peak": maximum,
        "zero_density_color": "white",
        "frozen_inputs": inputs_path.name,
        "requested_speed": speed,
        "encoded_frame_duration_ms": duration_ms,
        "encoded_frame_durations_ms": durations,
        "nominal_encoded_speed": ((selected[-1] - selected[0]) / trajectory.fps / (sum(durations[:-1]) / 1000))
        if len(selected) > 1
        else speed,
        "animation_fps": animation_fps,
        "selected_frames": selected,
        "frozen_conditioning_frame": 2,
        "sampled_paths": len(paths),
        "requested_launch_samples": inputs.launch_samples,
        "current_state_endpoints": cattrs.unstructure(endpoints),
        "finer_launch_history": cattrs.unstructure(history_forecasts),
        "point_budget_schedule": "Cache allowance spread over the configured display-frame bound; exact native work remains bounded",
        "sampled_weight_sum": math.fsum(weights),
        "spatial_cell_counts": cell_counts,
        "adaptive_measurements": [cattrs.unstructure(value) for value in measurements],
        "motion_frames": cattrs.unstructure(motion),
        "displayed_decisions": decision_rows,
        "dashboard": {
            "board_panels": [
                "observed-prefix",
                "spatial-mesh",
                "probability-field",
                "simulated-outcomes",
                "probability-bounds",
                "sample-support",
                "current-state-endpoints",
                "endpoint-comparison",
                "decision-state",
                "velocity-vectors",
                "acceleration-vectors",
                "launch-mesh",
            ],
            "adaptive_panels": [
                "launch-mesh",
                "probability-bounds",
                "simulated-outcomes",
                "sample-support",
                "current-state-endpoints",
                "endpoint-comparison",
                "decision-state",
                "conditioning-notes",
                "velocity-vectors",
                "acceleration-vectors",
            ],
            "motion": "Causal three-position backward estimates; ball-centered component trails use physical units and downward y. "
            "Full-round axis limits stabilize display only; future samples do not enter a displayed vector or forecast.",
            "rounding_step_pixels": 0.1,
            "statistical_live_calibration": "unavailable",
            "close_rule": "Retrospective first recorded y above last pin row minus twelve 60 Hz frames, "
            "labeled modeled rather than actual quote admission.",
        },
        "renderer_inputs": renderer_inputs,
        "background": "white",
        "interpretation": (
            "Adaptive bounds retain unresolved mass. Spatial colors show approximate matching-probe quadrature, "
            "not certified posterior bounds. The spatial rollout is conditioned only through frame two; "
            "the hollow observed ball is a reference, never a later conditioning input."
            " Current-state endpoint samples use the latest three causal observations "
            "with explicit contact-sensitive velocity assumptions; "
            "they supply a separately labeled fallback without replacing full-prefix interval bounds."
        ),
        "artifacts": {f"../{path.name}": hashlib.sha256(path.read_bytes()).hexdigest() for path in targets[:2]},
        "sampled_particle_paths": cattrs.unstructure(paths),
    }
    if source_digests(tuple(renderer_inputs)) != renderer_inputs:
        raise ValueError("Animation renderer source changed during publication; preserve partial outputs and rerun from a fixed revision")
    with targets[2].open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    _LOGGER.info("Saved adaptive mesh and board probability GIFs with explicit sampled-versus-bounded semantics")
    return report
