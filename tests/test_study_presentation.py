"""
Check probability-field mass, configurable mesh execution, GIF timing and nonoverlapping figure headers.
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from attrs import evolve
from bouncemarket.game.board import Board
from bouncemarket.physics.server.endpoints import EndpointForecast
from bouncemarket.physics.server.mesh import AdaptiveStartMesh
from bouncemarket.physics.server.mesh_records import MeshConfig, MeshForecast, WeightedLanding
from bouncemarket.physics.server.simulation import simulate_server_dataset
from bouncemarket.studies.brier.alignment import time_decomposition
from bouncemarket.studies.brier.records import ForecastSeries, ScoredForecast
from bouncemarket.studies.brier.rendering import render_brier_study
from bouncemarket.studies.likelihood import render_likelihood_study
from bouncemarket.studies.likelihood_rendering import replay_likelihood_study
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.visualization.gif import TimedGifWriter
from bouncemarket.visualization.mesh import probability_field, render_mesh_animations, spatial_cells
from bouncemarket.visualization.mesh_dashboard import (
    draw_decision,
    draw_endpoint_comparison,
    draw_endpoint_distribution,
    draw_landing_distribution,
    draw_motion_vectors,
    draw_probability_history,
    motion_frames,
)
from bouncemarket.visualization.mesh_history import LaunchHistoryForecast
from bouncemarket.visualization.style import create_figure
from matplotlib.backend_bases import RendererBase
from PIL import Image
from PIL.GifImagePlugin import GifImageFile

from tests.support import canonical_round


def test_gif_frames_match_the_actual_raster_at_changed_dpi(tmp_path: Path) -> None:
    """
    Bind each frame's dimensions to its encoded raster instead of the figure's original DPI.

    Args:
        tmp_path (Path): Isolated single-frame GIF destination.

    Returns:
        None: Pixel bytes and image dimensions match an independently decoded PNG at the requested DPI.
    """
    figure, axes = create_figure("Readable frame", "Does changing DPI preserve every pixel row?", columns=2)
    axes[0].plot([0, 1], [1, 0])
    writer = TimedGifWriter(100)
    with writer.saving(figure, str(tmp_path / "frame.gif"), dpi=85):
        writer.grab_frame()
        with BytesIO() as buffer:
            figure.savefig(buffer, format="png", dpi=85, facecolor="white")
            buffer.seek(0)
            with Image.open(buffer) as reference:
                expected = reference.convert("RGB")
                assert writer.frames[0].size == expected.size
                assert writer.frames[0].tobytes() == expected.tobytes()
    assert not writer.frames


def test_spatial_mass_and_tenfold_computational_resolution() -> None:
    """
    Conserve quadrature mass and use an actual finer probability grid.

    Returns:
        None: Cell ownership, numerical density normalization and 100-fold grid-cell count are asserted.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    points = ((40.0, 30.0), (41.0, 31.0), (42.0, 32.0), (140.0, 30.0))
    weights = (0.1, 0.2, 0.3, 0.4)
    cells = spatial_cells(points, weights, board.width, board.height)
    assert sum(cell.mass for cell in cells) == pytest.approx(1)
    assert sum(cell.width * cell.height for cell in cells) == pytest.approx(board.width * board.height)
    for resolution in (1, 10):
        density = probability_field(points, weights, board, resolution=resolution)
        assert density.shape == (32 * resolution, 24 * resolution)
        area = board.width * board.height / density.size
        assert float(density.sum()) * area == pytest.approx(1)
        assert np.isfinite(density).all() and (density >= 0).all()
    assert not probability_field((), (), board).any()
    with pytest.raises(ValueError):
        probability_field(points, weights, board, resolution=0)
    with pytest.raises(ValueError):
        spatial_cells(points, (1,), board.width, board.height)


def test_dense_dashboard_decision_and_acceleration_labels_do_not_overlap() -> None:
    """
    Check the actual compact board layout at GIF resolution after a launch-history gap.

    Returns:
        None: Decision text fits its panel without a colliding status footer and wide physical tick labels remain separated.
    """
    trajectory = canonical_round(start=180.123)
    state = evolve(motion_frames(trajectory, (92,))[0], ax=30000, ay=-24000)
    mesh = AdaptiveStartMesh(
        trajectory.board, config=MeshConfig(initial_cells=1, new_points_per_update=4, max_points=8, max_cells=4, horizon=120)
    )
    forecast = mesh.update(trajectory, 92)
    endpoint = EndpointForecast(92, "contact-sensitive", 16, (), 1, 0.5, "Explicit unfinished finite samples")
    history = LaunchHistoryForecast(92, 2048, 0, (), 1, None)
    figure, axes = create_figure(
        "Observed comparison", "Do the causal launch and current-state rows remain readable?", rows=4, columns=3, footer_lines=3
    )
    figure.set_dpi(85)
    draw_decision(axes[8], trajectory, forecast, state, endpoint, history)
    draw_motion_vectors(axes[10], (state,), 0, component="acceleration")
    with BytesIO() as buffer:
        figure.savefig(buffer, format="png", dpi=85)
    renderer = RendererBase()
    panel = axes[8].get_window_extent(renderer)
    text_boxes = [text.get_window_extent(renderer) for text in axes[8].texts]
    assert all(box.y0 >= panel.y0 - 1 and box.y1 <= panel.y1 + 1 for box in text_boxes)
    assert all(not first.overlaps(second) for index, first in enumerate(text_boxes) for second in text_boxes[index + 1 :])
    lower, upper = sorted(axes[10].get_xlim())
    tick_boxes = [
        label.get_window_extent(renderer)
        for location, label in zip(axes[10].get_xticks(), axes[10].get_xticklabels(), strict=True)
        if lower <= location <= upper
    ]
    assert all(left.x1 + 2 <= right.x0 for left, right in zip(tick_boxes, tick_boxes[1:], strict=False))
    figure.clear()


def test_gif_stack_legends_keep_fixed_labels_and_raster_bounds_when_support_disappears() -> None:
    """
    Keep animated legend geometry unchanged when conditional endpoints appear, disappear or remain unavailable.

    Returns:
        None: Actual rendered legend positions, dimensions and labels remain identical across changing frame contents.
    """
    trajectory = canonical_round(start=180.123)
    mesh = AdaptiveStartMesh(
        trajectory.board, config=MeshConfig(initial_cells=1, new_points_per_update=4, max_points=8, max_cells=4, horizon=120)
    )
    forecast = mesh.update(trajectory, 92)
    landed = EndpointForecast(92, "free-flight", 4, (WeightedLanding(10, 0.25, "left"),) * 4, 0, 0, "Finite landed fixture")
    empty = evolve(landed, landings=(), unresolved_mass=1, probability_right=0.5)
    figure, axes = create_figure("Stable animated legends", "Do changing supports move the explanation?", rows=2, columns=3)
    figure.set_dpi(85)
    geometry = []
    labels = []
    for endpoint in (landed, empty, None):
        for axis in axes:
            axis.clear()
        history = LaunchHistoryForecast(92, 16, 0 if endpoint is None else len(endpoint.landings), (), 1, None)
        draw_landing_distribution(axes[0], forecast, (), trajectory.board.width, history)
        draw_endpoint_distribution(axes[1], endpoint, trajectory.board.width, active=endpoint is None)
        draw_endpoint_comparison(axes[2], (forecast,), () if endpoint is None else (endpoint,), final_seconds=3)
        draw_probability_history(axes[3], (forecast,), final_seconds=3)
        figure.canvas.draw()
        frame_geometry = []
        frame_labels = []
        for axis in axes[:4]:
            legend = axis.get_legend()
            assert legend is not None
            frame_geometry.append(legend.get_window_extent().bounds)
            frame_labels.append(tuple(text.get_text() for text in legend.get_texts()))
        geometry.append(frame_geometry)
        labels.append(frame_labels)
    assert labels[0] == labels[1] == labels[2]
    assert np.allclose(geometry[0], geometry[1], atol=0.01) and np.allclose(geometry[0], geometry[2], atol=0.01)
    figure.clear()


def test_gif_speed_and_mesh_budgets_are_executed(tmp_path: Path) -> None:
    """
    Encode real short animations with physical-time playback and declared numerical budgets.

    Args:
        tmp_path (Path): Isolated synthetic data and GIF output.

    Returns:
        None: Encoded timing, white pixels, multiple frames, sampled mass and actual budget multiplication are verified.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    trajectory = simulate_server_dataset(board, tmp_path / "raw", rounds=1)[0]
    report = render_mesh_animations(trajectory, tmp_path / "plots", points=16, resolution=2, max_frames=3, speed=0.75)
    assert report["resolution"] == 2
    assert report["sampled_weight_sum"] == pytest.approx(1)
    config = report["mesh_config"]
    assert isinstance(config, dict) and config["max_points"] == 43
    assert report["probability_grid"] == {"columns": 64, "rows": 86}
    assert report["slowdown_detail_multiplier"] == pytest.approx(4 / 3)
    assert report["requested_speed"] == 0.75
    assert report["density_scale"] == "logarithmic"
    assert (tmp_path / "plots/data/mesh-mesh.json").exists()
    for name in ("mesh-adaptive-mesh.gif", "mesh-board-probability.gif"):
        with Image.open(tmp_path / "plots" / name) as image:
            assert isinstance(image, GifImageFile)
            assert image.n_frames >= 2
            assert image.info["duration"] == report["encoded_frame_duration_ms"]
            assert image.convert("RGB").getpixel((0, 0)) == (255, 255, 255)
    faster = render_mesh_animations(trajectory, tmp_path / "faster", points=16, resolution=1, max_frames=3, speed=1.1)
    assert isinstance(faster["encoded_frame_duration_ms"], int) and isinstance(report["encoded_frame_duration_ms"], int)
    assert faster["encoded_frame_duration_ms"] < report["encoded_frame_duration_ms"]
    with pytest.raises(ValueError, match="unused"):
        render_mesh_animations(trajectory, tmp_path / "plots", points=16, resolution=2, max_frames=3, speed=0.75)


def test_mesh_style_replay_does_not_recompute_physics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reuse exact saved paths, cells and timing while changing logarithmic contrast.

    Args:
        tmp_path (Path): Isolated native-rate synthetic data and animation outputs.
        monkeypatch (pytest.MonkeyPatch): Trap any accidental mesh update during replay.

    Returns:
        None: Replay retains computation bindings and rejects a different round.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    trajectory = simulate_server_dataset(board, tmp_path / "raw", rounds=1)[0]
    original = render_mesh_animations(trajectory, tmp_path / "first", points=16, resolution=1, max_frames=3)

    def forbidden(mesh: AdaptiveStartMesh, observation: Trajectory, frame: int) -> MeshForecast:
        """
        Fail if rendering attempts to refine the original numerical computation.

        Args:
            mesh (AdaptiveStartMesh): Unused mesh instance.
            observation (Trajectory): Unused observations.
            frame (int): Unused cutoff.

        Returns:
            MeshForecast: Never returned by this execution trap.

        Raises:
            AssertionError: Always, identifying unwanted recomputation.
        """
        raise AssertionError("Style replay must not compute a mesh")

    monkeypatch.setattr(AdaptiveStartMesh, "update", forbidden)
    monkeypatch.setattr("bouncemarket.visualization.mesh.current_state_endpoints", forbidden)
    monkeypatch.setattr("bouncemarket.visualization.mesh.sample_launch_paths", forbidden)
    source = tmp_path / "first/data/mesh-mesh-inputs.json"
    restored = render_mesh_animations(trajectory, tmp_path / "replayed", replay=source, density_decades=3)
    assert restored["finer_launch_history"] == original["finer_launch_history"]
    assert restored["current_state_endpoints"] == original["current_state_endpoints"]
    assert restored["sampled_particle_paths"] == original["sampled_particle_paths"]
    assert restored["encoded_frame_durations_ms"] == original["encoded_frame_durations_ms"]
    assert restored["density_decades"] == 3
    with pytest.raises(ValueError, match="do not match"):
        render_mesh_animations(evolve(trajectory, round_id="synthetic-other"), tmp_path / "wrong", replay=source)


def test_endpoint_likelihood_counts_runs_and_keeps_raw_support(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep slow dwell and repeated frames from masquerading as independent endpoint evidence.

    Args:
        tmp_path (Path): Isolated bounded synthetic likelihood evidence.
        monkeypatch (pytest.MonkeyPatch): Trap accidental physical solver execution during retained-report replay.

    Returns:
        None: Per-cell independent support, endpoint histograms and retained per-run visits agree.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    report = render_likelihood_study(board, tmp_path / "likelihood", runs=12, columns=8, rows=8, minimum_visits=1)
    visits = np.asarray(report["visiting_runs"])
    endpoints = np.asarray(report["endpoint_histogram"])
    assert report["unresolved_runs"] == 0
    assert visits.max() <= 12
    np.testing.assert_array_equal(endpoints.sum(axis=2), visits)
    records = report["run_records"]
    assert isinstance(records, list)
    assert all(len(item["visited_cells"]) == len(set(item["visited_cells"])) for item in records)
    assert (tmp_path / "likelihood/visit-likelihood.png").exists()
    monkeypatch.setattr("bouncemarket.studies.likelihood.simulate_server", None)
    replay = replay_likelihood_study(tmp_path / "likelihood/data/likelihood.json", tmp_path / "replay", bootstrap_samples=100)
    assert replay["run_records"] == report["run_records"]
    assert replay["visiting_runs"] == report["visiting_runs"]
    assert (tmp_path / "replay/endpoint-summary.png").exists()
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps({"runs": 12}))
    with pytest.raises(ValueError, match="Invalid retained"):
        replay_likelihood_study(invalid, tmp_path / "invalid-output")
    with pytest.raises(ValueError, match="empty"):
        render_likelihood_study(board, tmp_path / "likelihood", runs=12)


def test_brier_caption_clears_the_last_axis_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Inspect actual rendered Brier layout before its evidence writer clears the figure.

    Args:
        tmp_path (Path): Isolated source-bound Brier figure and report.
        monkeypatch (pytest.MonkeyPatch): Scoped geometry inspection around the real image saver.

    Returns:
        None: Caption, horizontal axis label, top legend and question do not overlap.
    """
    from bouncemarket.visualization.style import save_figure
    from matplotlib.backend_bases import RendererBase
    from matplotlib.figure import Figure

    original = save_figure

    def inspect(figure: Figure, path: Path) -> str:
        """
        Check actual artist bounds before preserving the original publication operation.

        Args:
            figure (Figure): Populated Brier panels, legend and footer.
            path (Path): Original exclusive PNG destination.

        Returns:
            str: Exact PNG digest from the unchanged saver.
        """
        with BytesIO() as buffer:
            figure.savefig(buffer, format="png")
        renderer = RendererBase()
        caption = figure.texts[-1].get_window_extent(renderer)
        assert not caption.overlaps(figure.axes[-1].xaxis.label.get_window_extent(renderer))
        legend = figure.axes[0].get_legend()
        assert legend is not None
        assert not legend.get_window_extent(renderer).overlaps(figure.texts[1].get_window_extent(renderer))
        return original(figure, path)

    monkeypatch.setattr("bouncemarket.studies.brier.rendering.save_figure", inspect)
    series = tuple(
        ForecastSeries(f"Committed method {index}", (ScoredForecast("drop", 1, 0.1, 0.5, 1),), "online_committed") for index in range(8)
    )
    render_brier_study(time_decomposition(series), tmp_path / "brier")


@pytest.mark.parametrize("rows", (1, 2, 3))
def test_title_question_and_plot_headers_do_not_overlap(rows: int) -> None:
    """
    Reserve physical header space across single-panel and multi-panel figures.

    Args:
        rows (int): Number of vertically arranged plot panels.

    Returns:
        None: Actual rendered title, question and subplot title boxes remain disjoint.
    """
    from matplotlib.backend_bases import RendererBase

    figure, axes = create_figure("Round trajectory", "Where do measured motion and the candidate collision model disagree?", rows=rows)
    axes[0].set_title("A deliberately visible subplot title")
    with BytesIO() as buffer:
        figure.savefig(buffer, format="png")
    renderer = RendererBase()
    title, question = (text.get_window_extent(renderer) for text in figure.texts[:2])
    assert not title.overlaps(question)
    assert not question.overlaps(axes[0].title.get_window_extent(renderer))
    figure.clear()
