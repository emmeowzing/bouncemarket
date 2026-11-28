"""
Build scientific trajectory charts from explicit prepared data without writing files.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.trajectories.uncertainty import motion_rounding_radius
from bouncemarket.visualization.style import create_figure
from bouncemarket.visualization.trajectories.records import TrajectoryPlotData
from bouncemarket.visualization.uncertainty import draw_rounding_band

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["trajectory_chart", "velocity_chart", "acceleration_chart", "timing_chart", "residual_chart"]


def trajectory_chart(data: TrajectoryPlotData) -> Figure:
    """
    Build the trajectory view from one prepared independent drop.

    Args:
        data (TrajectoryPlotData): Explicit measurements, candidate model, and palette inputs.

    Returns:
        Figure: Caller-owned Agg figure ready for exclusive publication.
    """
    trajectory = data.trajectory
    motion = data.motion
    prediction = data.prediction
    palette = data.palette
    path_figure, (axis,) = create_figure("Round trajectory", "Where do measured motion and the candidate collision model disagree?")
    board = trajectory.board
    if board.pins:
        centers = np.asarray(board.pins)
        axis.scatter(centers[:, 0], centers[:, 1], s=14, c=palette["grid"], label="Observed pin centers")
    axis.plot(motion[:, 1], motion[:, 2], color=palette["primary"], label="Measured center path")
    radius = (
        data.rounding_radius if data.rounding_radius is not None else motion_rounding_radius(trajectory, quantization=data.quantization)
    )
    stride = max(1, len(motion) // 100)
    axis.errorbar(
        motion[::stride, 1],
        motion[::stride, 2],
        xerr=radius[::stride, 1],
        yerr=radius[::stride, 2],
        fmt="none",
        color=palette["primary"],
        alpha=0.35,
        label=f"Measured-coordinate rounding +/- {data.quantization / 2:g} px",
    )
    predicted = np.asarray([(state.x, state.y) for state in prediction.states])
    axis.plot(predicted[:, 0], predicted[:, 1], "--", color=palette["secondary"], label="Candidate simulation")
    axis.set(xlabel="x (pixels)", ylabel="y (pixels)", xlim=(0, board.width), ylim=(board.height, -board.ball_r))
    axis.legend(fontsize=8)
    return path_figure


def velocity_chart(data: TrajectoryPlotData) -> Figure:
    """
    Build the velocity view from one prepared independent drop.

    Args:
        data (TrajectoryPlotData): Explicit measurements, candidate model, and palette inputs.

    Returns:
        Figure: Caller-owned Agg figure ready for exclusive publication.
    """
    motion = data.motion
    palette = data.palette
    impacts = data.impacts
    trajectory = data.trajectory
    radius = (
        data.rounding_radius if data.rounding_radius is not None else motion_rounding_radius(trajectory, quantization=data.quantization)
    )
    velocity_figure, (axis, angular_axis) = create_figure(
        "Velocity and candidate spin throughout the round",
        "How do linear motion and modeled angular velocity change at contacts?",
        rows=2,
        footer_lines=2,
    )
    axis.plot(motion[:, 0], motion[:, 3], color=palette["primary"], label="vx, finite-difference estimate")
    axis.plot(motion[:, 0], motion[:, 4], color=palette["secondary"], label="vy, finite-difference estimate")
    axis.plot(motion[:, 0], np.linalg.norm(motion[:, 3:5], axis=1), ":", color=palette["tertiary"], label="Speed")
    for component, color in ((3, "primary"), (4, "secondary")):
        draw_rounding_band(
            axis,
            tuple(motion[:, 0]),
            tuple(motion[:, component]),
            tuple(radius[:, component]),
            color=palette[color],
            label=f"{'vx' if component == 3 else 'vy'} rounding sensitivity ({data.quantization:g} px step)",
        )
    minimum_speed = np.linalg.norm(np.maximum(np.abs(motion[:, 3:5]) - radius[:, 3:5], 0), axis=1)
    maximum_speed = np.linalg.norm(np.abs(motion[:, 3:5]) + radius[:, 3:5], axis=1)
    axis.fill_between(motion[:, 0], minimum_speed, maximum_speed, color=palette["tertiary"], alpha=0.16, label="Speed rounding sensitivity")
    for impact in impacts:
        axis.axvline(impact.frame / trajectory.fps, ymin=0.02, ymax=0.08, color=palette["foreground"], alpha=0.4)
    axis.set(xlabel="Round time (seconds)", ylabel="Velocity / speed (pixels/second)")
    axis.legend(fontsize=8)
    times = data.prediction_start_frame / trajectory.fps + np.arange(len(data.prediction.states)) / data.prediction.fps
    angular_axis.plot(times, [state.spin for state in data.prediction.states], color=palette["tertiary"], label="Candidate model spin")
    angular_axis.axhline(0, color=palette["grid"], linestyle=":", linewidth=1)
    angular_axis.set(xlabel="Round time (seconds)", ylabel="Angular velocity (radians/second)")
    limits = (min(float(motion[0, 0]), float(times[0])), max(float(motion[-1, 0]), float(times[-1])))
    axis.set_xlim(*limits)
    angular_axis.set_xlim(*limits)
    angular_axis.legend(fontsize=8)
    initial = data.prediction.states[0].spin
    velocity_figure.text(
        0.1,
        0.035,
        f"Measured spin is unavailable from position-only captures. Candidate initial spin: {initial:g} rad/s at frame "
        f"{data.prediction_start_frame}.\nPositive spin appears clockwise on the downward-y board; "
        "the published server solver has no spin state. Spin/model-error bounds are uncalibrated.",
        fontsize=9,
    )
    return velocity_figure


def acceleration_chart(data: TrajectoryPlotData) -> Figure:
    """
    Build the acceleration view from one prepared independent drop.

    Args:
        data (TrajectoryPlotData): Explicit measurements, candidate model, and palette inputs.

    Returns:
        Figure: Caller-owned Agg figure ready for exclusive publication.
    """
    motion = data.motion
    model = data.model
    palette = data.palette
    radius = (
        data.rounding_radius
        if data.rounding_radius is not None
        else motion_rounding_radius(data.trajectory, quantization=data.quantization)
    )
    force_figure, axes = create_figure(
        "Acceleration and continuous forces", "Which acceleration remains after gravity and atmospheric drag are modeled?", rows=2
    )
    relative = motion[:, 3:5] - np.asarray((model.parameters.wind_x, model.parameters.wind_y))
    drag = model.parameters.linear_drag + model.parameters.quadratic_drag * np.linalg.norm(relative, axis=1)
    candidate_acceleration = np.asarray((model.parameters.horizontal_acceleration, model.parameters.gravity)) - drag[:, None] * relative
    for component, axis in enumerate(axes):
        axis.plot(motion[:, 0], motion[:, 5 + component], color=palette["primary"], label="Derived acceleration, includes impacts")
        draw_rounding_band(
            axis,
            tuple(motion[:, 0]),
            tuple(motion[:, 5 + component]),
            tuple(radius[:, 5 + component]),
            color=palette["primary"],
            label=f"Coordinate-rounding sensitivity ({data.quantization:g} px step)",
        )
        axis.plot(
            motion[:, 0],
            candidate_acceleration[:, component],
            "--",
            color=palette["secondary"],
            label="Fitted continuous force / unit mass",
        )
        axis.set(xlabel="Round time (seconds)", ylabel=f"a{'x' if component == 0 else 'y'} (pixels/second squared)")
        axis.legend(fontsize=7)
    return force_figure


def timing_chart(data: TrajectoryPlotData) -> Figure:
    """
    Build the timing view from one prepared independent drop.

    Args:
        data (TrajectoryPlotData): Explicit measurements, candidate model, and palette inputs.

    Returns:
        Figure: Caller-owned Agg figure ready for exclusive publication.
    """
    trajectory = data.trajectory
    palette = data.palette
    timing_figure, axes = create_figure(
        "Receipt timing and trajectory buffering", "How much relative arrival jitter and future buffering are observed?", rows=2
    )
    if trajectory.arrivals:
        received = np.asarray([arrival.received_seconds for arrival in trajectory.arrivals])
        frame_time = np.asarray([arrival.server_frame for arrival in trajectory.arrivals]) / trajectory.fps
        jitter = received - frame_time
        jitter -= jitter.min()
        lookahead = [
            max(0, item.first_position + item.positions_count - 1 - item.server_frame) / trajectory.fps for item in trajectory.arrivals
        ]
        axes[0].plot(frame_time, jitter, color=palette["primary"])
        axes[1].plot(frame_time, lookahead, color=palette["secondary"])
        axes[0].set(ylabel="Relative jitter (seconds)")
        axes[1].set(xlabel="Server frame time (seconds)", ylabel="Buffered future (seconds)")
    else:
        for axis in axes:
            axis.text(0.5, 0.5, "No receipt timestamps in historical replay", ha="center", va="center", transform=axis.transAxes)
            axis.set_axis_off()
    return timing_figure


def residual_chart(data: TrajectoryPlotData) -> Figure:
    """
    Build the residual view from one prepared independent drop.

    Args:
        data (TrajectoryPlotData): Explicit measurements, candidate model, and palette inputs.

    Returns:
        Figure: Caller-owned Agg figure ready for exclusive publication.
    """
    residuals = data.residuals
    quantization = data.quantization
    palette = data.palette
    residual_figure, (axis,) = create_figure(
        "Unexplained flight residuals", "Do one-step discrepancies exceed the assumed coordinate quantization?"
    )
    expected_sigma = quantization / math.sqrt(2)
    if len(residuals):
        axis.hist(residuals[:, 1], bins=30, alpha=0.5, color=palette["primary"], label="Horizontal residual")
        axis.hist(residuals[:, 2], bins=30, alpha=0.5, color=palette["secondary"], label="Vertical residual")
        axis.axvline(
            -3 * expected_sigma, color=palette["foreground"], linestyle="--", label="Three nominal quantization standard deviations"
        )
        axis.axvline(3 * expected_sigma, color=palette["foreground"], linestyle="--")
        axis.legend(fontsize=7)
    axis.set(xlabel="One-step position residual (pixels)", ylabel="Independent triplet count")
    return residual_figure
