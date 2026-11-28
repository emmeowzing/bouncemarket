"""
Render optional per-round motion, force, timing, and residual studies from retained measurements.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np

from bouncemarket.calibration import Calibration, calibrate, flight_residuals, infer_impacts, timing_summary
from bouncemarket.figures import create_figure, save_figure
from bouncemarket.physics import prefix_state, trace_ball
from bouncemarket.trajectories import Trajectory, bottom_contact, ephemerides

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["render_study"]

_LOGGER = logging.getLogger(__name__)


def render_study(
    trajectory: Trajectory,
    output: Path,
    *,
    calibration: Calibration | None = None,
    quantization: float = 0.1,
) -> dict[str, object]:
    """
    Write a complete optional study without rerunning data collection.

    Args:
        trajectory (Trajectory): One complete measured example with independent frame boundaries.
        output (Path): New study directory; existing evidence files are not overwritten.
        calibration (Calibration | None): Previously fitted model; None fits this round retrospectively.
        quantization (float): Assumed coordinate rounding interval in pixels for residual interpretation.

    Returns:
        dict[str, object]: Metrics and artifact digests with fitting and measurement limits explicit.

    Raises:
        ValueError: If the round is incomplete or the quantization assumption is invalid.
    """
    if not trajectory.complete or not math.isfinite(quantization) or not 0 < quantization <= 10:
        raise ValueError("Studies require a complete round and a positive bounded quantization interval")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.png")) or (output / "study.json").exists():
        raise ValueError("Choose a new study directory to preserve earlier outputs")
    palette_bytes = files("bouncemarket").joinpath("assets/palette.json").read_bytes()
    palette: dict[str, str] = json.loads(palette_bytes)
    model = calibration if calibration is not None else calibrate((trajectory,))
    motion = ephemerides(trajectory)
    impacts = infer_impacts(trajectory)
    residuals = flight_residuals(trajectory, model.parameters)
    prediction = trace_ball(
        trajectory.board,
        prefix_state(trajectory, trajectory.samples[2].frame),
        model.parameters,
        frames=min(10000, len(trajectory.samples) + 300),
        fps=trajectory.fps,
    )
    source = json.dumps(cattrs.unstructure(trajectory), sort_keys=True, allow_nan=False).encode()
    artifacts: dict[str, str] = {}
    _LOGGER.info("Rendering five per-round studies from %d retained positions", len(motion))

    def figure(title: str, question: str, rows: int = 1) -> tuple[Figure, list[Axes]]:
        """
        Reserve a separate readable question line below each study title.

        Args:
            title (str): Concise figure title.
            question (str): Question that the plotted evidence can answer.
            rows (int): Number of vertically separated data panels.

        Returns:
            tuple[Figure, list[Axes]]: Owned Agg figure and axes with reserved header space.
        """
        return create_figure(title, question, rows=rows)

    def save(result: Figure, name: str) -> None:
        """
        Finalize one figure and retain a digest of its exact bytes.

        Args:
            result (Figure): Owned figure whose data and labels are complete.
            name (str): Fixed generated filename.

        Returns:
            None: Writes the figure and updates the receipt.
        """
        path = output / name
        artifacts[name] = save_figure(result, path)

    path_figure, (axis,) = figure("Round trajectory", "Where do measured motion and the candidate collision model disagree?")
    board = trajectory.board
    if board.pins:
        centers = np.asarray(board.pins)
        axis.scatter(centers[:, 0], centers[:, 1], s=14, c=palette["grid"], label="Observed pin centers")
    axis.plot(motion[:, 1], motion[:, 2], color=palette["primary"], label="Measured center path")
    predicted = np.asarray([(state.x, state.y) for state in prediction.states])
    axis.plot(predicted[:, 0], predicted[:, 1], "--", color=palette["secondary"], label="Candidate simulation")
    axis.set(xlabel="x (pixels)", ylabel="y (pixels)", xlim=(0, board.width), ylim=(board.height, -board.ball_r))
    axis.legend(fontsize=8)
    save(path_figure, "trajectory.png")

    velocity_figure, (axis,) = figure("Velocity throughout the round", "How do horizontal, vertical, and total speed change at contacts?")
    axis.plot(motion[:, 0], motion[:, 3], color=palette["primary"], label="vx, finite-difference estimate")
    axis.plot(motion[:, 0], motion[:, 4], color=palette["secondary"], label="vy, finite-difference estimate")
    axis.plot(motion[:, 0], np.linalg.norm(motion[:, 3:5], axis=1), ":", color=palette["tertiary"], label="Speed")
    for impact in impacts:
        axis.axvline(impact.frame / trajectory.fps, ymin=0.02, ymax=0.08, color=palette["foreground"], alpha=0.4)
    axis.set(xlabel="Round time (seconds)", ylabel="Velocity / speed (pixels/second)")
    axis.legend(fontsize=8)
    save(velocity_figure, "velocity.png")

    force_figure, axes = figure(
        "Acceleration and continuous forces", "Which acceleration remains after gravity and atmospheric drag are modeled?", 2
    )
    relative = motion[:, 3:5] - np.asarray((model.parameters.wind_x, model.parameters.wind_y))
    drag = model.parameters.linear_drag + model.parameters.quadratic_drag * np.linalg.norm(relative, axis=1)
    candidate_acceleration = np.asarray((model.parameters.horizontal_acceleration, model.parameters.gravity)) - drag[:, None] * relative
    for component, axis in enumerate(axes):
        axis.plot(motion[:, 0], motion[:, 5 + component], color=palette["primary"], label="Derived acceleration, includes impacts")
        axis.plot(
            motion[:, 0],
            candidate_acceleration[:, component],
            "--",
            color=palette["secondary"],
            label="Fitted continuous force / unit mass",
        )
        axis.set(xlabel="Round time (seconds)", ylabel=f"a{'x' if component == 0 else 'y'} (pixels/second squared)")
        axis.legend(fontsize=7)
    save(force_figure, "acceleration.png")

    timing_figure, axes = figure(
        "Receipt timing and trajectory buffering", "How much relative arrival jitter and future buffering are observed?", 2
    )
    timing = timing_summary(trajectory)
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
    save(timing_figure, "timing.png")

    residual_figure, (axis,) = figure(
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
    save(residual_figure, "residuals.png")

    np.savetxt(
        output / "ephemerides.csv",
        motion,
        delimiter=",",
        header="seconds,x_pixels,y_pixels,vx_pixels_per_second,vy_pixels_per_second,ax_pixels_per_second_squared,ay_pixels_per_second_squared",
        comments="",
    )
    rms = float(np.sqrt(np.mean(residuals[:, 1:] ** 2))) if len(residuals) else None
    report: dict[str, object] = {
        "round_id": trajectory.round_id,
        "source": trajectory.source,
        "complete": trajectory.complete,
        "bottom_contact_evidence": bottom_contact(trajectory.samples, board),
        "input_sha256": hashlib.sha256(source).hexdigest(),
        "renderer_sha256": hashlib.sha256(files("bouncemarket").joinpath("plots.py").read_bytes()).hexdigest(),
        "palette_sha256": hashlib.sha256(palette_bytes).hexdigest(),
        "calibration": cattrs.unstructure(model),
        "evaluation_scope": "retrospective fit on this round" if trajectory.round_id in model.training_rounds else "separate round",
        "impacts": cattrs.unstructure(impacts),
        "timing": timing,
        "noise": {
            "one_step_rmse_pixels": rms,
            "assumed_quantization_pixels": quantization,
            "nominal_residual_sigma_pixels": expected_sigma,
            "exceeds_three_sigma": rms is not None and rms > 3 * expected_sigma,
            "conclusion": (
                "Model error, coordinate rounding, hidden state, and injected process noise "
                "are not uniquely distinguishable from one position trace"
            ),
        },
        "prediction_landed": prediction.landed,
        "artifacts": artifacts,
    }
    (output / "study.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _LOGGER.info("Saved five studies, complete ephemerides, collision evidence, and a source-bound report")
    return report
