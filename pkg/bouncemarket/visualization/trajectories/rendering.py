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

import cattrs
import numpy as np

from bouncemarket.physics.calibration.diagnostics import flight_residuals, timing_summary
from bouncemarket.physics.calibration.fitting import calibrate
from bouncemarket.physics.calibration.impacts import infer_impacts
from bouncemarket.physics.calibration.records import Calibration
from bouncemarket.physics.engine import trace_ball
from bouncemarket.physics.observations import prefix_state
from bouncemarket.trajectories.kinematics import ephemerides
from bouncemarket.trajectories.records import Trajectory, bottom_contact
from bouncemarket.trajectories.uncertainty import motion_rounding_radius
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme
from bouncemarket.visualization.trajectories.charts import (
    acceleration_chart,
    residual_chart,
    timing_chart,
    trajectory_chart,
    velocity_chart,
)
from bouncemarket.visualization.trajectories.records import SpinEvidence, TrajectoryPlotData
from bouncemarket.visualization.uncertainty import draw_rounding_band

__all__ = ["render_study", "render_position_plot"]

_LOGGER = logging.getLogger(__name__)


def render_position_plot(trajectory: Trajectory, path: Path) -> str:
    """
    Plot measured horizontal and vertical position on the same independent motion clock.

    Args:
        trajectory (Trajectory): Stored contiguous round evidence, kept caller-owned.
        path (Path): New PNG destination beside the study's trajectory and velocity plots.

    Returns:
        str: Exact image digest after exclusive publication.
    """
    motion = ephemerides(trajectory)
    radius = motion_rounding_radius(trajectory)
    figure, axes = create_figure(
        "Ball position throughout one drop", "How do horizontal and vertical positions evolve within this round?", rows=2
    )
    for axis, component, label in zip(axes, (1, 2), ("x (pixels)", "y (pixels, downward)"), strict=True):
        axis.plot(motion[:, 0], motion[:, component], color=theme().colors[component - 1])
        draw_rounding_band(
            axis,
            tuple(motion[:, 0]),
            tuple(motion[:, component]),
            tuple(radius[:, component]),
            color=theme().colors[component - 1],
        )
        axis.set(xlabel="Time since launch (seconds)", ylabel=label)
        axis.legend(fontsize=8)
    _LOGGER.info("Rendering measured position from %d retained round frames", len(motion))
    return save_figure(figure, path)


def render_study(
    trajectory: Trajectory,
    output: Path,
    *,
    calibration: Calibration | None = None,
    quantization: float = 0.1,
    figures: tuple[str, ...] = ("trajectory.png", "velocity.png", "acceleration.png", "timing.png", "residuals.png"),
) -> dict[str, object]:
    """
    Write a complete optional study without rerunning data collection.

    Args:
        trajectory (Trajectory): One complete measured example with independent frame boundaries.
        output (Path): New study directory; existing evidence files are not overwritten.
        calibration (Calibration | None): Previously fitted model; None fits this round retrospectively.
        quantization (float): Assumed coordinate rounding interval in pixels for residual interpretation.
        figures (tuple[str, ...]): Nonempty subset of supported figure filenames.
            Numerical reports and candidate-spin CSV are always retained.

    Returns:
        dict[str, object]: Metrics and artifact digests with fitting and measurement limits explicit.

    Raises:
        ValueError: If the round, quantization assumption or requested figure subset is invalid.
    """
    if not trajectory.complete or not math.isfinite(quantization) or not 0 < quantization <= 10:
        raise ValueError("Studies require a complete round and a positive bounded quantization interval")
    if (
        not figures
        or len(figures) != len(set(figures))
        or not set(figures) <= {"trajectory.png", "velocity.png", "acceleration.png", "timing.png", "residuals.png"}
    ):
        raise ValueError("Select a distinct nonempty subset of the supported motion figures")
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
    _LOGGER.info("Rendering %d per-round figures from %d retained positions", len(figures), len(motion))

    timing = timing_summary(trajectory)
    expected_sigma = quantization / math.sqrt(2)
    data = TrajectoryPlotData(
        trajectory,
        model,
        motion,
        impacts,
        residuals,
        prediction,
        palette,
        quantization,
        rounding_radius=motion_rounding_radius(trajectory, quantization=quantization),
    )

    # Charts read the same prepared evidence; the renderer owns final bytes and receipts.
    for name, draw in (
        ("trajectory.png", trajectory_chart),
        ("velocity.png", velocity_chart),
        ("acceleration.png", acceleration_chart),
        ("timing.png", timing_chart),
        ("residuals.png", residual_chart),
    ):
        if name in figures:
            artifacts[name] = save_figure(draw(data), output / name)

    np.savetxt(
        output / "ephemerides.csv",
        motion,
        delimiter=",",
        header="seconds,x_pixels,y_pixels,vx_pixels_per_second,vy_pixels_per_second,ax_pixels_per_second_squared,ay_pixels_per_second_squared",
        comments="",
    )
    spin_path = output / "candidate-spin.csv"
    spin_series = np.asarray(
        [
            (data.prediction_start_frame / trajectory.fps + index / prediction.fps, state.spin)
            for index, state in enumerate(prediction.states)
        ]
    )
    np.savetxt(spin_path, spin_series, delimiter=",", header="seconds_since_launch,candidate_spin_radians_per_second", comments="")
    artifacts[spin_path.name] = hashlib.sha256(spin_path.read_bytes()).hexdigest()
    spin = SpinEvidence(
        False,
        "radians/second",
        prediction.states[0].spin,
        max(abs(state.spin) for state in prediction.states),
        data.prediction_start_frame,
        spin_path.name,
    )
    rms = float(np.sqrt(np.mean(residuals[:, 1:] ** 2))) if len(residuals) else None
    renderer_inputs = source_digests(
        (
            "visualization/trajectories/rendering.py",
            "visualization/trajectories/charts.py",
            "visualization/trajectories/records.py",
            "visualization/style.py",
            "visualization/provenance.py",
            "trajectories/records.py",
            "trajectories/kinematics.py",
            "trajectories/uncertainty.py",
            "visualization/uncertainty.py",
            "game/board.py",
            "physics/engine.py",
            "physics/parameters.py",
            "physics/records.py",
            "physics/observations.py",
            "physics/calibration/records.py",
            "physics/calibration/geometry.py",
            "physics/calibration/impacts.py",
            "physics/calibration/diagnostics.py",
            "physics/calibration/fitting.py",
        )
    )
    report: dict[str, object] = {
        "round_id": trajectory.round_id,
        "source": trajectory.source,
        "complete": trajectory.complete,
        "bottom_contact_evidence": bottom_contact(trajectory.samples, trajectory.board),
        "input_sha256": hashlib.sha256(source).hexdigest(),
        "renderer_sha256": renderer_inputs["visualization/trajectories/rendering.py"],
        "renderer_inputs": renderer_inputs,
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
        "measurement_uncertainty": {
            "coordinate_rounding_step_pixels": quantization,
            "method": "Independent coordinate boxes propagated through the exact sparse first/second finite-difference stencils.",
            "scope": "Measurement sensitivity, not statistical confidence or an enclosure of model, hidden-force or timing error.",
            "statistical_motion_error": "Unavailable: no independent calibrated continuous-motion ground truth is retained.",
        },
        "spin": cattrs.unstructure(spin),
        "artifacts": artifacts,
    }
    (output / "study.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _LOGGER.info("Saved %d figures, ephemerides, candidate spin, collision evidence and a source-bound report", len(figures))
    return report
