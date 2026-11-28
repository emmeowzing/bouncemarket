"""
Separate lateral-force drift from restitution and friction around the first measured contact.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
from attrs import evolve

from bouncemarket.physics.engine import trace_ball
from bouncemarket.physics.observations import prefix_state
from bouncemarket.trajectories.kinematics import ephemerides
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from bouncemarket.physics.parameters import PhysicsParameters
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["render_contact_study"]


def render_contact_study(trajectory: Trajectory, parameters: PhysicsParameters, output: Path) -> dict[str, object]:
    """
    Compare the original candidate, zero lateral force and contact-material alternatives on one recorded drop.

    Args:
        trajectory (Trajectory): Complete measured round, retained as independent evidence.
        parameters (PhysicsParameters): Original fixed calibration, preserved as the comparison baseline.
        output (Path): New named diagnostic study with plots beside a data directory.

    Returns:
        dict[str, object]: Before-contact drift, local fit/validation errors and explicit spin/friction limits.

    Raises:
        ValueError: If the round lacks a measurable contact change or output already exists.
    """
    if (output / "data/contact-study.json").exists():
        raise ValueError("Choose a new first-contact diagnostic report")
    output.mkdir(parents=True, exist_ok=True)
    (output / "data").mkdir(exist_ok=True)
    motion = ephemerides(trajectory)
    changes = np.linalg.norm(np.diff(motion[:, 3:5], axis=0), axis=1)
    candidates = np.flatnonzero(changes > 80)
    if not len(candidates):
        raise ValueError("No sufficiently resolved contact velocity change was observed")
    contact = int(candidates[0] + 1)
    end = min(len(motion) - 1, contact + 36)
    initial = prefix_state(trajectory, 2)
    neutral = evolve(parameters, horizontal_acceleration=0.0)
    scenarios = (
        ("Original fitted forcing", parameters),
        ("Zero lateral forcing", neutral),
        ("Zero lateral forcing; restitution 0.85", evolve(neutral, pin_restitution=0.85)),
    )
    artifacts = {}
    figure, axes = create_figure(
        "First-contact model diagnosis", "Does the mismatch come from launch drift, rebound strength or contact friction?", rows=3
    )
    axes[0].plot(motion[: end + 1, 1], motion[: end + 1, 2], color=theme().foreground, label="Measured path")
    axes[1].plot(motion[: end + 1, 0], motion[: end + 1, 1], color=theme().foreground, label="Measured x")
    axes[2].plot(motion[: end + 1, 0], np.linalg.norm(motion[: end + 1, 3:5], axis=1), color=theme().foreground, label="Measured speed")
    diagnostics = []
    for index, (label, coefficients) in enumerate(scenarios):
        trace = trace_ball(trajectory.board, initial, coefficients, frames=end - 2, fps=trajectory.fps)
        positions = np.asarray([(state.x, state.y) for state in trace.states])
        velocities = np.asarray([(state.vx, state.vy) for state in trace.states])
        times = (np.arange(len(positions)) + 2) / trajectory.fps
        color = theme().colors[index]
        axes[0].plot(positions[:, 0], positions[:, 1], color=color, linestyle="--", label=label)
        axes[1].plot(times, positions[:, 0], color=color, linestyle="--", label=label)
        axes[2].plot(times, np.linalg.norm(velocities, axis=1), color=color, linestyle="--", label=label)
        compare = min(len(positions), len(motion) - 2)
        error = positions[:compare] - motion[2 : compare + 2, 1:3]
        diagnostics.append(
            {
                "label": label,
                "parameters": cattrs.unstructure(coefficients),
                "precontact_rmse_pixels": float(np.sqrt(np.mean(error[: max(1, contact - 4)] ** 2))),
                "comparison_rmse_pixels": float(np.sqrt(np.mean(error**2))),
            }
        )
    axes[0].set(xlabel="x (pixels)", ylabel="y (pixels)", ylim=(float(motion[: end + 1, 2].max()) + 20, 0))
    axes[1].set(xlabel="Time since launch (seconds)", ylabel="Horizontal center x (pixels)")
    axes[2].set(xlabel="Time since launch (seconds)", ylabel="Speed (pixels/second)")
    for axis in axes:
        axis.legend(fontsize=7)
    artifacts["first-contact.png"] = save_figure(figure, output / "first-contact.png")
    restitution = (0.55, parameters.pin_restitution, 0.75, 0.85, 0.95)
    friction = (0.0, 0.2, 0.5)
    losses = np.zeros((len(friction), len(restitution)))
    results = []
    # Restart close to the impact so launch integration error cannot choose the material hypothesis.
    material_start = max(2, contact - 6)
    material_initial = prefix_state(trajectory, material_start)
    for row, coefficient in enumerate(friction):
        for column, bounce in enumerate(restitution):
            candidate = evolve(neutral, pin_restitution=bounce, friction=coefficient)
            trace = trace_ball(trajectory.board, material_initial, candidate, frames=end - material_start, fps=trajectory.fps)
            positions = np.asarray([(state.x, state.y) for state in trace.states])
            count = min(len(positions), len(motion) - material_start)
            error = positions[:count] - motion[material_start : count + material_start, 1:3]
            start, stop = max(0, contact - 4 - material_start), min(count, contact + 10 - material_start)
            fit_error = float(np.sqrt(np.mean(error[start:stop] ** 2)))
            following = error[stop : min(count, stop + 20)]
            validation = float(np.sqrt(np.mean(following**2))) if len(following) else None
            losses[row, column] = fit_error
            results.append(
                {
                    "pin_restitution": bounce,
                    "friction": coefficient,
                    "effective_contact_friction": coefficient**2,
                    "fit_rmse_pixels": fit_error,
                    "following_window_rmse_pixels": validation,
                    "maximum_simulated_spin": max(abs(state.spin) for state in trace.states),
                }
            )
    figure, (axis,) = create_figure(
        "Restitution and friction sensitivity", "Which material hypotheses match the first contact, before checking the following window?"
    )
    field = axis.imshow(losses, origin="lower", aspect="auto", cmap="YlOrRd")
    axis.set_xticks(range(len(restitution)), [f"{value:.2f}" for value in restitution])
    axis.set_yticks(range(len(friction)), [f"{value:.2f}" for value in friction])
    axis.set(xlabel="Pin restitution", ylabel="Assigned shape friction; effective coefficient is its square")
    figure.colorbar(field, ax=axis, label="Local position RMSE (pixels)")
    artifacts["contact-sensitivity.png"] = save_figure(figure, output / "contact-sensitivity.png")
    report: dict[str, object] = {
        "round_id": trajectory.round_id,
        "first_velocity_change_frame": contact,
        "material_comparison_restart_frame": material_start,
        "original_horizontal_acceleration": parameters.horizontal_acceleration,
        "measured_initial_horizontal_span_pixels": float(np.ptp(motion[: contact - 2, 1])),
        "scenarios": diagnostics,
        "material_grid": results,
        "artifacts": {f"../{key}": value for key, value in artifacts.items()},
        "limits": "The local contact window is retrospective fitting, not independent generalization evidence. "
        "The following window is reported separately. Position-only evidence does not uniquely identify spin or friction. "
        "The force comparison changes one lateral term at a time; no extra damping is silently inserted.",
    }
    with (output / "data/contact-study.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    logging.info("Completed first-contact force and material comparison at frame %d", contact)
    return report
