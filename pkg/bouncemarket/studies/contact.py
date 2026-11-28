"""
Separate lateral-force drift from restitution and friction around the first measured contact.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
from attrs import evolve, frozen

from bouncemarket.physics.engine import trace_ball
from bouncemarket.physics.observations import prefix_state
from bouncemarket.trajectories.kinematics import ephemerides
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from bouncemarket.physics.parameters import PhysicsParameters
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["ContactMaterialTrial", "render_contact_grid", "render_contact_study"]


@frozen
class ContactMaterialTrial:
    """
    Retain one material hypothesis and its already measured diagnostic outcomes.

    Attributes:
        pin_restitution (float): Candidate normal restitution.
        friction (float): Assigned shape friction; the effective contact coefficient is its square.
        effective_contact_friction (float): Product of the ball and obstacle shape coefficients.
        fit_rmse_pixels (float): Local retrospective position discrepancy.
        following_window_rmse_pixels (float | None): Separate following-window discrepancy, absent without a complete window.
        maximum_simulated_spin (float): Peak absolute candidate angular velocity in radians per second.
    """

    pin_restitution: float
    friction: float
    effective_contact_friction: float
    fit_rmse_pixels: float
    following_window_rmse_pixels: float | None
    maximum_simulated_spin: float


def render_contact_grid(materials: tuple[ContactMaterialTrial, ...], path: Path) -> str:
    """
    Compare stored contact fit and spin without repeating physical simulations or material selection.

    Args:
        materials (tuple[ContactMaterialTrial, ...]): Original row-major material evaluations, including repeated restitution columns.
        path (Path): New exclusive PNG destination.

    Returns:
        str: Exact generated artifact digest.

    Raises:
        ValueError: If the retained material grid is empty, ragged or contains invalid measurements.
    """
    friction = tuple(dict.fromkeys(item.friction for item in materials))
    rows = tuple(tuple(item for item in materials if item.friction == coefficient) for coefficient in friction)
    if not rows or len(rows) > 64 or len(rows[0]) > 64:
        raise ValueError("A contact-spin view requires a complete retained material grid")
    restitution = tuple(item.pin_restitution for item in rows[0])
    if any(tuple(item.pin_restitution for item in row) != restitution for row in rows) or any(
        not math.isfinite(value) or value < 0 for item in materials for value in (item.fit_rmse_pixels, item.maximum_simulated_spin)
    ):
        raise ValueError("A contact-spin view requires consistent nonnegative retained grid measurements")
    losses = np.asarray([[item.fit_rmse_pixels for item in row] for row in rows])
    spins = np.asarray([[item.maximum_simulated_spin for item in row] for row in rows])
    figure, axes = create_figure(
        "Contact fit and candidate spin",
        "How do material assumptions change local fit error and modeled angular speed?",
        columns=2,
        footer_lines=1,
    )
    for axis, values, label in zip(axes, (losses, spins), ("Local position RMSE (pixels)", "Maximum |spin| (radians/second)"), strict=True):
        field = axis.imshow(values, origin="lower", aspect="auto", cmap="YlOrRd")
        axis.set_xticks(range(len(restitution)), [f"{value:.2f}" for value in restitution])
        axis.set_yticks(range(len(friction)), [f"{value:.2f}" for value in friction])
        axis.set(xlabel="Pin restitution", ylabel="Assigned shape friction")
        figure.colorbar(field, ax=axis, label=label)
    figure.text(
        0.1,
        0.035,
        "Effective contact friction is the square of the assigned value. Spin is simulated; rotation was not measured.",
        fontsize=9,
    )
    return save_figure(figure, path)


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
        "First-contact model diagnosis",
        "How do launch forcing and contact assumptions change linear motion and candidate spin?",
        rows=4,
        footer_lines=2,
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
        axes[3].plot(times, [state.spin for state in trace.states], color=color, linestyle="--", label=label)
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
    axes[3].set(xlabel="Time since launch (seconds)", ylabel="Candidate spin (radians/second)")
    for axis in axes:
        axis.legend(fontsize=7)
    figure.text(
        0.1,
        0.035,
        "Measured spin is unavailable from position-only captures. Candidate spin starts at zero.\n"
        "Angular velocity is a model state; a flat zero trace is an assumption-dependent simulation result.",
        fontsize=9,
    )
    artifacts["first-contact.png"] = save_figure(figure, output / "first-contact.png")
    restitution = (0.55, parameters.pin_restitution, 0.75, 0.85, 0.95)
    friction = (0.0, 0.2, 0.5)
    results = []
    # Restart close to the impact so launch integration error cannot choose the material hypothesis.
    material_start = max(2, contact - 6)
    material_initial = prefix_state(trajectory, material_start)
    for coefficient in friction:
        for bounce in restitution:
            candidate = evolve(neutral, pin_restitution=bounce, friction=coefficient)
            trace = trace_ball(trajectory.board, material_initial, candidate, frames=end - material_start, fps=trajectory.fps)
            positions = np.asarray([(state.x, state.y) for state in trace.states])
            count = min(len(positions), len(motion) - material_start)
            error = positions[:count] - motion[material_start : count + material_start, 1:3]
            start, stop = max(0, contact - 4 - material_start), min(count, contact + 10 - material_start)
            fit_error = float(np.sqrt(np.mean(error[start:stop] ** 2)))
            following = error[stop : min(count, stop + 20)]
            validation = float(np.sqrt(np.mean(following**2))) if len(following) else None
            results.append(
                ContactMaterialTrial(
                    bounce, coefficient, coefficient**2, fit_error, validation, max(abs(state.spin) for state in trace.states)
                )
            )
    artifacts["contact-sensitivity.png"] = render_contact_grid(tuple(results), output / "contact-sensitivity.png")
    report: dict[str, object] = {
        "round_id": trajectory.round_id,
        "first_velocity_change_frame": contact,
        "material_comparison_restart_frame": material_start,
        "original_horizontal_acceleration": parameters.horizontal_acceleration,
        "measured_initial_horizontal_span_pixels": float(np.ptp(motion[: contact - 2, 1])),
        "scenarios": diagnostics,
        "material_grid": cattrs.unstructure(results),
        "spin": {"measured": False, "units": "radians/second", "initial_radians_per_second": 0.0},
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
