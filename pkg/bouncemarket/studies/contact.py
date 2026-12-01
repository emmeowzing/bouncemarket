"""
Compare the upstream shared bounce coefficient around one measured contact.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
from attrs import evolve, frozen

from bouncemarket.physics.engine import trace_ball
from bouncemarket.physics.observations import prefix_state
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from bouncemarket.physics.parameters import PhysicsParameters
    from bouncemarket.trajectories.records import Trajectory

from bouncemarket.trajectories.kinematics import ephemerides

__all__ = ["BounceTrial", "render_contact_study"]


@frozen
class BounceTrial:
    """
    Retain a shared-bounce hypothesis and its local position discrepancies.

    Attributes:
        restitution (float): Shared pin, wall and divider bounce coefficient.
        fit_rmse_pixels (float): Retrospective position error across the contact window.
        following_window_rmse_pixels (float | None): Separate later-window error, absent without enough samples.
    """

    restitution: float
    fit_rmse_pixels: float
    following_window_rmse_pixels: float | None


def render_contact_study(trajectory: Trajectory, parameters: PhysicsParameters, output: Path) -> dict[str, object]:
    """
    Replay five upstream bounce hypotheses from the same measured precontact state.

    Args:
        trajectory (Trajectory): Original measured drop, kept caller-owned.
        parameters (PhysicsParameters): Frozen gravity, shared bounce and pin-nudge inputs.
        output (Path): Unused named study directory.

    Returns:
        dict[str, object]: Restart frame, shared-bounce trials, limits and exact plot digests.

    Raises:
        ValueError: If a contact is unresolved or the destination already contains a report.
    """
    if (output / "data/contact-study.json").exists():
        raise ValueError("Choose a new first-contact diagnostic report")
    motion = ephemerides(trajectory)
    candidates = np.flatnonzero(np.linalg.norm(np.diff(motion[:, 3:5], axis=0), axis=1) > 80)
    if not len(candidates):
        raise ValueError("No sufficiently resolved contact velocity change was observed")
    contact = int(candidates[0] + 1)
    restart = max(2, contact - 6)
    end = min(len(motion) - 1, contact + 36)
    output.mkdir(parents=True, exist_ok=True)
    (output / "data").mkdir(exist_ok=True)
    figure, axes = create_figure(
        "First-contact shared-bounce comparison",
        "How does the upstream bounce coefficient change the next measured contact window?",
        rows=2,
        footer_lines=1,
    )
    axes[0].plot(motion[restart : end + 1, 1], motion[restart : end + 1, 2], color=theme().foreground, label="Observed path")
    trials = []

    # All hypotheses share the same prefix, gravity, future draw seed and upstream contact law.
    for index, bounce in enumerate((0.55, parameters.restitution, 0.75, 0.85, 0.95)):
        trace = trace_ball(
            trajectory.board,
            prefix_state(trajectory, restart),
            evolve(parameters, restitution=bounce),
            frames=end - restart,
            fps=trajectory.fps,
        )
        positions = np.asarray([(state.x, state.y) for state in trace.states])
        count = min(len(positions), len(motion) - restart)
        error = positions[:count] - motion[restart : restart + count, 1:3]
        start = max(0, contact - restart - 5)
        stop = min(count, contact - restart + 10)
        following = error[stop : min(count, stop + 20)]
        trials.append(
            BounceTrial(
                bounce,
                float(np.sqrt(np.mean(error[start:stop] ** 2))),
                float(np.sqrt(np.mean(following**2))) if len(following) else None,
            )
        )
        axes[0].plot(
            positions[:, 0], positions[:, 1], "--", color=theme().colors[index % len(theme().colors)], label=f"Bounce {bounce:.3f}"
        )
    axes[0].set(xlabel="x (pixels)", ylabel="y (pixels, downward)", ylim=(float(motion[: end + 1, 2].max()) + 20, 0))
    axes[0].legend(fontsize=7)
    axes[1].bar(range(len(trials)), [trial.fit_rmse_pixels for trial in trials], color=theme().colors[0])
    axes[1].set_xticks(range(len(trials)), [f"{trial.restitution:.3f}" for trial in trials])
    axes[1].set(xlabel="Shared bounce coefficient", ylabel="Local position RMSE (pixels)")
    figure.text(
        0.1, 0.03, "Retrospective local sensitivity; a fixed future nudge seed does not reconstruct the original hidden draws.", fontsize=8
    )
    digest = save_figure(figure, output / "first-contact.png")
    report: dict[str, object] = {
        "round_id": trajectory.round_id,
        "first_velocity_change_frame": contact,
        "comparison_restart_frame": restart,
        "parameters": cattrs.unstructure(parameters),
        "future_nudge_seed": 0,
        "bounce_trials": cattrs.unstructure(trials),
        "artifacts": {"../first-contact.png": digest},
        "limits": "Retrospective local sensitivity, not independent prediction evidence. All contacts use one shared bounce coefficient.",
    }
    with (output / "data/contact-study.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    logging.info("Completed upstream shared-bounce comparison at frame %d", contact)
    return report
