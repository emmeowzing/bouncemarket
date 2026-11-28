"""
Configure stored motion replay and optional prediction traces.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _replay(arguments: argparse.Namespace) -> int:
    """
    Emit per-frame ephemerides and optional prefix predictions without placing orders.

    Args:
        arguments (argparse.Namespace): Stored round, frame stride, optional model, and optional plot directory.

    Returns:
        int: Zero after the independent round is replayed.

    Raises:
        ValueError: If the frame stride is nonpositive.
    """
    from bouncemarket.trajectories.kinematics import ephemerides
    from bouncemarket.trajectories.serialization import load_trajectory

    if arguments.every < 1:
        raise ValueError("Use a positive replay frame stride")
    trajectory = load_trajectory(arguments.input)
    motion = ephemerides(trajectory)
    model = None
    if arguments.model is not None:
        from bouncemarket.learning.artifacts import load_model

        model, _ = load_model(arguments.model)
    for index in range(0, len(motion), arguments.every):
        row = motion[index]
        frame = trajectory.samples[index].frame
        record: dict[str, object] = {
            "round_id": trajectory.round_id,
            "frame": frame,
            "seconds": float(row[0]),
            "x": float(row[1]),
            "y": float(row[2]),
            "vx": float(row[3]),
            "vy": float(row[4]),
            "ax": float(row[5]),
            "ay": float(row[6]),
            "derivatives": "retrospective finite differences within this round",
        }
        if model is not None and index >= 2:
            from bouncemarket.learning.inference import predict_probability

            record["probability_right"] = predict_probability(model, trajectory, frame)
        print(json.dumps(record, allow_nan=False))
    if arguments.plots is not None:
        from bouncemarket.visualization.trajectories import render_study

        render_study(trajectory, arguments.plots)
    if arguments.position_plot is not None:
        from bouncemarket.visualization.trajectories.rendering import render_position_plot

        render_position_plot(trajectory, arguments.position_plot)
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    replay = commands.add_parser("replay", help="replay stored motion and optional prefix forecasts frame by frame")
    replay.add_argument("--input", type=Path, required=True)
    replay.add_argument("--every", type=int, default=1)
    replay.add_argument("--model", type=Path)
    replay.add_argument("--plots", type=Path)
    replay.add_argument("--position-plot", type=Path, help="additional measured x/y versus time plot")
    replay.set_defaults(handler=_replay)
