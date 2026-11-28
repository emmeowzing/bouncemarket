"""
Configure trajectory diagnostics and held-out physical calibration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory
from bouncemarket.cli.output import _save_report
from bouncemarket.physics.calibration.serialization import load_calibration

__all__ = ["configure"]


def _analyze(arguments: argparse.Namespace) -> int:
    """
    Render independent optional studies from one path or a stored dataset.

    Args:
        arguments (argparse.Namespace): Round/dataset input, output directory, and optional prior fit.

    Returns:
        int: Zero after all selected per-round outputs are written.
    """
    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.trajectories.serialization import load_trajectory
    from bouncemarket.visualization.trajectories import render_study

    model = load_calibration(arguments.parameters) if arguments.parameters is not None else None
    rounds = (
        (load_trajectory(arguments.input),)
        if arguments.input is not None
        else combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget)
    )
    for trajectory in rounds:
        destination = arguments.output if arguments.input is not None else arguments.output / trajectory.round_id
        render_study(trajectory, destination, calibration=model, quantization=arguments.quantization)
    print(json.dumps({"round_studies": len(rounds)}))
    return 0


def _fit(arguments: argparse.Namespace) -> int:
    """
    Fit physical coefficients with an explicit whole-round evaluation boundary.

    Args:
        arguments (argparse.Namespace): Single-round or dataset input, partition seed, and new report path.

    Returns:
        int: Zero after fitting and retaining its exact example identities.
    """
    from bouncemarket.learning.datasets import combine_datasets, split_rounds
    from bouncemarket.physics.calibration.diagnostics import flight_residuals
    from bouncemarket.physics.calibration.fitting import calibrate
    from bouncemarket.trajectories.serialization import load_trajectory

    training: tuple[Trajectory, ...]
    testing: tuple[Trajectory, ...]
    if arguments.input is not None:
        training, testing = (load_trajectory(arguments.input),), ()
    else:
        training, testing = split_rounds(
            combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget),
            arguments.seed,
            required_training_ids=tuple(arguments.required_training_id or ()),
        )
    calibration = calibrate(training)
    evaluation = []
    for trajectory in testing:
        residuals = flight_residuals(trajectory, calibration.parameters)
        evaluation.append(
            {
                "round_id": trajectory.round_id,
                "independent_flight_triplets": len(residuals),
                "position_rmse_pixels": float((residuals[:, 1:] ** 2).mean() ** 0.5) if len(residuals) else None,
            }
        )
    _save_report({"calibration": cattrs.unstructure(calibration), "held_out_rounds": evaluation}, arguments.output)
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    for name, handler, description in (
        ("analyze", _analyze, "render per-round trajectory, velocity, acceleration, timing, and noise studies"),
        ("fit", _fit, "fit physical coefficients from separate complete examples"),
    ):
        command = commands.add_parser(name, help=description)
        inputs = command.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--input", type=Path)
        inputs.add_argument("--dataset", type=Path, action="append")
        command.add_argument("--output", type=Path, required=True)
        command.set_defaults(handler=handler)
        if name == "analyze":
            command.add_argument("--parameters", type=Path)
            command.add_argument("--quantization", type=float, default=0.1)
        else:
            command.add_argument("--seed", type=int, default=7)
            command.add_argument("--required-training-id", action="append", help="development round retained in physical fitting")
