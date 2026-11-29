"""
Configure explicit-prefix physical and neural forecasts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cattrs

from bouncemarket.cli.output import _save_report
from bouncemarket.physics.calibration.serialization import load_calibration

__all__ = ["configure"]


def _predict(arguments: argparse.Namespace) -> int:
    """
    Forecast a collision path and optional learned outcome from an explicit observation prefix.

    Args:
        arguments (argparse.Namespace): Example, cutoff frame, prior physical fit, optional CPU model, and horizon.

    Returns:
        int: Zero after a source-cutoff-bound forecast is emitted.

    Raises:
        ValueError: If the cutoff is outside the measured path.
    """
    from bouncemarket.physics.engine import trace_ball
    from bouncemarket.physics.observations import prefix_state
    from bouncemarket.trajectories.serialization import load_trajectory

    trajectory = load_trajectory(arguments.input)
    if not 2 <= arguments.frame <= trajectory.samples[-1].frame:
        raise ValueError("Select an observed forecast frame from 2 through the last measured frame")
    calibration = load_calibration(arguments.parameters)
    trace = trace_ball(
        trajectory.board, prefix_state(trajectory, arguments.frame), calibration.parameters, frames=arguments.horizon, fps=trajectory.fps
    )
    report: dict[str, object] = {
        "round_id": trajectory.round_id,
        "observed_until_frame": arguments.frame,
        "physical_fit_contains_this_round": trajectory.round_id in calibration.training_rounds,
        "unidentified": list(calibration.unidentified),
        "prediction": cattrs.unstructure(trace),
    }
    if arguments.model is not None:
        from bouncemarket.studies.live.predictors import neural_method

        method = neural_method(arguments.model, key="selected")
        value = method.predict(trajectory, arguments.frame)
        report["probability_right"] = value.probability_right
        report["forecast_unavailable_reason"] = value.unavailable_reason
        report["classifier_training_contains_this_round"] = trajectory.round_id in method.training_ids
        if value.hypotheses is not None:
            report["native_hypotheses"] = cattrs.unstructure(value.hypotheses)
    if arguments.ensemble:
        from bouncemarket.physics.ensemble import forecast_ensemble

        report["uncertainty"] = forecast_ensemble(
            trajectory,
            arguments.frame,
            calibration.parameters,
            members=arguments.ensemble,
            frames=arguments.horizon,
            quantization=arguments.quantization,
            process_noise=arguments.process_noise,
            seed=arguments.seed,
        )
    _save_report(report, arguments.output)
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    predict = commands.add_parser("predict", help="forecast from initial or later observed prefix frames")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--frame", type=int, required=True)
    predict.add_argument("--parameters", type=Path, required=True)
    predict.add_argument("--model", type=Path)
    predict.add_argument("--horizon", type=int, default=1800)
    predict.add_argument("--output", type=Path)
    predict.add_argument("--ensemble", type=int, default=0, help="optional 2-128 member uncertainty forecast")
    predict.add_argument("--quantization", type=float, default=0.1)
    predict.add_argument("--process-noise", type=float, default=0.0)
    predict.add_argument("--seed", type=int, default=7)
    predict.set_defaults(handler=_predict)
