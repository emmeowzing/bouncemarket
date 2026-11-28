"""
Configure fixed-model live forecast commitment and later scoring.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

__all__ = ["configure"]


def _live_test(arguments: argparse.Namespace) -> int:
    """
    Commit fixed-model forecasts during a small live capture and evaluate after settlement.

    Args:
        arguments (argparse.Namespace): Model, observer, count/time limits, cadence, and new output directory.

    Returns:
        int: Zero when the requested complete live examples are captured, otherwise one.

    Raises:
        ValueError: If the selected output or prediction cadence is invalid.
    """
    import torch

    from bouncemarket.cli.configuration import player_config
    from bouncemarket.game.capture import capture_rounds
    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.studies.live.recording import LiveRecorder

    if (
        arguments.rounds < 1
        or not math.isfinite(arguments.seconds)
        or not 1 <= arguments.seconds <= 3600
        or not 1 <= arguments.prediction_stride <= 3600
        or (arguments.output.exists() and any(arguments.output.iterdir()))
    ):
        raise ValueError("Use a new live-study directory, a positive round target, and finite bounded time/cadence")
    torch.set_num_threads(1)
    config = player_config(arguments)
    model, training_ids = load_model(arguments.model)
    arguments.output.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(arguments.output / "online-predictions.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    count = 0
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        recorder = LiveRecorder(model, training_ids, stream, arguments.prediction_stride)
        try:
            count = capture_rounds(
                config,
                arguments.output / "rounds",
                rounds=arguments.rounds,
                seconds=arguments.seconds,
                on_prefix=recorder.observe,
                on_round=recorder.settle,
            )
        finally:
            recorder.report(arguments.output)
    print(json.dumps({"complete_live_rounds": count, "target_rounds": arguments.rounds, "online_study_written": True}))
    return 0 if count >= arguments.rounds else 1


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    live = commands.add_parser("live-test", help="commit NN forecasts before settlement for a small number of live drops")
    live.add_argument("--base-url", required=True)
    live.add_argument("--player-key", type=Path)
    live.add_argument("--model", type=Path, required=True)
    live.add_argument("--output", type=Path, required=True)
    live.add_argument("--rounds", type=int, default=3)
    live.add_argument("--seconds", type=float, default=180)
    live.add_argument("--prediction-stride", type=int, default=15)
    live.set_defaults(handler=_live_test)
