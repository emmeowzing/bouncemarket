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
    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.studies.hybrid.predictor import is_hybrid_artifact
    from bouncemarket.studies.live.comparison import ComparisonRecorder
    from bouncemarket.studies.live.predictors import constant_method, neural_method, physical_method, server_method
    from bouncemarket.studies.live.recording import LiveRecorder

    if (
        arguments.rounds < 1
        or not math.isfinite(arguments.seconds)
        or not 1 <= arguments.seconds <= 3600
        or not 1 <= arguments.prediction_stride <= 3600
        or (arguments.parameters is None) != (not arguments.calibration_dataset)
        or (arguments.output.exists() and any(arguments.output.iterdir()))
    ):
        raise ValueError("Use a new live-study directory, a positive round target, and finite bounded time/cadence")
    torch.set_num_threads(1)
    config = player_config(arguments)
    comparison = bool(
        arguments.comparison_model
        or arguments.parameters
        or arguments.server_model
        or arguments.neutral_baseline
        or arguments.model is not None
        and is_hybrid_artifact(arguments.model)
    )
    methods = []
    if comparison:
        for path in (arguments.model, *(arguments.comparison_model or ())):
            methods.append(neural_method(path, key=path.stem.removeprefix("model-") if path is not None else "default"))
        if arguments.parameters is not None:
            development = combine_datasets(tuple(arguments.calibration_dataset), max_bytes=arguments.dataset_byte_budget)
            methods.append(physical_method(arguments.parameters, development, horizon=arguments.horizon))
        if arguments.server_model:
            methods.append(server_method())
        if arguments.neutral_baseline:
            methods.append(constant_method())
        if len({method.key for method in methods}) != len(methods):
            raise ValueError("Comparison model filenames must yield distinct method names")
    else:
        model, training_ids = load_model(arguments.model)
    arguments.output.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(arguments.output / "online-predictions.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    count = 0
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        recorder = (
            ComparisonRecorder(tuple(methods), stream, arguments.prediction_stride)
            if comparison
            else LiveRecorder(model, training_ids, stream, arguments.prediction_stride)
        )
        try:
            count = capture_rounds(
                config,
                arguments.output / "rounds",
                rounds=arguments.rounds,
                seconds=arguments.seconds,
                on_prefix=recorder.observe,
                on_round=recorder.settle,
                on_market=recorder.market_state if isinstance(recorder, ComparisonRecorder) else None,
                on_retire=recorder.retire if isinstance(recorder, ComparisonRecorder) else None,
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
    live = commands.add_parser("live-test", help="commit fixed neural or hybrid forecasts before independent live settlement")
    live.add_argument("--base-url", required=True)
    live.add_argument("--player-key", type=Path)
    live.add_argument("--model", type=Path, help="portable neural or hybrid JSON model; defaults to the packaged selected weights")
    live.add_argument("--comparison-model", type=Path, action="append", help="additional fixed NN model on the same live drops")
    live.add_argument("--parameters", type=Path, help="physical calibration fitted before this live sample")
    live.add_argument("--calibration-dataset", type=Path, action="append", help="original physical fitting records for overlap exclusion")
    live.add_argument("--horizon", type=int, default=1800)
    live.add_argument("--server-model", action="store_true", help="include conditional published-solver interval forecasts")
    live.add_argument("--neutral-baseline", action="store_true", help="include constant P(right)=0.50")
    live.add_argument("--output", type=Path, required=True)
    live.add_argument("--rounds", type=int, default=3)
    live.add_argument("--seconds", type=float, default=180)
    live.add_argument("--prediction-stride", type=int, default=15)
    live.set_defaults(handler=_live_test)
