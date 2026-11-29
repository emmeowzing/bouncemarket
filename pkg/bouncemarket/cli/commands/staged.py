"""
Declare a bounded prequential learning campaign and explicit portable model export.
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from importlib.resources import as_file, files
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Freeze initial validation, score fresh stages and retain selected weights without placing orders.

    Args:
        arguments (argparse.Namespace): Explicit observer, source cohorts, stage limits, export path and signed checkpoint option.

    Returns:
        int: Zero only when the requested fresh complete-drop count is attained.
    """
    import torch

    from bouncemarket.cli.configuration import player_config
    from bouncemarket.studies.live.staged import run_staged_study

    torch.set_num_threads(1)
    with ExitStack() as stack:
        baseline = arguments.baseline_model
        if baseline is None:
            baseline = stack.enter_context(as_file(files("bouncemarket").joinpath("assets/default-model.json")))
        report = run_staged_study(
            player_config(arguments),
            tuple(arguments.dataset),
            baseline,
            arguments.output,
            arguments.export_model,
            target=arguments.rounds,
            stage_size=arguments.stage_size,
            seconds_per_stage=arguments.seconds,
            epochs=arguments.epochs,
            seed=arguments.seed,
            commit_best=arguments.commit_best,
            max_bytes=arguments.dataset_byte_budget,
        )
    print(json.dumps({"complete_drops": report["complete_drops"], "target": report["target"], "orders_placed": 0}))
    return 0 if report["complete_drops"] == report["target"] else 1


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register lazy staged learning without importing neural or plotting runtimes for help.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Existing root command registry.

    Returns:
        None: Adds one bounded campaign command with explicit output and checkpoint ownership.
    """
    command = commands.add_parser("staged-study", help="score fresh drops before fitting and export fixed-validation-selected weights")
    command.add_argument("--base-url", required=True)
    command.add_argument("--player-key", type=Path)
    command.add_argument("--dataset", type=Path, action="append", required=True)
    command.add_argument("--baseline-model", type=Path, help="portable initial model; defaults to the packaged selected weights")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--export-model", type=Path, required=True, help="explicit portable default-model destination")
    command.add_argument("--rounds", type=int, default=50)
    command.add_argument("--stage-size", type=int, default=5)
    command.add_argument("--seconds", type=float, default=600, help="maximum connection time per stage")
    command.add_argument("--epochs", type=int, default=200)
    command.add_argument("--seed", type=int, default=7)
    command.add_argument(
        "--commit-best", action="store_true", help="sign a local checkpoint after every completed stage; requires a clean checkout"
    )
    command.set_defaults(handler=_run)
