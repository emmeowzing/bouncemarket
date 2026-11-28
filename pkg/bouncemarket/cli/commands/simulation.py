"""
Configure bounded synthetic trajectory dataset generation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _simulate(arguments: argparse.Namespace) -> int:
    """
    Generate offline rounds with known force and noise truth for pipeline studies.

    Args:
        arguments (argparse.Namespace): New dataset output, optional board, seeds, and noise levels.

    Returns:
        int: Zero after the synthetic dataset is retained.
    """
    from importlib.resources import files

    from bouncemarket.game.board import parse_board
    from bouncemarket.physics.simulation import simulate_dataset

    board_data = (
        arguments.board.read_text(encoding="utf-8")
        if arguments.board is not None
        else files("bouncemarket").joinpath("assets/demo-board.json").read_text(encoding="utf-8")
    )
    rounds = simulate_dataset(
        parse_board(json.loads(board_data)),
        arguments.output,
        rounds=arguments.rounds,
        seed=arguments.seed,
        measurement_noise=arguments.measurement_noise,
        process_noise=arguments.process_noise,
        quantization=arguments.quantization,
    )
    print(
        json.dumps({"examples": len(rounds), "complete_rounds": sum(trajectory.complete for trajectory in rounds), "source": "synthetic"})
    )
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    simulate = commands.add_parser("simulate", help="generate CPU rounds with declared force and noise truth")
    simulate.add_argument("--output", type=Path, required=True)
    simulate.add_argument("--board", type=Path)
    simulate.add_argument("--rounds", type=int, default=8)
    simulate.add_argument("--seed", type=int, default=7)
    simulate.add_argument("--measurement-noise", type=float, default=0.0)
    simulate.add_argument("--process-noise", type=float, default=0.0)
    simulate.add_argument("--quantization", type=float, default=0.1)
    simulate.set_defaults(handler=_simulate)
