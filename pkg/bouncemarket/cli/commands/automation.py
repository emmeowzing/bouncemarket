"""
Declare explicit bounded game-point automation with the portable default model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Load fixed CPU weights and execute only the explicitly authorized order and game-point budgets.

    Args:
        arguments (argparse.Namespace): Existing player, fixed model, explicit point/order limits and bounded capture output.

    Returns:
        int: Zero after the bounded session; unknown order outcomes propagate without retry.
    """
    import torch

    from bouncemarket.cli.configuration import player_config
    from bouncemarket.game.automation import AutomaticBuyer
    from bouncemarket.game.capture import capture_rounds
    from bouncemarket.learning.artifacts import load_model

    torch.set_num_threads(1)
    model, _ = load_model(arguments.model)
    buyer = AutomaticBuyer(player_config(arguments), model, arguments.max_orders, arguments.max_points, arguments.minimum_edge)
    complete = capture_rounds(
        buyer.config,
        arguments.output,
        rounds=arguments.rounds,
        seconds=arguments.seconds,
        on_market=buyer.observe,
    )
    print(json.dumps({"complete_rounds": complete, "order_attempts": buyer.orders, "worst_case_points_reserved": buyer.orders}))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register automation only behind an explicit command and mandatory spend limits.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Existing root registry.

    Returns:
        None: Adds a lazy command that can spend the selected existing player's game points when invoked.
    """
    command = commands.add_parser("auto-bet", help="explicitly authorize bounded one-share game-point orders using the selected CPU model")
    command.add_argument("--base-url", required=True)
    command.add_argument("--player-key", type=Path)
    command.add_argument("--model", type=Path, help="portable JSON weights; defaults to the packaged selected model")
    command.add_argument("--max-orders", type=int, required=True)
    command.add_argument("--max-points", type=float, required=True, help="worst-case budget reserving one full point per attempt")
    command.add_argument("--minimum-edge", type=float, default=0.05)
    command.add_argument("--rounds", type=int, default=3)
    command.add_argument("--seconds", type=float, default=180)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(handler=_run)
