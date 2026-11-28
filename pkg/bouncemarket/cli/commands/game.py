"""
Configure public board reads and explicitly selected player actions.
"""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path
from typing import Literal

from rich.console import Console

from bouncemarket.cli.configuration import player_config

__all__ = ["configure_board", "configure_orders"]


def _board(arguments: argparse.Namespace) -> int:
    """
    Read public geometry without joining a player stream.

    Args:
        arguments (argparse.Namespace): Parsed explicit server origin.

    Returns:
        int: Zero after writing validated geometry to stdout.
    """
    import cattrs

    from bouncemarket.game.board import fetch_board

    print(json.dumps(cattrs.unstructure(fetch_board(arguments.base_url)), indent=2, allow_nan=False))
    return 0


def _buy(arguments: argparse.Namespace) -> int:
    """
    Submit one explicit user-selected game-points order.

    Args:
        arguments (argparse.Namespace): Origin and selected side.

    Returns:
        int: Zero when the server accepts the order.
    """
    from bouncemarket.game.client import buy_share

    buy_share(player_config(arguments), arguments.side)
    print(json.dumps({"accepted": True, "side": arguments.side}))
    return 0


def _play(arguments: argparse.Namespace) -> int:
    """
    Refresh public state and prompt before each individual player action.

    Args:
        arguments (argparse.Namespace): Explicit server origin.

    Returns:
        int: Zero when the player quits.
    """
    from bouncemarket.game.client import buy_share, watch_game

    config = player_config(arguments)
    console = Console()
    while True:
        with closing(watch_game(config, events=1, seconds=10)) as stream:
            state = next(stream, None)
        if state is None:
            console.print("No public update arrived. Refresh to try again.")
        else:
            costs = state.costs if state.costs is not None else state.prices
            console.print(
                f"Trading {'open' if state.betting_open else 'closed'} | one share: left {costs.left:.3f}, right {costs.right:.3f}"
            )
        action = console.input("Buy one share [left/right], [r]efresh, or [q]uit: ").strip().lower()
        if action in {"q", "quit"}:
            return 0
        if action in {"left", "right"}:
            side: Literal["left", "right"] = "left" if action == "left" else "right"
            buy_share(config, side)
            console.print("Server accepted one share.")


def configure_board(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    board = commands.add_parser("board", help="read public board geometry")
    board.add_argument("--base-url", required=True, help="explicit HTTPS game origin")
    board.set_defaults(handler=_board)


def configure_orders(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    buy = commands.add_parser("buy", help="submit exactly one explicit game-points share order")
    buy.add_argument("--base-url", required=True)
    buy.add_argument("--player-key", type=Path)
    buy.add_argument("side", choices=["left", "right"])
    buy.set_defaults(handler=_buy)
    play = commands.add_parser("play", help="interactively refresh the market and choose one-share orders")
    play.add_argument("--base-url", required=True)
    play.add_argument("--player-key", type=Path)
    play.set_defaults(handler=_play)
