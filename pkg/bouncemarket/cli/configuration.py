"""
Validate CLI configuration from the central process input snapshot.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from bouncemarket import env

if TYPE_CHECKING:
    from bouncemarket.game.models import PlayerConfig

__all__ = ["player_config"]


def _positive_integer(value: str) -> int:
    """
    Parse a positive thread count bounded for a local CPU workload.

    Args:
        value (str): Command-line integer text.

    Returns:
        int: A thread count between one and 64.

    Raises:
        argparse.ArgumentTypeError: If the value is not a bounded positive integer.
    """
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("use an integer from 1 to 64") from error
    if not 1 <= number <= 64:
        raise argparse.ArgumentTypeError("use an integer from 1 to 64")
    return number


def player_config(arguments: argparse.Namespace) -> PlayerConfig:
    """
    Resolve the existing player credential from the central process snapshot.

    Args:
        arguments (argparse.Namespace): Parsed explicit server origin.

    Returns:
        PlayerConfig: Validated origin and credential, without logging the identifier.

    Raises:
        GameError: If the player credential is absent or invalid.
    """
    from bouncemarket.exceptions import GameError
    from bouncemarket.game.models import PlayerConfig

    player_id = env.get("BOUNCEMARKET_PLAYER_ID")
    if player_id is not None:
        if not player_id:
            raise GameError("BOUNCEMARKET_PLAYER_ID is explicitly empty")
        return PlayerConfig(arguments.base_url, player_id)
    key_path = getattr(arguments, "player_key", None)
    if key_path is None and "BOUNCEMARKET_PLAYER_KEY" in env:
        # An explicitly empty configured credential must fail rather than silently selecting the local fallback.
        key_path = env["BOUNCEMARKET_PLAYER_KEY"]
        if not key_path:
            raise GameError("BOUNCEMARKET_PLAYER_KEY is explicitly empty")
    if key_path is None:
        key_path = getattr(arguments, "default_player_key", None)
    if key_path:
        from bouncemarket.game.player_key import load_player_key

        return load_player_key(Path(key_path), arguments.base_url)
    raise GameError("Supply BOUNCEMARKET_PLAYER_ID or select an encrypted generated identity with --player-key")
