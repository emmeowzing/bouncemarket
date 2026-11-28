"""
Configure encrypted retraceable observer input generation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bouncemarket import env

__all__ = ["configure"]


def _player_key(arguments: argparse.Namespace) -> int:
    """
    Encrypt recoverable inputs for a username-keyed pseudonymous observer.

    Args:
        arguments (argparse.Namespace): Explicit origin, username, recipient fingerprint, and new encrypted destination.

    Returns:
        int: Zero after encrypted inputs are saved without emitting the bearer UUID.
    """
    from bouncemarket.game.player_key import create_player_key

    create_player_key(
        arguments.base_url, arguments.username, arguments.output, arguments.recipient, salt=env.get("BOUNCEMARKET_PLAYER_SALT")
    )
    print(json.dumps({"created": True, "derivation": "username + origin + secret salt; HMAC-SHA256 then UUIDv5"}))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    key = commands.add_parser("player-key", help="generate encrypted retraceable inputs for a new username-keyed observer")
    key.add_argument("--base-url", required=True)
    key.add_argument("--username", required=True)
    key.add_argument("--recipient", required=True, help="existing trusted GnuPG public-key fingerprint")
    key.add_argument("--output", type=Path, required=True)
    key.set_defaults(handler=_player_key)
