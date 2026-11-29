"""
Expose the supported command entrypoint and player configuration resolver.
"""

from __future__ import annotations

from bouncemarket.cli.app import main
from bouncemarket.cli.configuration import player_config

__all__ = ["main", "player_config"]
