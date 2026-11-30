"""
Expose the shared pull leaf through a lightweight standalone module.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from bouncemarket.cli.app import run
from bouncemarket.cli.commands.history_cache import configure_pull
from bouncemarket.cli.parser import configure_globals

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """
    Execute cached acquisition with the root command's parsing and audit contract.

    Args:
        argv (Sequence[str] | None): Explicit arguments or process arguments by default.

    Returns:
        int: Shared pull result, including explicit partial completion status one.
    """
    parser = argparse.ArgumentParser(description="Pull known public replay IDs into complete-drop SQLite tarballs.")
    configure_globals(parser)
    configure_pull(parser)
    parser.set_defaults(command="history pull")
    return run(parser, argv)


if __name__ == "__main__":
    raise SystemExit(main())
