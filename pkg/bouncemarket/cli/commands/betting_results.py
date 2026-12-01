"""
Expose read-only live betting diagnostics with the same parser declarations in root and standalone execution.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

__all__ = ["configure", "main"]


def _arguments(parser: argparse.ArgumentParser) -> None:
    """
    Declare one source-bound query without account, collection or transport options.

    Args:
        parser (argparse.ArgumentParser): Owning leaf parser.

    Returns:
        None: Adds only local evidence and optional digest validation inputs.
    """
    parser.add_argument("--input", type=Path, required=True, help="private live session directory or automation-events.jsonl")
    parser.add_argument("--expected-sha256", help="require the exact retained input digest, such as a completed job receipt")
    parser.set_defaults(handler=_run)


def _run(arguments: argparse.Namespace) -> int:
    """
    Print attributable execution yield separately from the last-open-forecast metric.

    Args:
        arguments (argparse.Namespace): Parsed local input, source-byte bound and optional expected digest.

    Returns:
        int: Zero after emitting numerical JSON without account or round identities.

    Raises:
        ValueError: If supplied evidence or its expected source digest is invalid.
    """
    from attrs import asdict

    from bouncemarket.game.betting_report import read_betting_report

    report = read_betting_report(arguments.input, max_bytes=arguments.dataset_byte_budget)
    if arguments.expected_sha256 is not None and arguments.expected_sha256 != report.source_sha256:
        raise ValueError("Betting report input differs from the expected retained source digest")
    print(json.dumps(asdict(report), indent=2, allow_nan=False))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Mount the read-only execution query while keeping scientific imports out of help.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Root command collection.

    Returns:
        None: Registers the selected local reporting handler.
    """
    _arguments(commands.add_parser("betting-results", help="query actual bet-time quality and net points per settled round"))


def main() -> int:
    """
    Run the shared reporting leaf independently during a source-frozen live experiment.

    Returns:
        int: Selected read-only handler status.
    """
    from bouncemarket.cli.parser import configure_globals

    parser = argparse.ArgumentParser(description=__doc__)
    configure_globals(parser)
    _arguments(parser)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    try:
        return _run(arguments)
    except ValueError as error:
        logging.error("Betting report rejected: %s", error)
        return 2
    except OSError:
        logging.error("Betting report input could not be read")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
