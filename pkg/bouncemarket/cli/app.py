"""
Own parse-once dispatch, audit logging, cancellation, and CLI exit status.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence

import httpx
from rich.console import Console
from rich.logging import RichHandler

from bouncemarket import env
from bouncemarket.cli.parser import build_parser

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    """
    Parse once and dispatch the selected command with optional DEBUG logging.

    Args:
        argv (Sequence[str] | None): Explicit arguments; None reads the process arguments.

    Returns:
        int: Zero on success or two for a reported input or transport failure.
    """
    parser = build_parser()
    arguments = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if arguments.debug else logging.INFO,
        handlers=[RichHandler(console=Console(stderr=True), show_path=False)],
        format="%(message)s",
    )
    # HTTP diagnostics can expose URLs or unexpected payloads, even when DEBUG is requested.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.info("Starting %s command", arguments.command)
    handler: Callable[[argparse.Namespace], int] = arguments.handler
    prior_device = env.get("BOUNCEMARKET_DEVICE")
    if arguments.device is not None:
        env["BOUNCEMARKET_DEVICE"] = arguments.device
    try:
        from bouncemarket.cli.lifecycle import cancellation_scope

        with cancellation_scope():
            status = handler(arguments)
    except KeyboardInterrupt, EOFError:
        logging.info("Cancelled %s command", arguments.command)
        return 130
    except httpx.HTTPError:
        logging.error("Network request failed; no player action was retried")
        return 2
    except OSError as error:
        logging.error(
            "Local file/tool operation failed (%s, errno=%s); check selected paths, permissions, and prerequisites",
            type(error).__name__,
            error.errno,
        )
        return 2
    except ValueError as error:
        logging.error("%s", error)
        return 2
    finally:
        if prior_device is None:
            env.pop("BOUNCEMARKET_DEVICE", None)
        else:
            env["BOUNCEMARKET_DEVICE"] = prior_device
    logging.info("Completed %s command", arguments.command)
    return status
