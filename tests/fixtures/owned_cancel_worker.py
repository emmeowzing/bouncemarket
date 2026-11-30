"""
Expose deterministic owned-process readiness and cooperative termination without network or accelerator work.
"""

from __future__ import annotations

import argparse
import logging
import signal
from threading import Event
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import FrameType


def main() -> int:
    """
    Announce readiness and wait for a bounded owner-controlled termination request.

    Returns:
        int: Zero after cooperative termination, or two if the fixture's safety deadline expires.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    stopped = Event()

    def cancel(number: int, frame: FrameType | None) -> None:
        """
        Wake the owned fixture without interrupting its final audit message.

        Args:
            number (int): Owner-issued termination signal.
            frame (FrameType | None): Interrupted frame, never retained.

        Returns:
            None: Marks cooperative termination idempotently.
        """
        stopped.set()

    signal.signal(signal.SIGTERM, cancel)
    logging.info("Starting owned cancellation fixture")
    print("READY", flush=True)
    completed = stopped.wait(timeout=30)
    logging.info("Finished owned cancellation fixture: cancelled=%s", completed)
    return 0 if completed else 2


if __name__ == "__main__":
    raise SystemExit(main())
