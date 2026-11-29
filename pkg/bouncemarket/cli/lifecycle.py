"""
Keep repeated termination requests from interrupting owned-resource cleanup.
"""

from __future__ import annotations

import signal
from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import FrameType

__all__ = ["cancellation_scope"]


@contextmanager
def cancellation_scope() -> Generator[None]:
    """
    Translate the first SIGINT/SIGTERM into cancellation and restore the caller's handlers afterward.

    Yields:
        None: A main-thread scope whose cleanup ignores repeated termination requests.
    """
    requested = False

    def cancel(number: int, frame: FrameType | None) -> None:
        """
        Raise cooperative cancellation once while preserving the cleanup window.

        Args:
            number (int): Received termination signal.
            frame (FrameType | None): Interrupted Python frame, never retained.

        Returns:
            None: Repeated requests leave the original cancellation in progress.

        Raises:
            KeyboardInterrupt: On the first request only.
        """
        nonlocal requested
        if not requested:
            requested = True
            raise KeyboardInterrupt

    previous = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        for number in previous:
            signal.signal(number, cancel)
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
