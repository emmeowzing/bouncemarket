"""
Defer process cancellation across bounded resource-ownership transitions and final joins.
"""

from __future__ import annotations

import os
import signal
from collections.abc import Generator
from contextlib import contextmanager
from threading import current_thread, main_thread
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import FrameType

__all__ = ["defer_cancellation"]


@contextmanager
def defer_cancellation() -> Generator[None]:
    """
    Coalesce termination requests until a main-thread ownership transition has completed.

    A successful block forwards its first pending signal through the restored caller handler. An existing block failure
    retains priority. Worker threads leave process-wide signal ownership with the main thread.

    Yields:
        None: A bounded critical section whose resources must be owned before cancellation can propagate.
    """
    if current_thread() is not main_thread():
        yield
        return
    pending: int | None = None

    def defer(number: int, frame: FrameType | None) -> None:
        """
        Retain one pending request without interrupting the resource transition.

        Args:
            number (int): Received SIGINT or SIGTERM.
            frame (FrameType | None): Interrupted frame, never retained.

        Returns:
            None: Coalesces repeated requests into the first observed signal.
        """
        nonlocal pending
        if pending is None:
            pending = number
        else:
            os.write(2, b"Waiting for resource ownership and cleanup before cancellation.\n")

    previous = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        for number in previous:
            signal.signal(number, defer)
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)

    # Re-delivery preserves the caller's handler, including its existing repeated-cancellation policy.
    if pending is not None:
        signal.raise_signal(pending)
