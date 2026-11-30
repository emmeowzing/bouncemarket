"""
Keep repeated termination requests from interrupting owned-resource cleanup.
"""

from __future__ import annotations

import os
import signal
from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from attrs import define

if TYPE_CHECKING:
    from types import FrameType

__all__ = ["CancellationState", "cancellation_scope", "cleanup_scope"]


@define
class CancellationState:
    """
    Distinguish active work from the final owned-resource drain.

    Attributes:
        requested (bool): Whether this invocation has observed a termination request.
        raised (bool): Whether that request has already propagated as KeyboardInterrupt.
        cleaning (bool): Whether remaining work is final publication and resource collection.
    """

    requested: bool = False
    raised: bool = False
    cleaning: bool = False

    def begin_cleanup(self) -> None:
        """
        Preserve the complete drain even when its first signal arrives after normal work finishes.

        Returns:
            None: Defers cancellation propagation until the surrounding scope has restored its handlers.
        """
        self.cleaning = True


@contextmanager
def cleanup_scope(state: CancellationState | None) -> Generator[None]:
    """
    Enter the cleanup phase before surrounding resource owners unwind.

    Args:
        state (CancellationState | None): Current CLI owner, or None for a caller with independent signal ownership.

    Yields:
        None: Active application work whose exit begins the owned drain.
    """
    try:
        yield
    finally:
        if state is not None:
            state.begin_cleanup()


@contextmanager
def cancellation_scope() -> Generator[CancellationState]:
    """
    Translate the first SIGINT/SIGTERM into cancellation and restore the caller's handlers afterward.

    Yields:
        CancellationState: Explicit cleanup phase and first-request state for this main-thread invocation.

    Raises:
        KeyboardInterrupt: After an otherwise successful drain that received its first termination request during cleanup.
    """
    state = CancellationState()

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
        state.requested = True
        if not state.raised and not state.cleaning:
            state.raised = True
            raise KeyboardInterrupt
        # A bounded direct stderr write keeps repeated signal reporting independent of logging locks and stdout data.
        os.write(2, b"Waiting for owned command cleanup to finish.\n")

    previous = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        for number in previous:
            signal.signal(number, cancel)
        yield state
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)

    if state.requested and not state.raised:
        raise KeyboardInterrupt
