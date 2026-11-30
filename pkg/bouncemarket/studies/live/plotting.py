"""
Own one coalescing background plot worker without delaying live inference or order transport.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Condition
from typing import TYPE_CHECKING

from attrs import define, field

from bouncemarket.interruptions import defer_cancellation

if TYPE_CHECKING:
    from types import TracebackType

    from bouncemarket.studies.live.session import SessionSnapshot

__all__ = ["SessionPlotter"]

_LOGGER = logging.getLogger(__name__)


@define
class SessionPlotter:
    """
    Coalesce immutable snapshots in one slot and join the owned worker on normal or interrupted exit.

    Attributes:
        output (Path): New exclusively owned private plot directory.
        interval (float): Minimum finite seconds between normal refreshes; shutdown flushes the latest state immediately.
        clock (Callable[[], float]): Caller-owned monotonic clock, resolved at the CLI boundary.
    """

    output: Path
    interval: float
    clock: Callable[[], float] = field(repr=False)
    _condition: Condition = field(factory=Condition, init=False, repr=False)
    _pending: SessionSnapshot | None = field(default=None, init=False, repr=False)
    _closing: bool = field(default=False, init=False)
    _executor: ThreadPoolExecutor | None = field(default=None, init=False, repr=False)
    _task: Future[None] | None = field(default=None, init=False, repr=False)

    def __enter__(self) -> SessionPlotter:
        """
        Create the private destination and start exactly one bounded worker.

        An existing destination propagates FileExistsError without replacing its contents.

        Returns:
            SessionPlotter: This entered owner, ready for immutable snapshot requests.

        Raises:
            ValueError: If refresh timing is invalid or this owner has already been started.
            BaseException: If startup fails or cancellation arrives; any created worker is joined before propagation.
        """
        if not math.isfinite(self.interval) or self.interval < 1 or self._task is not None:
            raise ValueError("Use a new plot owner with a finite --plot-interval of at least 1 second")
        self.output.mkdir(mode=0o700)
        try:
            with defer_cancellation():
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bouncemarket-plots")
                self._task = self._executor.submit(self._run)
        except BaseException:
            # A failing __enter__ has no caller-owned __exit__; collect any resources created before cancellation.
            self.close()
            raise
        _LOGGER.info("Started background session plots: refresh_interval=%g seconds", self.interval)
        return self

    def request(self, snapshot: SessionSnapshot) -> None:
        """
        Replace pending work with the latest immutable measurements without waiting for rendering.

        A completed worker's local OSError or invalid-input ValueError propagates through its future.

        Args:
            snapshot (SessionSnapshot): Caller-owned frozen metrics, containing no client or credential.

        Returns:
            None: Keeps at most one pending snapshot while one render may be active.

        Raises:
            RuntimeError: If this owner is not active.
        """
        if self._task is None or self._closing:
            raise RuntimeError("Session plot owner is not active")
        if self._task.done():
            self._task.result()
            raise RuntimeError("Session plot worker stopped before shutdown")
        with self._condition:
            self._pending = snapshot
            self._condition.notify_all()

    def _run(self) -> None:
        """
        Render only the latest pending snapshot at the configured cadence or during final drain.

        Local export errors propagate from the renderer to the owned future.

        Returns:
            None: Stops after shutdown has published the final pending state.

        Raises:
            ValueError: If the injected clock becomes nonfinite.
        """
        from bouncemarket.visualization.betting import render_session

        last_refresh: float | None = None
        while True:
            with self._condition:
                while self._pending is None and not self._closing:
                    self._condition.wait()
                if self._pending is None:
                    return
                now = self.clock()
                if not math.isfinite(now) or last_refresh is not None and now < last_refresh:
                    raise ValueError("Session plot clock must return finite monotonic seconds")
                if not self._closing and last_refresh is not None:
                    elapsed = now - last_refresh
                    if not math.isfinite(elapsed):
                        raise ValueError("Session plot clock must provide finite elapsed seconds")
                    if elapsed < self.interval:
                        # Bound the native wait even when the user chooses an extremely large finite refresh interval.
                        self._condition.wait(timeout=min(self.interval - elapsed, 60.0))
                        continue
                snapshot, self._pending = self._pending, None

            # Only the owned worker imports/runs Matplotlib; live observation and order paths never wait on a render.
            render_session(snapshot, self.output)
            _LOGGER.info(
                "Updated session plots: samples=%d scored_drops=%d", len(snapshot.samples), snapshot.samples[-1].forecast.scored_rounds
            )
            finished = self.clock()
            if not math.isfinite(finished) or finished < now:
                raise ValueError("Session plot clock must advance monotonically through rendering")
            last_refresh = finished

    def close(self) -> None:
        """
        Stop admission, flush the final pending state and join every owned worker thread.

        A worker's OSError or invalid-input ValueError propagates after its resources are joined.

        Returns:
            None: Repeated closure is safe and no background thread remains after completion.

        """
        if self._executor is None:
            return
        with defer_cancellation():
            with self._condition:
                self._closing = True
                self._condition.notify_all()
            try:
                if self._task is not None:
                    self._task.result()
            finally:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None
        _LOGGER.info("Closed session plot worker after final export")

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None) -> None:
        """
        Join rendering on every exit without replacing an existing order or cancellation failure.

        Args:
            kind (type[BaseException] | None): Active exception type, if any.
            error (BaseException | None): Existing failure that must retain priority over a secondary plot error.
            traceback (TracebackType | None): Existing exception traceback, owned by the caller.

        Returns:
            None: Never suppresses the caller's exception.

        Raises:
            OSError: If local plotting failed and no earlier caller failure is active.
            ValueError: If numerical plotting failed and no earlier caller failure is active.
            RuntimeError: If worker execution failed and no earlier caller failure is active.
        """
        try:
            self.close()
        except (OSError, ValueError, RuntimeError) as failure:
            if error is None:
                raise
            _LOGGER.error("Session plot export also failed during shutdown (%s); preserving the original failure", type(failure).__name__)
