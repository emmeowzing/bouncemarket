"""
Persist bounded live captures and reconcile interrupted publication.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Generator
from contextlib import closing
from http import HTTPStatus
from pathlib import Path
from uuid import uuid4

import httpx

from bouncemarket.exceptions import GameError
from bouncemarket.game.account import AccountState
from bouncemarket.game.board import fetch_board
from bouncemarket.game.client import watch_game
from bouncemarket.game.models import GameState, PlayerConfig
from bouncemarket.game.tracking import RoundTracker
from bouncemarket.latency import processing_stage
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory

__all__ = ["capture_rounds"]

_LOGGER = logging.getLogger(__name__)


def _retryable_stream_error(error: GameError) -> bool:
    """
    Classify read transport failures separately from protocol, account and order errors.

    Args:
        error (GameError): Sanitized stream failure whose original HTTP exception remains its cause.

    Returns:
        bool: True for transport failures and explicitly transient HTTP statuses; False for other failures.
    """
    cause = error.__cause__
    if isinstance(cause, httpx.TransportError):
        return True
    return isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code in {
        HTTPStatus.REQUEST_TIMEOUT,
        HTTPStatus.TOO_MANY_REQUESTS,
        HTTPStatus.INTERNAL_SERVER_ERROR,
        HTTPStatus.BAD_GATEWAY,
        HTTPStatus.SERVICE_UNAVAILABLE,
        HTTPStatus.GATEWAY_TIMEOUT,
    }


def _watch_updates(
    config: PlayerConfig,
    *,
    seconds: float | None,
    reconnect: bool,
    on_account: Callable[[AccountState], None] | None,
) -> Generator[GameState]:
    """
    Own bounded read connections under one optional overall deadline.

    Only stream iteration runs inside the retry boundary. Caller-owned prediction and order callbacks execute after
    each yielded update, so their failures propagate without resubmitting a purchase.

    Args:
        config (PlayerConfig): Existing account and origin, excluded from diagnostic messages.
        seconds (float | None): Optional overall wall-clock budget; None leaves the complete-round target as the stop condition.
        reconnect (bool): Explicit owner permission to continue reads after a bounded connection or transient transport failure.
        on_account (Callable[[AccountState], None] | None): Optional numerical account projection forwarded to each connection.

    Yields:
        GameState: Public updates from consecutive bounded connections, preserving the caller's tracker and budgets.

    Raises:
        GameError: If a stream has a permanent HTTP or protocol failure, or reconnection is disabled.
        GeneratorExit: If the caller closes its owned iterator.
        KeyboardInterrupt: If the user cancels read iteration.
        SystemExit: If the process owner requests termination.
    """
    deadline = time.monotonic() + seconds if seconds is not None else None
    remaining = seconds
    failures = 0
    observer_failed = False
    owner_closing = False

    def account(state: AccountState) -> None:
        """
        Preserve numerical callback ownership across the transport adapter.

        Args:
            state (AccountState): Validated numerical account projection.

        Returns:
            None: Forwards the observation and clears the ownership marker only after successful completion.
        """
        nonlocal observer_failed
        if on_account is not None:
            # A callback failure keeps this marker set even when its exception resembles an HTTP read failure.
            observer_failed = True
            on_account(state)
            observer_failed = False

    while True:
        budget = min(3600.0, remaining) if remaining is not None else 3600.0
        if budget < 1:
            return
        started = time.monotonic()
        delivered = 0
        interrupted = False
        try:
            updates = (
                watch_game(config, events=100000, seconds=budget, on_account=account)
                if on_account is not None
                else watch_game(config, events=100000, seconds=budget)
            )
            with closing(updates) as stream:
                try:
                    for state in stream:
                        if deadline is not None and time.monotonic() >= deadline:
                            return
                        delivered += 1
                        yield state
                except GeneratorExit, KeyboardInterrupt, SystemExit:
                    # Closing the owner remains terminal even if transport cleanup raises another exception.
                    owner_closing = True
                    raise
        except GameError as error:
            if owner_closing or observer_failed or not reconnect or not _retryable_stream_error(error):
                raise
            interrupted = True
        if not reconnect:
            return

        # Rotate bounded connections under the same capture owner; retained identities and reservations stay in the caller.
        remaining = deadline - time.monotonic() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            return
        failures = 0 if delivered else min(failures + 1, 6)
        rotated = delivered >= 100000 or not interrupted and time.monotonic() - started >= budget
        delay = 0.0 if rotated else min(30.0, float(2 ** max(0, failures - 1)))
        if remaining is not None:
            delay = min(delay, remaining)
        _LOGGER.log(
            logging.WARNING if interrupted else logging.INFO,
            "Live read connection %s: public_updates=%d reconnect_in=%.1fs",
            "interrupted" if interrupted else "ended",
            delivered,
            delay,
        )
        if delay:
            time.sleep(delay)
        remaining = deadline - time.monotonic() if deadline is not None else None


def capture_rounds(
    config: PlayerConfig,
    output: Path,
    *,
    rounds: int = 100,
    seconds: float | None = 3600.0,
    reconnect: bool = False,
    on_prefix: Callable[[Trajectory, int], None] | None = None,
    on_round: Callable[[Trajectory], None] | None = None,
    on_market: Callable[[Trajectory, int, GameState], None] | None = None,
    on_retire: Callable[[str], None] | None = None,
    on_result: Callable[[Trajectory], None] | None = None,
    on_account: Callable[[AccountState], None] | None = None,
) -> int:
    """
    Retain complete launch-to-settlement examples and preserve an interrupted final path.

    Permanent stream and caller callback failures propagate to the capture owner.

    Args:
        config (PlayerConfig): Explicit origin and existing player UUID.
        output (Path): Dataset directory; existing round files remain untouched.
        rounds (int): Positive target complete examples; resumable invocations can build any sample size.
        seconds (float | None): Overall wall-clock budget; None runs to the round target when reconnection is enabled.
            A single connection remains bounded to one hour.
        reconnect (bool): Continue bounded read connections under this same tracker and callback owner; disabled by default.
        on_prefix (Callable[[Trajectory, int], None] | None): Optional observer of a snapshot and its current server cutoff.
        on_round (Callable[[Trajectory], None] | None): Optional observer called after each complete round is saved.
        on_market (Callable[[Trajectory, int, GameState], None] | None): Optional same-prefix observer of public prices and betting status.
        on_retire (Callable[[str], None] | None): Optional idempotent inference-cache release when a round ends or capture exits,
            including abandoned/interrupted rounds. Retirement does not establish settlement or successful disk publication.
        on_result (Callable[[Trajectory], None] | None): Optional observer of a newly published market result after the round is saved,
            including incomplete motion; absence of a result never produces a callback.
        on_account (Callable[[AccountState], None] | None): Explicit numerical account observer, separate from saved motion.

    Returns:
        int: Number of complete examples saved by this invocation.

    Raises:
        ValueError: If the requested round target is outside its supported bounds or interrupted publication differs from pending evidence.
    """
    if (
        rounds < 1
        or seconds is None
        and not reconnect
        or seconds is not None
        and (not math.isfinite(seconds) or seconds < 1 or not reconnect and seconds > 3600)
    ):
        raise ValueError("Use a positive round target and a finite positive deadline; single-connection captures require 1-3600 seconds")
    output.mkdir(parents=True, exist_ok=True)
    tracker = RoundTracker(fetch_board(config.base_url), uuid4().hex)
    started = time.monotonic()
    completed_ids: set[str] = set()
    result_ids: set[str] = set()
    observed_ids: set[str] = set()
    pending: Trajectory | None = None

    def result(trajectory: Trajectory) -> None:
        """
        Notify a new settlement independently of motion completeness without repeating a callback during cleanup.

        Args:
            trajectory (Trajectory): Saved round whose result may or may not be available.

        Returns:
            None: Dispatches at most once per independently identified round in this capture.
        """
        if on_result is not None and trajectory.result_added and trajectory.outcome is not None and trajectory.round_id not in result_ids:
            result_ids.add(trajectory.round_id)
            on_result(trajectory)

    def retire(round_id: str) -> None:
        """
        Release one round's caller-owned inference before a new drop can consume its bounded cache allowance.

        Args:
            round_id (str): Closed or capture-owned active round identity.

        Returns:
            None: Calls the optional idempotent cache release and removes local callback ownership.
        """
        if on_retire is not None:
            on_retire(round_id)
        observed_ids.discard(round_id)

    _LOGGER.info("Starting capture of %d complete rounds", rounds)
    try:
        # Public capture retains its original filtering unless this caller explicitly requests account metrics.
        updates = _watch_updates(config, seconds=seconds, reconnect=reconnect, on_account=on_account)
        with closing(updates) as stream:
            for state in stream:
                with processing_stage("Track independent round and observed positions"):
                    pending = tracker.push(state, time.monotonic() - started)

                # A new drop can arrive before an abandoned predecessor is published; release its inference before observing the new one.
                if pending is not None:
                    retire(pending.round_id)
                if (
                    (on_prefix is not None or on_market is not None)
                    and state.dropping
                    and state.frame is not None
                    and all(frame in tracker.samples for frame in range(state.frame - 2, state.frame + 1))
                ):
                    with processing_stage("Build causal trajectory snapshot"):
                        snapshot = tracker.snapshot()
                    if snapshot is not None:
                        observed_ids.add(snapshot.round_id)
                        if on_market is not None:
                            with processing_stage("Forecast and decision callback"):
                                on_market(snapshot, state.frame, state)
                        if on_prefix is not None:
                            with processing_stage("Observed-prefix callback"):
                                on_prefix(snapshot, state.frame)
                if pending is None:
                    continue
                save_trajectory(pending, output / f"round-{pending.round_id}.json")
                result(pending)
                if pending.complete:
                    completed_ids.add(pending.round_id)
                    if on_round is not None:
                        on_round(pending)
                pending = None
                _LOGGER.info("Capture progress: %d/%d complete rounds", len(completed_ids), rounds)
                if len(completed_ids) >= rounds:
                    break
    finally:
        try:
            # Reconcile a signal between settlement and publication without losing or double-counting an example.
            if pending is not None:
                observed_ids.add(pending.round_id)
                destination = output / f"round-{pending.round_id}.json"
                if destination.exists():
                    if load_trajectory(destination) != pending:
                        raise ValueError("Interrupted round publication differs from the pending example")
                else:
                    save_trajectory(pending, destination)
                result(pending)
                if pending.complete:
                    completed_ids.add(pending.round_id)
            partial = tracker.interrupted()
            if partial is not None:
                observed_ids.add(partial.round_id)
                save_trajectory(partial, output / f"round-{partial.round_id}.json")
        finally:
            # Cache ownership ends even when preserving a partial record fails; retirement itself never fabricates settlement.
            for round_id in tuple(observed_ids):
                retire(round_id)
            _LOGGER.info("Capture stopped with %d/%d complete rounds", len(completed_ids), rounds)
    return len(completed_ids)
