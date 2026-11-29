"""
Persist bounded live captures and reconcile interrupted publication.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from bouncemarket.game.account import AccountState
from bouncemarket.game.board import fetch_board
from bouncemarket.game.client import watch_game
from bouncemarket.game.models import GameState, PlayerConfig
from bouncemarket.game.tracking import RoundTracker
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory

__all__ = ["capture_rounds"]

_LOGGER = logging.getLogger(__name__)


def capture_rounds(
    config: PlayerConfig,
    output: Path,
    *,
    rounds: int = 100,
    seconds: float = 3600.0,
    on_prefix: Callable[[Trajectory, int], None] | None = None,
    on_round: Callable[[Trajectory], None] | None = None,
    on_market: Callable[[Trajectory, int, GameState], None] | None = None,
    on_retire: Callable[[str], None] | None = None,
    on_result: Callable[[Trajectory], None] | None = None,
    on_account: Callable[[AccountState], None] | None = None,
) -> int:
    """
    Retain complete launch-to-settlement examples and preserve an interrupted final path.

    Args:
        config (PlayerConfig): Explicit origin and existing player UUID.
        output (Path): Dataset directory; existing round files remain untouched.
        rounds (int): Positive target complete examples; resumable invocations can build any sample size.
        seconds (float): Finite connection budget, at most one hour.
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
    if rounds < 1 or not math.isfinite(seconds) or not 1 <= seconds <= 3600:
        raise ValueError("Capture a positive number of complete rounds within a finite 1-3600 second budget")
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
        updates = (
            watch_game(config, events=100000, seconds=seconds, on_account=on_account)
            if on_account is not None
            else watch_game(config, events=100000, seconds=seconds)
        )
        with closing(updates) as stream:
            for state in stream:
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
                    snapshot = tracker.snapshot()
                    if snapshot is not None:
                        observed_ids.add(snapshot.round_id)
                        if on_market is not None:
                            on_market(snapshot, state.frame, state)
                        if on_prefix is not None:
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
