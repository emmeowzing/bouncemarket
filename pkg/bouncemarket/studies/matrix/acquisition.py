"""
Collect resumable, independent real cohorts through bounded nonspending connections.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from bouncemarket.exceptions import BoardError, GameError
from bouncemarket.game.board import fetch_board
from bouncemarket.game.capture import capture_rounds
from bouncemarket.game.layout import require_canonical_layout
from bouncemarket.learning.datasets import combine_datasets
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.studies.matrix.storage import progress

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.game.models import GameState, PlayerConfig
    from bouncemarket.studies.matrix.records import MatrixSettings
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["inventory", "collect_cohort", "utc_now"]

_LOGGER = logging.getLogger(__name__)


def utc_now() -> str:
    """
    Resolve the orchestration clock for a factual lifecycle observation.

    Returns:
        str: Current timezone-aware UTC ISO timestamp.
    """
    return datetime.now(UTC).isoformat()


def inventory(directory: Path, *, max_bytes: int, excluded_motion: tuple[str, ...] = ()) -> tuple[Trajectory, ...]:
    """
    Admit unique complete real motion without treating raw file count as sample count.

    Args:
        directory (Path): Owned cohort directory containing round JSON files.
        max_bytes (int): Aggregate raw-file budget, including duplicates and partial records.
        excluded_motion (tuple[str, ...]): Earlier training motion to exclude from the later test cohort.

    Returns:
        tuple[Trajectory, ...]: Stable, deduplicated canonical-board real examples disjoint from excluded motion.

    Raises:
        ValueError: If geometry, source provenance or stored records fail admission.
    """
    paths = tuple(directory.glob("round-*.json"))
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("Matrix acquisition requires owned regular raw records without symbolic links")
    if not paths:
        return ()
    rounds = combine_datasets((directory,), max_bytes=max_bytes)
    excluded = set(excluded_motion)
    for trajectory in rounds:
        require_canonical_layout(trajectory.board)
        if trajectory.source != "live":
            raise ValueError("Matrix acquisition admits real live-captured rounds only; synthetic substitutions are rejected")
    return tuple(item for item in rounds if motion_fingerprint(item) not in excluded)


def _retryable(error: BoardError | GameError) -> bool:
    """
    Distinguish transient transport failures from malformed input and permanent HTTP denial.

    Args:
        error (BoardError | GameError): Sanitized domain failure from the existing game adapter.

    Returns:
        bool: Whether another bounded read-only connection is permitted.
    """
    cause = error.__cause__
    if isinstance(cause, httpx.HTTPStatusError):
        return cause.response.status_code == HTTPStatus.TOO_MANY_REQUESTS or cause.response.status_code >= 500
    return isinstance(cause, httpx.TransportError)


def _retry_after(error: BoardError | GameError, now: datetime) -> float:
    """
    Interpret a server minimum retry delay without retaining its response body or headers.

    Args:
        error (BoardError | GameError): Sanitized read failure with its original HTTP status cause.
        now (datetime): Explicit current UTC time resolved by orchestration.

    Returns:
        float: Nonnegative finite minimum delay; malformed or absent headers yield zero.

    Raises:
        GameError: If a declared server cooldown exceeds the maximum one-day matrix budget.
    """
    cause = error.__cause__
    if not isinstance(cause, httpx.HTTPStatusError):
        return 0.0
    raw = cause.response.headers.get("retry-after", "").strip()
    if len(raw) > 1024:
        raise GameError("Server retry guidance exceeds the supported bounded header domain")
    if raw.isascii() and raw.isdecimal():
        integer = int(raw)
        if integer > 86400:
            raise GameError("Server retry delay exceeds the maximum one-day matrix budget")
        seconds = float(integer)
    else:
        try:
            when = parsedate_to_datetime(raw)
        except ValueError, TypeError, OverflowError:
            return 0.0
        if when.tzinfo is None:
            return 0.0
        seconds = (when - now).total_seconds()
    if seconds > 86400:
        raise GameError("Server retry delay exceeds the maximum one-day matrix budget")
    return max(0.0, seconds) if math.isfinite(seconds) else 0.0


def collect_cohort(
    config: PlayerConfig,
    directory: Path,
    root: Path,
    *,
    target: int,
    settings: MatrixSettings,
    deadline: float,
    phase: str,
    excluded_motion: tuple[str, ...] = (),
    on_market: Callable[[Trajectory, int, GameState], None] | None = None,
    on_round: Callable[[Trajectory], None] | None = None,
) -> tuple[Trajectory, ...]:
    """
    Resume independent collection without orders, unbounded reconnects or discarded partial evidence.

    Args:
        config (PlayerConfig): Existing observer resolved once by the CLI.
        directory (Path): Owned raw cohort directory.
        root (Path): Owned study root for lifecycle evidence.
        target (int): Exact independent complete-drop target.
        settings (MatrixSettings): Fixed connection and raw-byte budgets.
        deadline (float): Overall monotonic run deadline resolved by orchestration.
        phase (str): Training or test acquisition lifecycle label.
        excluded_motion (tuple[str, ...]): Frozen training hashes excluded from later test membership.
        on_market (Callable[[Trajectory, int, GameState], None] | None): Optional fixed-method observer for live testing only.
        on_round (Callable[[Trajectory], None] | None): Optional audit observer after an independent complete record is saved.

    Returns:
        tuple[Trajectory, ...]: Exactly the requested independent real cohort.

    Raises:
        BoardError: If the board cannot be read after a permanent failure.
        GameError: If time expires, repeated reads make no progress, or a permanent protocol/transport failure occurs.
        ValueError: If stored data or newly observed physical geometry fails admission.
    """
    rounds = inventory(directory, max_bytes=settings.dataset_byte_budget, excluded_motion=excluded_motion)
    if len(rounds) > target:
        raise ValueError("Existing matrix cohort exceeds its frozen target; choose a new study")
    known = {motion_fingerprint(item): item.outcome for item in rounds}
    excluded = set(excluded_motion)
    failures = 0
    progress(root, phase, completed=len(known), target=target, at=utc_now())

    def retain(trajectory: Trajectory) -> None:
        """
        Count a newly published canonical real drop once and preserve its progress evidence.

        Args:
            trajectory (Trajectory): Independently complete record already saved by the collector.

        Returns:
            None: Updates the owned cohort counter without retaining player data.

        Raises:
            ValueError: If geometry, provenance or repeated-motion labels conflict.
        """
        require_canonical_layout(trajectory.board)
        if trajectory.source != "live":
            raise ValueError("Matrix acquisition requires real live provenance")
        fingerprint = motion_fingerprint(trajectory)
        if fingerprint in known and known[fingerprint] != trajectory.outcome:
            raise ValueError("Repeated real motion has contradictory settlement labels")
        if fingerprint not in excluded and fingerprint not in known:
            known[fingerprint] = trajectory.outcome
            progress(root, phase, completed=len(known), target=target, at=utc_now())
        if on_round is not None:
            on_round(trajectory)

    # Each reconnect starts a separate tracker; incomplete boundary drops never become training labels.
    while len(rounds) < target:
        remaining = deadline - time.monotonic()
        if remaining < 1:
            raise GameError("Matrix time budget expired; complete and partial evidence remain available for explicit resumption")
        before = len(rounds)
        server_delay = 0.0
        try:
            require_canonical_layout(fetch_board(config.base_url))
            capture_rounds(
                config,
                directory,
                rounds=target - before,
                seconds=min(settings.connection_seconds, remaining),
                on_market=on_market,
                on_round=retain,
            )
        except (BoardError, GameError) as error:
            if not _retryable(error):
                raise
            server_delay = _retry_after(error, datetime.now(UTC))
            _LOGGER.info("Transient read-only stream failure; retained round files will be reconciled before reconnecting")
        rounds = inventory(directory, max_bytes=settings.dataset_byte_budget, excluded_motion=excluded_motion)
        if len(rounds) > before:
            failures = 0
        else:
            failures += 1
            if failures >= 5:
                raise GameError("Five bounded connections made no independent-drop progress; inspect the saved study before resuming")
        if len(rounds) < target and (failures or server_delay):
            remaining = max(0.0, deadline - time.monotonic())
            if server_delay > remaining:
                raise GameError("Server retry delay exceeds the remaining matrix budget; retained evidence can be resumed later")
            delay = min(max(min(30.0, float(2**failures)), server_delay), remaining)
            _LOGGER.info("Waiting %.0f seconds before reconnect; consecutive no-progress failures=%d/5", delay, failures)
            time.sleep(delay)
    return rounds
