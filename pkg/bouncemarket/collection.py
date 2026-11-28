"""
Collect independent live rounds and import public historical replays.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Callable
from contextlib import closing
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal
from uuid import uuid4

import httpx
from attrs import define, field

from bouncemarket.board import Board, fetch_board
from bouncemarket.game import GameState, PlayerConfig, watch_game
from bouncemarket.trajectories import Arrival, Sample, Trajectory, bottom_contact, load_trajectory, save_trajectory

__all__ = ["RoundTracker", "capture_rounds", "fetch_replay"]

_LOGGER = logging.getLogger(__name__)


@define
class RoundTracker:
    """
    Own one observed round until both landing and new settlement evidence arrive.

    Attributes:
        board (Board): Current public board geometry.
        session_id (str): Explicit local capture identity.
        dropping (bool | None): Last observed phase; None means the connection began mid-state.
        number (int): Number of locally started examples.
        start_observed (bool): Whether an idle-to-dropping transition was seen.
        samples (dict[int, Sample]): Frame-indexed positions owned by this tracker.
        arrivals (list[Arrival]): Public receipt observations for the active example.
    """

    board: Board
    session_id: str
    dropping: bool | None = None
    number: int = 0
    start_observed: bool = False
    samples: dict[int, Sample] = field(factory=dict)
    arrivals: list[Arrival] = field(factory=list)

    def _finish(self, state: GameState | None) -> Trajectory | None:
        """
        Build an example while preserving absent lifecycle evidence explicitly.

        Args:
            state (GameState | None): New idle settlement update, or None after interruption.

        Returns:
            Trajectory | None: The active example, or None when no positions were observed.
        """
        if not self.samples:
            return None
        samples = tuple(self.samples[frame] for frame in sorted(self.samples))
        outcome = state.last_bucket if state is not None else None
        result_added = state is not None and not state.dropping and outcome is not None
        complete = (
            self.start_observed
            and result_added
            and [sample.frame for sample in samples] == list(range(len(samples)))
            and bottom_contact(samples, self.board) != "unobserved"
        )
        reason = "" if complete else "Missing launch transition, contiguous motion, bottom evidence, or new settlement result"
        trajectory = Trajectory(
            f"{self.session_id}-{self.number:06d}",
            "live",
            self.board,
            samples,
            tuple(self.arrivals),
            start_observed=self.start_observed,
            result_added=result_added,
            outcome=outcome,
            complete=complete,
            incomplete_reason=reason,
        )
        self.samples.clear()
        self.arrivals.clear()
        return trajectory

    def push(self, state: GameState, received_seconds: float) -> Trajectory | None:
        """
        Admit a public update without merging positions across a reset.

        Args:
            state (GameState): Validated public stream projection.
            received_seconds (float): Monotonic receipt time relative to capture start.

        Returns:
            Trajectory | None: A newly settled example, otherwise None.

        Raises:
            ValueError: If repeated frames disagree or a reset occurs without settlement.
        """
        completed: Trajectory | None = None
        if state.dropping:
            if self.dropping is not True:
                self.number += 1
                self.start_observed = self.dropping is False
            if state.first_position is None or state.frame is None:
                raise ValueError("Dropping updates require frame and first_position")
            if self.samples and state.frame < max(arrival.server_frame for arrival in self.arrivals):
                completed = self._finish(None)
                self.number += 1
                self.start_observed = state.frame == 0
            for offset, (x, y) in enumerate(state.positions):
                sample = Sample(state.first_position + offset, x, y)
                if sample.frame in self.samples and self.samples[sample.frame] != sample:
                    raise ValueError("Repeated server frames disagree; preserve this capture for investigation")
                self.samples[sample.frame] = sample
            self.arrivals.append(Arrival(received_seconds, state.frame, state.first_position, len(state.positions)))
        elif self.dropping is True:
            # A new idle update is settlement evidence even when consecutive rounds choose the same side.
            completed = self._finish(state)
        self.dropping = state.dropping
        return completed

    def interrupted(self) -> Trajectory | None:
        """
        Preserve an active example without inventing a result or landing.

        Returns:
            Trajectory | None: An incomplete active example, or None if no positions exist.
        """
        return self._finish(None)

    def snapshot(self) -> Trajectory | None:
        """
        Copy current public motion for prefix-only inference without settling the active example.

        Returns:
            Trajectory | None: An immutable in-progress view, or None before any positions arrive.
        """
        if not self.samples:
            return None
        return Trajectory(
            f"{self.session_id}-{self.number:06d}",
            "live",
            self.board,
            tuple(self.samples[frame] for frame in sorted(self.samples)),
            tuple(self.arrivals),
            start_observed=self.start_observed,
            incomplete_reason="Round still in progress; no new result",
        )


def capture_rounds(
    config: PlayerConfig,
    output: Path,
    *,
    rounds: int = 100,
    seconds: float = 3600.0,
    on_prefix: Callable[[Trajectory, int], None] | None = None,
    on_round: Callable[[Trajectory], None] | None = None,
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

    Returns:
        int: Number of complete examples saved by this invocation.

    Raises:
        ValueError: If the requested round target is outside its supported bounds.
    """
    if rounds < 1 or not math.isfinite(seconds) or not 1 <= seconds <= 3600:
        raise ValueError("Capture a positive number of complete rounds within a finite 1-3600 second budget")
    output.mkdir(parents=True, exist_ok=True)
    tracker = RoundTracker(fetch_board(config.base_url), uuid4().hex)
    started = time.monotonic()
    completed_ids: set[str] = set()
    pending: Trajectory | None = None
    _LOGGER.info("Starting capture of %d complete rounds", rounds)
    try:
        with closing(watch_game(config, events=100000, seconds=seconds)) as stream:
            for state in stream:
                pending = tracker.push(state, time.monotonic() - started)
                if (
                    on_prefix is not None
                    and state.dropping
                    and state.frame is not None
                    and all(frame in tracker.samples for frame in range(state.frame - 2, state.frame + 1))
                ):
                    snapshot = tracker.snapshot()
                    if snapshot is not None:
                        on_prefix(snapshot, state.frame)
                if pending is None:
                    continue
                save_trajectory(pending, output / f"round-{pending.round_id}.json")
                if pending.complete:
                    completed_ids.add(pending.round_id)
                    if on_round is not None:
                        on_round(pending)
                pending = None
                _LOGGER.info("Capture progress: %d/%d complete rounds", len(completed_ids), rounds)
                if len(completed_ids) >= rounds:
                    break
    finally:
        # Reconcile a signal between settlement and publication without losing or double-counting an example.
        if pending is not None:
            destination = output / f"round-{pending.round_id}.json"
            if destination.exists():
                if load_trajectory(destination) != pending:
                    raise ValueError("Interrupted round publication differs from the pending example")
            else:
                save_trajectory(pending, destination)
            if pending.complete:
                completed_ids.add(pending.round_id)
        partial = tracker.interrupted()
        if partial is not None:
            save_trajectory(partial, output / f"round-{partial.round_id}.json")
        _LOGGER.info("Capture stopped with %d/%d complete rounds", len(completed_ids), rounds)
    return len(completed_ids)


class _RecordParser(HTMLParser):
    """
    Extract the public replay metadata script without executing page content.
    """

    def __init__(self) -> None:
        """
        Initialize bounded page extraction state.
        """
        super().__init__()
        self.active = False
        self.data: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """
        Select the public replay record script by its explicit ID.

        Args:
            tag (str): HTML element name.
            attrs (list[tuple[str, str | None]]): Element attributes.

        Returns:
            None: Updates extraction state only.
        """
        self.active = tag == "script" and dict(attrs).get("id") == "record"

    def handle_endtag(self, tag: str) -> None:
        """
        Stop collecting when the selected script ends.

        Args:
            tag (str): HTML element name.

        Returns:
            None: Updates extraction state only.
        """
        if tag == "script":
            self.active = False

    def handle_data(self, data: str) -> None:
        """
        Retain only selected JSON script text for immediate projection.

        Args:
            data (str): Parser text fragment.

        Returns:
            None: Adds the selected fragment to owned memory.
        """
        if self.active:
            self.data.append(data)


def _read_public(client: httpx.Client, url: str) -> bytes:
    """
    Read a public replay resource with a bounded decompressed body.

    Args:
        client (httpx.Client): Caller-owned credential-free client.
        url (str): Validated public replay URL.

    Returns:
        bytes: At most four MiB of response bytes.

    Raises:
        ValueError: If the body exceeds its bound.
    """
    body = bytearray()
    with client.stream("GET", url, timeout=15.0, follow_redirects=False) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            if len(body) + len(chunk) > 4 * 1024 * 1024:
                raise ValueError("Public replay exceeds four MiB")
            body.extend(chunk)
    return bytes(body)


def fetch_replay(base_url: str, share_id: str, *, client: httpx.Client | None = None) -> Trajectory:
    """
    Import only public motion and settlement from a known historical replay.

    Args:
        base_url (str): Explicit HTTPS game origin.
        share_id (str): Public share identifier, without a URL or credentials.
        client (httpx.Client | None): Optional caller-owned transport for replay requests.

    Returns:
        Trajectory: Public path and result with player names and trade history discarded.

    Raises:
        ValueError: If the share identity, metadata, or path is invalid.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", share_id):
        raise ValueError("Use a public share identifier")
    owned = client is None
    transport = client if client is not None else httpx.Client(trust_env=False)
    _LOGGER.info("Reading public historical trajectory")
    try:
        board = fetch_board(base_url, client=transport)
        parser = _RecordParser()
        parser.feed(_read_public(transport, f"{base_url.rstrip('/')}/r/{share_id}").decode("utf-8"))
        metadata = json.loads("".join(parser.data))
        replay = json.loads(_read_public(transport, f"{base_url.rstrip('/')}/r/{share_id}/replay"))
        if not isinstance(metadata, dict) or not isinstance(replay, dict) or not isinstance(replay.get("path"), list):
            raise ValueError("Invalid public replay structure")
        path = replay["path"]
        if not 3 <= len(path) <= 100000 or any(
            not isinstance(point, list)
            or len(point) != 2
            or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in point)
            for point in path
        ):
            raise ValueError("Invalid public replay position data")
        if metadata.get("outcome") not in {"left", "right"} or type(metadata.get("frames")) is not int or metadata["frames"] != len(path):
            raise ValueError("Public replay lacks matching settlement and frame evidence")
        samples = tuple(Sample(index, float(point[0]), float(point[1])) for index, point in enumerate(path))
        outcome: Literal["left", "right"] = "left" if metadata["outcome"] == "left" else "right"
        return Trajectory(
            f"replay-{share_id}",
            "historical",
            board,
            samples,
            start_observed=True,
            result_added=True,
            outcome=outcome,
            complete=True,
        )
    finally:
        if owned:
            transport.close()
