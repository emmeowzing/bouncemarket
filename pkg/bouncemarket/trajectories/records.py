"""
Define immutable motion records and round-completion invariants.
"""

from __future__ import annotations

import math
import re
from typing import Literal

from attrs import frozen

from bouncemarket.game.board import Board

__all__ = ["Sample", "Arrival", "bottom_contact", "Trajectory"]


@frozen
class Sample:
    """
    Retain one measured position in the server's frame clock.

    Attributes:
        frame (int): Zero-based frame within this round.
        x (float): Horizontal center coordinate in board pixels.
        y (float): Vertical center coordinate in board pixels, increasing downward.
    """

    frame: int
    x: float
    y: float


@frozen
class Arrival:
    """
    Retain a public update's local receipt and server-frame relationship.

    Attributes:
        received_seconds (float): Monotonic time relative to the capture session start.
        server_frame (int): Current frame announced by the server.
        first_position (int): First frame in the received position buffer.
        positions_count (int): Number of positions in that buffer.
    """

    received_seconds: float
    server_frame: int
    first_position: int
    positions_count: int


def bottom_contact(samples: tuple[Sample, ...], board: Board) -> Literal["observed", "bracketed", "unobserved"]:
    """
    Distinguish measured bottom contact from a one-frame landing bracket.

    Args:
        samples (tuple[Sample, ...]): Ordered positions from one round only.
        board (Board): Geometry and physical ball radius.

    Returns:
        Literal["observed", "bracketed", "unobserved"]: Contact evidence; a bracket also requires settlement for completion.
    """
    if not samples:
        return "unobserved"
    last = samples[-1]
    floor = board.height - board.ball_r
    if last.y >= floor - 0.11:
        return "observed"
    if len(samples) >= 2:
        previous = samples[-2]
        if last.frame == previous.frame + 1 and last.y > previous.y and 2 * last.y - previous.y >= floor - 0.11:
            return "bracketed"
    return "unobserved"


@frozen
class Trajectory:
    """
    Define one example from the first drop transition through bottom contact and a market result.

    Attributes:
        round_id (str): Local or public-replay identity, never a player credential.
        source (Literal["live", "historical", "synthetic"]): How motion was obtained.
        board (Board): Geometry used for this example.
        samples (tuple[Sample, ...]): Strictly increasing frame-indexed center positions.
        arrivals (tuple[Arrival, ...]): Receipt observations, absent for historical paths without timing evidence.
        fps (float): Server frame frequency in frames per second.
        start_observed (bool): Whether the first-drop transition was observed or recorded by the replay source.
        result_added (bool): Whether a new settlement message or historical result was observed.
        outcome (Literal["left", "right"] | None): Market result for this round.
        complete (bool): True only when launch, contiguous motion, bottom evidence, and settlement are present.
        incomplete_reason (str): Explanation for a partial or interrupted example.
        version (Literal[1]): Stored round-format version.
    """

    round_id: str
    source: Literal["live", "historical", "synthetic"]
    board: Board
    samples: tuple[Sample, ...]
    arrivals: tuple[Arrival, ...] = ()
    fps: float = 60.0
    start_observed: bool = False
    result_added: bool = False
    outcome: Literal["left", "right"] | None = None
    complete: bool = False
    incomplete_reason: str = ""
    version: Literal[1] = 1

    def __attrs_post_init__(self) -> None:
        """
        Validate structural, numerical, and lifecycle invariants before using an example.

        Returns:
            None: This immutable example is validated without changing its inputs.

        Raises:
            ValueError: If frame, geometry, timing, or completion evidence is inconsistent.
        """
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", self.round_id):
            raise ValueError("Use a bounded round identity without path separators")
        if not self.samples or len(self.samples) > 100000 or not math.isfinite(self.fps) or not 1 <= self.fps <= 1000:
            raise ValueError("A trajectory requires 1-100000 samples and a finite frame rate")
        # Board validates its own immutable geometry; wire-schema array rules apply only to decoded JSON.
        frames = [sample.frame for sample in self.samples]
        if (
            any(type(frame) is not int or frame < 0 for frame in frames)
            or any(right <= left for left, right in zip(frames, frames[1:], strict=False))
            or any(not math.isfinite(value) for sample in self.samples for value in (sample.x, sample.y))
        ):
            raise ValueError("Trajectory positions must be finite and frames strictly increasing")
        if any(
            not math.isfinite(arrival.received_seconds)
            or arrival.received_seconds < 0
            or arrival.server_frame < 0
            or arrival.first_position < 0
            or arrival.positions_count < 0
            for arrival in self.arrivals
        ):
            raise ValueError("Invalid arrival timing observations")
        if self.complete and (
            not self.start_observed
            or not self.result_added
            or self.outcome is None
            or frames != list(range(len(frames)))
            or bottom_contact(self.samples, self.board) == "unobserved"
        ):
            raise ValueError("A complete round requires launch, contiguous frames, bottom contact, and a new market result")
        if not self.complete and not self.incomplete_reason:
            raise ValueError("An incomplete round requires an explicit reason")
