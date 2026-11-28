"""
Track independent drops through launch, motion, landing, and settlement.
"""

from __future__ import annotations

from attrs import define, field

from bouncemarket.game.board import Board
from bouncemarket.game.models import GameState
from bouncemarket.trajectories.records import Arrival, Sample, Trajectory, bottom_contact

__all__ = ["RoundTracker"]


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
