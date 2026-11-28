"""
Commit forecasts before independent settlement and own live-study state.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
from attrs import define, field

from bouncemarket.learning.inference import predict_probability
from bouncemarket.studies.models.records import ProbabilityPoint

if TYPE_CHECKING:
    from typing import TextIO

    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory
from bouncemarket.studies.live.records import OnlinePrediction

__all__ = ["LiveRecorder"]

_LOGGER = logging.getLogger(__name__)


@define
class LiveRecorder:
    """
    Own pre-settlement predictions and append them immediately to a caller-owned audit stream.

    Attributes:
        model (PathClassifier): Fixed CPU model, never fitted during this session.
        training_ids (tuple[str, ...]): Original training identities for overlap exclusion.
        stream (TextIO): Caller-owned exclusive JSON Lines evidence file.
        stride (int): Minimum server-frame interval between committed predictions.
        predictions (list[OnlinePrediction]): Predictions produced while frames arrived.
        completed (dict[str, Trajectory]): Complete independently settled round evidence.
        last_frames (dict[str, int]): Last prediction cutoff for each round.
    """

    model: PathClassifier
    training_ids: tuple[str, ...]
    stream: TextIO = field(repr=False)
    stride: int = 30
    predictions: list[OnlinePrediction] = field(factory=list)
    completed: dict[str, Trajectory] = field(factory=dict)
    last_frames: dict[str, int] = field(factory=dict)

    def observe(self, trajectory: Trajectory, frame: int) -> None:
        """
        Commit a probability from the announced prefix before any later settlement is admitted.

        Args:
            trajectory (Trajectory): Current tracker snapshot, including availability metadata.
            frame (int): Current server frame; buffered future positions are excluded by feature extraction.

        Returns:
            None: Appends and flushes a public prediction event when the stride is reached.
        """
        if frame - self.last_frames.get(trajectory.round_id, -self.stride) < self.stride:
            return
        sample = next(sample for sample in trajectory.samples if sample.frame == frame)
        point = ProbabilityPoint(
            frame,
            frame / trajectory.fps,
            sample.y / (trajectory.board.height - trajectory.board.ball_r),
            predict_probability(self.model, trajectory, frame),
        )
        observation = OnlinePrediction(trajectory.round_id, point, trajectory.arrivals[-1].received_seconds)
        self.predictions.append(observation)
        self.last_frames[trajectory.round_id] = frame
        self.stream.write(json.dumps({"event": "prediction", "observation": cattrs.unstructure(observation)}, allow_nan=False) + "\n")
        self.stream.flush()

    def settle(self, trajectory: Trajectory) -> None:
        """
        Admit a result only after the collector has validated and saved a complete round.

        Args:
            trajectory (Trajectory): Complete launch, landing, and newly published result evidence.

        Returns:
            None: Records the settlement after all previously emitted predictions.

        Raises:
            ValueError: If incomplete evidence is passed to the settlement callback.
        """
        if not trajectory.complete:
            raise ValueError("Only complete independent rounds may settle live prediction evidence")
        self.completed[trajectory.round_id] = trajectory
        self.stream.write(json.dumps({"event": "settlement", "round_id": trajectory.round_id, "outcome": trajectory.outcome}) + "\n")
        self.stream.flush()

    def report(self, output: Path) -> dict[str, object]:
        """
        Score committed live predictions, retain partials, and plot only actual received cutoffs.

        Args:
            output (Path): Owned session directory for new JSON and optional PNG evidence.

        Returns:
            dict[str, object]: Small-sample live metrics, depth counts, overlap exclusions, and artifact bindings.
        """
        from bouncemarket.studies.live.rendering import render_live_study
        from bouncemarket.studies.live.reporting import write_report
        from bouncemarket.studies.live.scoring import score_predictions

        # Freeze this report's observation inventory before handing it to pure scoring and rendering.
        predictions = tuple(self.predictions)
        evaluation = score_predictions(
            predictions,
            self.completed,
            training_ids=self.training_ids,
            training_fingerprints=self.model.training_fingerprints,
        )
        artifacts = render_live_study(evaluation, output, model=self.model, training_contract=self.model.training_fingerprint_contract)
        return write_report(
            evaluation,
            predictions,
            self.completed,
            output,
            training_contract=self.model.training_fingerprint_contract,
            artifacts=artifacts,
        )
