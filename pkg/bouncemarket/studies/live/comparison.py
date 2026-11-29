"""
Commit fixed methods against one live stream and preserve matched evaluation evidence.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import cattrs
from attrs import define, field

from bouncemarket.studies.live.predictors import ForecastMethod
from bouncemarket.studies.live.records import OnlinePrediction
from bouncemarket.studies.models.records import ProbabilityPoint

if TYPE_CHECKING:
    from bouncemarket.game.models import GameState
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["AuditStream", "ComparisonRecorder"]

_LOGGER = logging.getLogger(__name__)


class AuditStream(Protocol):
    """
    Describe the narrow caller-owned text sink required for committed forecast evidence.
    """

    def write(self, value: str, /) -> int:
        """
        Append one complete encoded audit record.

        Args:
            value (str): Caller-encoded JSON text.

        Returns:
            int: Number of text characters written.
        """
        ...

    def flush(self) -> None:
        """
        Commit buffered text before receiving a later settlement.

        Returns:
            None: Leaves ownership and final close with the caller.
        """
        ...


@define
class ComparisonRecorder:
    """
    Own shared cutoffs and flush every method's forecast before settlement.

    Attributes:
        methods (tuple[ForecastMethod, ...]): Fixed predictors loaded before collection.
        stream (AuditStream): Caller-owned exclusive audit stream, never containing credentials.
        stride (int): Minimum announced-frame interval between forecast batches.
        completed (dict[str, Trajectory]): Independently saved settled drops.
        predictions (dict[str, list[OnlinePrediction]]): Issued probabilities by method.
        unavailable (dict[str, int]): Explicit abstention counts by method.
        last_frames (dict[str, int]): Most recent common cutoff for each drop.
    """

    methods: tuple[ForecastMethod, ...]
    stream: AuditStream = field(repr=False)
    stride: int = 30
    completed: dict[str, Trajectory] = field(factory=dict)
    predictions: dict[str, list[OnlinePrediction]] = field(factory=dict)
    unavailable: dict[str, int] = field(factory=dict)
    last_frames: dict[str, int] = field(factory=dict)

    def __attrs_post_init__(self) -> None:
        """
        Validate method ownership before any forecast is admitted.

        Returns:
            None: Initializes method-local buffers with unique safe keys.

        Raises:
            ValueError: If methods or cadence are invalid.
        """
        if not self.methods or len({method.key for method in self.methods}) != len(self.methods) or not 1 <= self.stride <= 3600:
            raise ValueError("Use distinct fixed methods and a bounded positive prediction stride")
        self.predictions = {method.key: [] for method in self.methods}
        self.unavailable = {method.key: 0 for method in self.methods}

    def observe(self, trajectory: Trajectory, frame: int) -> None:
        """
        Issue all methods from the same announced prefix while retaining computation delay.

        Args:
            trajectory (Trajectory): Current public snapshot with caller-owned buffered positions.
            frame (int): Last position permitted in every method's inputs.

        Returns:
            None: Appends and flushes each prediction or explicit abstention immediately.
        """
        if frame - self.last_frames.get(trajectory.round_id, -self.stride) < self.stride:
            return
        sample = next(sample for sample in trajectory.samples if sample.frame == frame)
        received = trajectory.arrivals[-1].received_seconds
        batch_started = time.monotonic()
        for method in self.methods:
            started = time.monotonic()
            value = method.predict(trajectory, frame)
            probability = value.probability_right
            event: dict[str, object] = {
                "event": "prediction" if probability is not None else "abstention",
                "method": method.key,
                "round_id": trajectory.round_id,
                "frame": frame,
                "probability_right": probability,
                "pick": None if probability is None else "right" if probability >= 0.5 else "left",
                "received_seconds": received,
                "compute_seconds": time.monotonic() - started,
                "batch_elapsed_seconds": time.monotonic() - batch_started,
                "unavailable_reason": value.unavailable_reason,
            }
            if value.mesh is not None:
                event["server_mesh"] = cattrs.unstructure(value.mesh)
            if value.hypotheses is not None:
                event["native_hypotheses"] = cattrs.unstructure(value.hypotheses)
                event["operational_lower_right"] = value.lower
                event["operational_upper_right"] = value.upper
            if probability is None:
                self.unavailable[method.key] += 1
            else:
                point = ProbabilityPoint(
                    frame, frame / trajectory.fps, sample.y / (trajectory.board.height - trajectory.board.ball_r), probability
                )
                observation = OnlinePrediction(trajectory.round_id, point, received)
                self.predictions[method.key].append(observation)
                event["observation"] = cattrs.unstructure(observation)
            self.stream.write(json.dumps(event, allow_nan=False) + "\n")
            self.stream.flush()
        self.last_frames[trajectory.round_id] = frame

    def settle(self, trajectory: Trajectory) -> None:
        """
        Admit settlement after the collector has saved its independent complete record.

        Args:
            trajectory (Trajectory): Complete launch, landing, and newly published outcome evidence.

        Returns:
            None: Flushes a settlement after the preceding issued forecast events.

        Raises:
            ValueError: If the record is incomplete.
        """
        if not trajectory.complete:
            raise ValueError("Only independently complete rounds may settle live forecasts")
        self.completed[trajectory.round_id] = trajectory
        self.stream.write(json.dumps({"event": "settlement", "round_id": trajectory.round_id, "outcome": trajectory.outcome}) + "\n")
        self.stream.flush()
        self.retire(trajectory.round_id)

    def retire(self, round_id: str) -> None:
        """
        Release ended, abandoned or interrupted inference state without fabricating a settlement.

        Args:
            round_id (str): Round whose observation lifecycle has ended.

        Returns:
            None: Idempotently releases method-owned caches while preserving every committed forecast and result.
        """
        for method in self.methods:
            if method.release_round is not None:
                method.release_round(round_id)

    def market_state(self, trajectory: Trajectory, frame: int, state: GameState) -> None:
        """
        Retain the actual public admission state and executable quotes alongside the same causal forecast clock.

        Args:
            trajectory (Trajectory): Current measured public prefix.
            frame (int): Same update's announced server cutoff.
            state (GameState): Actual public market-open flag, prices and optional one-share costs.

        Returns:
            None: Flushes public quote evidence without computing another forecast or submitting an order.
        """
        event = {
            "event": "market_state",
            "round_id": trajectory.round_id,
            "frame": frame,
            "betting_open": state.betting_open,
            "prices": cattrs.unstructure(state.prices),
            "costs": cattrs.unstructure(state.costs) if state.costs is not None else None,
        }
        self.stream.write(json.dumps(event, allow_nan=False) + "\n")
        self.stream.flush()

    def report(self, output: Path) -> dict[str, object]:
        """
        Score fixed models without fitting and render common-cohort Brier components.

        Args:
            output (Path): Owned study directory for new reports and plots.

        Returns:
            dict[str, object]: Method bindings, independent sample counts, abstentions, and score summaries.
        """
        from bouncemarket.studies.brier.alignment import time_decomposition
        from bouncemarket.studies.brier.inputs import load_online_forecasts
        from bouncemarket.studies.brier.rendering import render_brier_study
        from bouncemarket.studies.live.rendering import render_live_study
        from bouncemarket.studies.live.reporting import write_report
        from bouncemarket.studies.live.scoring import score_predictions

        # Exclude the union of training motion from every method, preserving a common admissible cohort.
        training_ids = tuple(sorted({key for method in self.methods for key in method.training_ids}))
        fingerprints = tuple(sorted({key for method in self.methods for key in method.training_fingerprints}))
        summaries = []
        series = []
        source_digests = []
        for method in self.methods:
            destination = output / method.key
            destination.mkdir()
            predictions = tuple(self.predictions[method.key])
            evaluation = score_predictions(predictions, self.completed, training_ids=training_ids, training_fingerprints=fingerprints)
            report = write_report(
                evaluation,
                predictions,
                self.completed,
                destination,
                training_contract=method.training_contract,
                artifacts=render_live_study(evaluation, destination, label=method.key, training_contract=method.training_contract),
            )
            summaries.append(
                {
                    "method": method.key,
                    "source_sha256": method.source_sha256,
                    "description": method.description,
                    "issued_predictions": len(predictions),
                    "abstentions": self.unavailable[method.key],
                    "unseen_rounds": report["unseen_rounds"],
                    "accuracy": report["accuracy"],
                    "brier_score": report["brier_score"],
                    "report": f"{method.key}/online-evaluation.json",
                }
            )
            forecasts, digest = load_online_forecasts(destination / "online-evaluation.json", max_bytes=256 * 1024 * 1024, label=method.key)
            series.append(forecasts)
            source_digests.append(digest)
        study = time_decomposition(tuple(series))
        render_brier_study(study, output / "brier", source_sha256=tuple(source_digests))
        complete_indices = tuple(index for index, method in enumerate(self.methods) if self.unavailable[method.key] == 0)
        if complete_indices and len(complete_indices) != len(self.methods):
            complete_study = time_decomposition(tuple(series[index] for index in complete_indices))
            render_brier_study(
                complete_study,
                output / "brier-complete-methods",
                source_sha256=tuple(source_digests[index] for index in complete_indices),
            )
        result: dict[str, object] = {
            "complete_live_rounds": len(self.completed),
            "methods": summaries,
            "common_brier_rounds": list(study.round_ids),
            "complete_coverage_methods": [self.methods[index].key for index in complete_indices],
            "brier_scope": "All-method interval retained; a separate full-coverage comparison excludes methods with any abstention",
            "training_exclusion": "Union of every selected method's training IDs and known motion fingerprints",
            "scope": "Fixed methods, shared actually received cutoffs, forecasts flushed before settlement; no orders placed",
            "timing": "Computation is synchronous; audit events retain compute and batch delays. No claim of order execution latency.",
        }
        with (output / "live-comparison.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        _LOGGER.info("Compared %d fixed methods on %d shared live drops", len(self.methods), len(self.completed))
        return result
