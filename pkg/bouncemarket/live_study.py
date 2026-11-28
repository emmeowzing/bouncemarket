"""
Commit NN predictions during live reception and score them only after independent settlement.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
from attrs import define, field, frozen

from bouncemarket.figures import create_figure, save_figure, theme
from bouncemarket.model_studies import DepthScore, ProbabilityPoint
from bouncemarket.modeling import motion_fingerprint, predict_probability

if TYPE_CHECKING:
    from typing import TextIO

    from bouncemarket.study import PathClassifier
    from bouncemarket.trajectories import Trajectory

__all__ = ["LiveRecorder", "OnlinePrediction"]

_LOGGER = logging.getLogger(__name__)


@frozen
class OnlinePrediction:
    """
    Bind a causal probability to the actual receipt cutoff that produced it.

    Attributes:
        round_id (str): Independent collector-generated round identity.
        point (ProbabilityPoint): Current server frame, measured depth, and fixed NN output.
        received_seconds (float): Local monotonic receipt offset within this session.
    """

    round_id: str
    point: ProbabilityPoint
    received_seconds: float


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
        unseen = {
            key: value
            for key, value in self.completed.items()
            if key not in self.training_ids and motion_fingerprint(value) not in self.model.training_fingerprints
        }
        selected = tuple(item for item in self.predictions if item.round_id in unseen)
        truth = np.asarray([float(unseen[item.round_id].outcome == "right") for item in selected])
        probability = np.asarray([item.point.probability_right for item in selected])
        scores = []
        for depth in (index / 10 for index in range(1, 10)):
            first = [next((item for item in selected if item.round_id == key and item.point.depth >= depth), None) for key in unseen]
            points = [item for item in first if item is not None]
            p = np.asarray([item.point.probability_right for item in points])
            y = np.asarray([float(unseen[item.round_id].outcome == "right") for item in points])
            scores.append(
                DepthScore(
                    depth,
                    len(points),
                    float(np.mean((p >= 0.5) == (y >= 0.5))) if len(points) else None,
                    float(np.mean((p - y) ** 2)) if len(points) else None,
                )
            )
        artifacts: dict[str, str] = {}
        if selected:
            from bouncemarket.brier import ForecastSeries, ScoredForecast, render_brier_study, time_decomposition

            forecasts = tuple(
                ScoredForecast(
                    item.round_id,
                    item.point.frame,
                    item.point.seconds,
                    item.point.probability_right,
                    int(unseen[item.round_id].outcome == "right"),
                )
                for item in selected
            )
            brier = time_decomposition((ForecastSeries("Committed live NN", forecasts, "online_committed"),))
            render_brier_study(brier, output / "brier")
            palette = theme()
            figure, axes = create_figure(
                "NN decisions during live drops",
                "What did the fixed NN predict before each live market result arrived?",
                rows=min(3, len(unseen)),
            )
            from matplotlib.ticker import FormatStrFormatter

            for index, (axis, (key, trajectory)) in enumerate(zip(axes, list(unseen.items())[:3], strict=True)):
                trace_points = [item.point for item in selected if item.round_id == key]
                axis.plot(
                    [item.seconds for item in trace_points],
                    [item.probability_right for item in trace_points],
                    color=palette.colors[index % 3],
                    label=f"Live drop {index + 1}",
                )
                axis.axhline(0.5, color=palette.foreground, linestyle=":", label="Decision threshold")
                axis.axhline(
                    float(trajectory.outcome == "right"),
                    color=palette.colors[1],
                    linestyle="--",
                    label=f"Published result: {trajectory.outcome}",
                )
                axis.set(xlabel="Round time (seconds)", ylabel="P(right)", ylim=(-0.04, 1.04))
                axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                axis.legend(fontsize=8)
            artifacts["live-confidence.png"] = save_figure(figure, output / "live-confidence.png")
            depth_figure, depth_axes = create_figure(
                "Live NN accuracy versus depth", "How early were these unseen live outcomes predicted correctly?", rows=2
            )
            for axis, attribute in zip(depth_axes, ("accuracy", "brier_score"), strict=True):
                axis.plot(
                    [score.depth for score in scores], [getattr(score, attribute) for score in scores], marker="o", color=palette.colors[0]
                )
                axis.set(
                    xlabel="First received prediction at or beyond depth / floor depth",
                    ylabel=attribute.replace("_", " "),
                    ylim=(-0.04, 1.04),
                )
            artifacts["live-accuracy-depth.png"] = save_figure(depth_figure, output / "live-accuracy-depth.png")
        report: dict[str, object] = {
            "complete_rounds": len(self.completed),
            "unseen_rounds": len(unseen),
            "training_overlap_excluded": len(self.completed) - len(unseen),
            "training_motion_binding": self.model.training_fingerprint_contract,
            "eligible_round_ids": sorted(unseen),
            "committed_predictions": len(self.predictions),
            "scored_predictions": len(selected),
            "accuracy": float(np.mean((probability >= 0.5) == (truth >= 0.5))) if len(selected) else None,
            "brier_score": float(np.mean((probability - truth) ** 2)) if len(selected) else None,
            "by_depth": cattrs.unstructure(scores),
            "predictions": cattrs.unstructure(self.predictions),
            "settlements": {key: item.outcome for key, item in self.completed.items()},
            "artifacts": artifacts,
            "scope": (
                "Online predictions committed before settlement; prefix scores share drops. "
                "Two or three drops provide limited accuracy evidence."
            ),
            "depth_measurement": (
                "First actually received prediction at or beyond each threshold, one per independently settled unseen drop"
            ),
        }
        with (output / "online-evaluation.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        _LOGGER.info("Scored %d online predictions from %d unseen complete live drops", len(selected), len(unseen))
        return report
