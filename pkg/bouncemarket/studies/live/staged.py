"""
Score fresh drops before learning their labels, then retain validation-selected portable CPU checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from attrs import define, field

from bouncemarket.game.capture import capture_rounds
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.datasets import combine_datasets, dataset_rounds
from bouncemarket.learning.evaluation import evaluate_model
from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.training import train_model

if TYPE_CHECKING:
    from typing import TextIO

    from bouncemarket.game.models import GameState, PlayerConfig
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["StageRecorder", "run_staged_study"]

_LOGGER = logging.getLogger(__name__)


@define
class StageRecorder:
    """
    Own one stage's fixed predictors and flush causal observations before admitting settlements.

    Attributes:
        baseline (PathClassifier): Initial fixed reference, never retrained during the campaign.
        incumbent (PathClassifier): Previously selected weights, fixed throughout this stage.
        stream (TextIO): Caller-owned exclusive public JSON Lines stream.
        excluded_motion (frozenset[str]): Known fitting motion excluded from online score evidence.
        offset (int): Number of independently complete drops in earlier stages.
        stride (int): Minimum frame interval between shared predictions.
        latest (dict[str, dict[str, object]]): Last actually observed-open shared forecast for each drop.
        scores (list[dict[str, object]]): One explicit score or abstention per independently settled drop.
        exclusion_reason (str): Caller-owned explanation for motion in the excluded set.
    """

    baseline: PathClassifier
    incumbent: PathClassifier
    stream: TextIO = field(repr=False)
    excluded_motion: frozenset[str]
    offset: int = 0
    stride: int = 15
    latest: dict[str, dict[str, object]] = field(factory=dict)
    scores: list[dict[str, object]] = field(factory=list)
    exclusion_reason: str = "repeated training motion"

    def observe(self, trajectory: Trajectory, frame: int, state: GameState) -> None:
        """
        Flush both predictions from the same announced prefix while the server reports an open market.

        Args:
            trajectory (Trajectory): Caller-owned current snapshot, potentially containing buffered future coordinates.
            frame (int): Last announced position admitted to either model's inputs.
            state (GameState): Same update's public market admission status.

        Returns:
            None: Appends probabilities without reading a label, fitting weights or placing orders.
        """
        previous = self.latest.get(trajectory.round_id)
        if not state.betting_open or previous is not None and frame - int(str(previous["frame"])) < self.stride:
            return
        started = time.monotonic()
        prediction: dict[str, object] = {
            "event": "prediction",
            "round_id": trajectory.round_id,
            "frame": frame,
            "betting_open": True,
            "received_seconds": trajectory.arrivals[-1].received_seconds,
            "baseline_probability_right": predict_probability(self.baseline, trajectory, frame),
            "adaptive_probability_right": predict_probability(self.incumbent, trajectory, frame),
            "compute_seconds": time.monotonic() - started,
        }
        self.stream.write(json.dumps(prediction, allow_nan=False) + "\n")
        self.stream.flush()
        self.latest[trajectory.round_id] = prediction

    def settle(self, trajectory: Trajectory) -> None:
        """
        Score the last committed observed-open pair only after independent complete settlement.

        Args:
            trajectory (Trajectory): Collector-saved complete launch-to-result record.

        Returns:
            None: Flushes one scored drop with its original forecast cutoff and explicit overlap/abstention state.

        Raises:
            ValueError: If settlement is incomplete or repeated.
        """
        if not trajectory.complete or any(item["round_id"] == trajectory.round_id for item in self.scores):
            raise ValueError("Staged scoring requires one independent complete settlement per drop")
        prediction = self.latest.get(trajectory.round_id)
        repeated = motion_fingerprint(trajectory) in self.excluded_motion
        score: dict[str, object] = {
            "event": "settlement",
            "drop_number": self.offset + len(self.scores) + 1,
            "round_id": trajectory.round_id,
            "outcome": trajectory.outcome,
            "eligible": prediction is not None and not repeated,
            "abstention": self.exclusion_reason if repeated else "no observed-open forecast" if prediction is None else "",
            "forecast": prediction,
        }
        self.scores.append(score)
        self.stream.write(json.dumps(score, allow_nan=False) + "\n")
        self.stream.flush()
        _LOGGER.info("Scored independent drop %d from committed observed-open forecasts", score["drop_number"])


def _write_progress(output: Path, report: dict[str, object]) -> None:
    """
    Replace this campaign's progress snapshot only after its complete JSON bytes exist.

    Args:
        output (Path): Exclusively owned campaign root.
        report (dict[str, object]): Non-sensitive measured state and immutable model bindings.

    Returns:
        None: Atomically publishes the report; original forecasts remain in append-only stage streams.
    """
    temporary = output / "data/progress.tmp"
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(output / "data/progress.json")


def _commit_stage(output: Path, exported: Path, count: int) -> str:
    """
    Sign a local checkpoint of only this campaign's retained evidence and selected model.

    Args:
        output (Path): Study directory beneath the existing checkout.
        exported (Path): Explicit portable model destination beneath that same checkout.
        count (int): Actual complete-drop count, not the requested target.

    Returns:
        str: New signed local commit revision; the calling operator owns remote publication.
    """
    subprocess.run(["git", "add", "--", str(output), str(exported)], check=True)
    subprocess.run(["git", "commit", "-S", "-m", f"Checkpoint staged live learning through drop {count}"], check=True)
    subprocess.run(["git", "verify-commit", "HEAD"], check=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def run_staged_study(
    config: PlayerConfig,
    datasets: tuple[Path, ...],
    baseline_path: Path,
    output: Path,
    exported: Path,
    *,
    target: int = 50,
    stage_size: int = 5,
    seconds_per_stage: float = 600,
    epochs: int = 200,
    seed: int = 7,
    commit_best: bool = False,
    max_bytes: int = 256 * 1024 * 1024,
    render: bool = True,
) -> dict[str, object]:
    """
    Capture bounded fresh stages, score before fitting, and select checkpoints against one frozen validation cohort.

    Args:
        config (PlayerConfig): Explicit origin and existing secret-manager or encrypted-observer credential.
        datasets (tuple[Path, ...]): Original complete development and validation records, never a future live sample.
        baseline_path (Path): Existing portable model with the original whole-round validation identities.
        output (Path): New study root for retained observations, candidate weights, progress and accuracy plots.
        exported (Path): Explicit default-model destination updated only when fixed-validation Brier improves.
        target (int): Total newly completed drops, between one and 1000.
        stage_size (int): Maximum new drops before each fitting boundary.
        seconds_per_stage (float): Finite connection budget per stage, between one and 3600 seconds.
        epochs (int): Fixed CPU training budget, selected before fresh labels arrive.
        seed (int): Replayable parameter initialization and stable training order.
        commit_best (bool): Require a clean existing checkout and sign each completed stage's local checkpoint.
        max_bytes (int): Aggregate byte budget for the original stored dataset inputs.
        render (bool): Render stage figures locally; False defers presentation to a separate CI consumer.

    Returns:
        dict[str, object]: Actual sample coverage, stage/model bindings and prequential results, including a partial final stage.

    Raises:
        ValueError: If custody, source partitions, output ownership or execution limits cannot be established.
    """
    if (
        not 1 <= target <= 1000
        or not 1 <= stage_size <= target
        or not math.isfinite(seconds_per_stage)
        or not 1 <= seconds_per_stage <= 3600
        or not 1 <= epochs <= 1000
        or not 0 <= seed <= 2**32 - 2
        or output.exists()
    ):
        raise ValueError("Use a new study directory and bounded positive capture, stage and training budgets")
    if commit_best:
        status = subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout
        signing = subprocess.run(["git", "config", "--get", "commit.gpgsign"], check=True, capture_output=True, text=True).stdout.strip()
        root = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], check=True, capture_output=True, text=True).stdout.strip())
        if status or signing != "true" or any(not path.resolve().is_relative_to(root) for path in (output, exported)):
            raise ValueError("Signed staged checkpoints require a clean existing checkout, enabled signing and in-repository outputs")
    base = combine_datasets(datasets, max_bytes=max_bytes)
    metadata = json.loads(baseline_path.read_bytes())
    validation_ids = tuple(metadata["test_rounds"])
    baseline, training_ids = load_model(baseline_path)
    available = {trajectory.round_id for trajectory in base}
    if (
        not validation_ids
        or not set(validation_ids) < available
        or set(validation_ids).intersection(training_ids)
        or set(training_ids) | set(validation_ids) != available
    ):
        raise ValueError("The baseline must bind every supplied source round to its original separate training or validation partition")
    validation = tuple(trajectory for trajectory in base if trajectory.round_id in validation_ids)
    best = float(str(evaluate_model(baseline, validation, training_ids)["brier_score"]))
    output.mkdir(parents=True)
    (output / "data/checkpoints").mkdir(parents=True)
    initial = output / "data/baseline.json"
    shutil.copyfile(baseline_path, initial)
    exported.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != baseline_path.resolve():
        shutil.copyfile(initial, exported)
    incumbent_path = initial
    acquisition = datetime.now(UTC).date().isoformat()
    stages: list[dict[str, object]] = []
    scores: list[dict[str, object]] = []
    live: tuple[Trajectory, ...] = ()
    report: dict[str, object] = {
        "version": 1,
        "target": target,
        "stage_size": stage_size,
        "epochs": epochs,
        "seed": seed,
        "validation_ids": list(validation_ids),
        "development_sha256": dataset_fingerprint(base),
        "baseline_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
        "selection": "Lowest Brier on the frozen original validation cohort; repeated selection is not an independent test",
        "online_scope": "One last committed observed-open forecast per independent fresh drop; scored before learning that drop",
        "timing": "Observed-open state with retained computation time; no claim of executed order latency",
        "stages": stages,
        "scores": scores,
        "complete_drops": 0,
        "orders_placed": 0,
    }
    _write_progress(output, report)

    # Every capture closes before fitting, so no new round is scored with weights trained on its later outcome.
    while len(live) < target:
        stage = len(stages) + 1
        directory = output / "data" / acquisition / f"stage-{stage:03d}"
        directory.mkdir(parents=True)
        incumbent, _ = load_model(incumbent_path)
        active_digest = hashlib.sha256(incumbent_path.read_bytes()).hexdigest()
        count = 0
        with (directory / "events.jsonl").open("x", encoding="utf-8") as stream:
            recorder = StageRecorder(baseline, incumbent, stream, frozenset(motion_fingerprint(item) for item in base + live), len(live))
            try:
                count = capture_rounds(
                    config,
                    directory / "rounds",
                    rounds=min(stage_size, target - len(live)),
                    seconds=seconds_per_stage,
                    on_market=recorder.observe,
                    on_round=recorder.settle,
                )
            finally:
                scores.extend(recorder.scores)
                report["complete_drops"] = len(live) + len(recorder.scores)
                _write_progress(output, report)
        if not count:
            break
        live += dataset_rounds(directory / "rounds")
        candidate = output / "data/checkpoints" / f"candidate-{stage:03d}.json"
        trained = train_model(
            base + live, candidate, seed=seed, epochs=epochs, specification=baseline.specification, validation_ids=validation_ids
        )
        evaluation = trained["evaluation"]
        if not isinstance(evaluation, dict):
            raise ValueError("Candidate training did not return its fixed-validation evidence")
        score = float(str(evaluation["brier_score"]))
        improved = score < best
        if improved:
            best, incumbent_path = score, candidate
            shutil.copyfile(candidate, exported)
        stages.append(
            {
                "stage": stage,
                "complete_drops": len(live),
                "candidate_validation_brier": score,
                "best_validation_brier": best,
                "selected": improved,
                "active_model_sha256": active_digest,
                "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
                "selected_model_sha256": hashlib.sha256(incumbent_path.read_bytes()).hexdigest(),
                "training_rounds": trained["training_rounds"],
                "validation_rounds": trained["test_rounds"],
            }
        )
        report["complete_drops"] = len(live)
        report["selected_model_sha256"] = hashlib.sha256(incumbent_path.read_bytes()).hexdigest()
        _write_progress(output, report)
        from bouncemarket.studies.live.staged_rendering import record_staged_plots, render_staged_study

        if render:
            render_staged_study(tuple(scores), tuple(stages), output)
            record_staged_plots(output, hashlib.sha256((output / "data/progress.json").read_bytes()).hexdigest())
        _LOGGER.info(
            "Completed stage %d: %d/%d fresh drops; candidate selected=%s; validation Brier %.6f", stage, len(live), target, improved, best
        )
        if commit_best:
            revision = _commit_stage(output, exported, len(live))
            _LOGGER.info("Retained stage %d in signed local commit %s", stage, revision[:12])
    return report
