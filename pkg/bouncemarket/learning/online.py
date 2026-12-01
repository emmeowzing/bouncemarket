"""
Coordinate bounded settled-round training without blocking live CPU decisions.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

from attrs import asdict, frozen

from bouncemarket import env
from bouncemarket.interruptions import defer_cancellation
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.datasets import combine_datasets
from bouncemarket.learning.devices import resolve_device
from bouncemarket.learning.evaluation import evaluate_model
from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.learning.limits import MAX_COHORT_BYTES, MAX_MODEL_BYTES, MAX_TRAINING_ROUNDS, MAX_VALIDATION_ROUNDS
from bouncemarket.learning.lineage import LineageJournal, checkpoint_metadata, checkpoint_rounds, entry_from_round
from bouncemarket.learning.online_worker import TrainingRequest, encode_training_request
from bouncemarket.storage import publish_bytes, replace_bytes
from bouncemarket.studies.live.predictors import ForecastMethod, neural_method
from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory

if TYPE_CHECKING:
    from types import TracebackType
    from typing import TextIO

    from bouncemarket.trajectories.records import Trajectory

__all__ = ["OnlineLearner", "ValidationScore"]

_LOGGER = logging.getLogger(__name__)


@frozen
class ValidationScore:
    """
    Freeze the declared gate rather than selecting weights on live betting outcomes.

    Attributes:
        brier (float): Mean squared probability error on the frozen cohort.
        accuracy (float): Matching prefix accuracy on exactly the same whole-round cohort.
    """

    brier: float
    accuracy: float

    def __attrs_post_init__(self) -> None:
        """
        Reject missing or nonfinite gate evidence.

        Returns:
            None: Confirms both scores are finite probabilities.

        Raises:
            ValueError: If either score is invalid.
        """
        if any(type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 1 for value in (self.brier, self.accuracy)):
            raise ValueError("Validation requires finite Brier and accuracy scores between zero and one")

    def improves(self, incumbent: ValidationScore) -> bool:
        """
        Apply a fixed strict Brier improvement and nondecreasing accuracy gate.

        Args:
            incumbent (ValidationScore): Current champion measured on the same frozen cohort.

        Returns:
            bool: Whether Brier improves by more than one millionth without reducing prefix accuracy.
        """
        return self.brier < incumbent.brier - 1e-6 and self.accuracy >= incumbent.accuracy


class OnlineLearner:
    """
    Own one accelerator subprocess, a frozen validation cohort and pending round-boundary promotion.

    Attributes:
        score (ValidationScore): Incumbent score on the original fixed validation cohort.
        device (str): Resolved training backend, independent of CPU inference.
        window (int): Maximum retained fitting cohort, preserving original training anchors before recent live rounds.
        completed_fits (int): Number of successful numerical worker receipts.
        promotions (int): Number of admitted round-boundary model replacements.
        checkpoint (Path): Stable latest adopted weights, with sibling inputs and cumulative lineage for explicit restart.
    """

    score: ValidationScore
    device: str
    window: int
    completed_fits: int
    promotions: int
    checkpoint: Path

    def __init__(
        self,
        model: Path | None,
        directories: tuple[Path, ...],
        output: Path,
        *,
        device: str,
        epochs: int,
        every: int,
        window: int | None = None,
    ) -> None:
        """
        Validate original partitions and retain immutable local inputs before opening any game connection.

        Args:
            model (Path | None): Original portable neural artifact, or the packaged default.
            directories (tuple[Path, ...]): Explicit development records supplying its exact training and validation identities.
            output (Path): New private learner directory beneath the session output.
            device (str): Requested accelerator; auto resolves once without silently substituting an explicit GPU.
            epochs (int): One-to-1000 optimizer steps per batch.
            every (int): New settled independent rounds per batch, from one to 100.
            window (int | None): Four-to-10000 retained training rounds; None reserves 512 recent slots beyond original anchors.

        Raises:
            ValueError: If source bindings, independent cohorts or workload limits are unavailable.
        """
        if (
            not 1 <= epochs <= 1000
            or not 1 <= every <= 100
            # Reject boolean capacities before comparing the bounded number of retained fitting inputs.
            or (window is not None and (type(window) is not int or not 4 <= window <= MAX_TRAINING_ROUNDS))
        ):
            raise ValueError("Use --train-epochs 1-1000, --train-every 1-100 and --training-window 4-10000")
        self.device = resolve_device(device).type
        self.epochs, self.every = epochs, every
        original, identities = load_model(model, device="cpu")
        data = model.read_bytes() if model is not None else files("bouncemarket").joinpath("assets/default-model.json").read_bytes()
        payload = json.loads(data)
        validation_ids = payload.get("test_rounds")
        if not isinstance(validation_ids, list) or not validation_ids or any(not isinstance(item, str) for item in validation_ids):
            raise ValueError("Live learning requires a neural model with a recorded nonempty fixed validation partition")
        checkpoint = checkpoint_metadata(payload.get("online")) if payload.get("version") == 4 else None
        fitting_ids = tuple(payload["training_rounds"])
        expected_fingerprints = payload.get("training_motion_sha256")
        if not isinstance(expected_fingerprints, list):
            raise ValueError("Live learning requires recorded numeric training-motion bindings")
        records = (
            checkpoint_rounds(model.parent, checkpoint)
            if checkpoint is not None and model is not None
            else {item.round_id: item for item in combine_datasets(directories, max_bytes=MAX_COHORT_BYTES)}
        )
        if not set((*fitting_ids, *validation_ids)) <= set(records):
            raise ValueError("Supply --learning-data containing every original training and fixed validation round")
        training = tuple(records[key] for key in fitting_ids)
        self._validation = tuple(records[key] for key in validation_ids)
        anchor_count = len(checkpoint.anchors) if checkpoint is not None else len(training)
        self.window = window if window is not None else min(MAX_TRAINING_ROUNDS, max(512, len(training), anchor_count + 512))
        if (
            not 4 <= len(training) <= MAX_TRAINING_ROUNDS
            or len(training) > self.window
            or not 1 <= len(self._validation) <= MAX_VALIDATION_ROUNDS
            or set(identities).intersection(validation_ids)
            or tuple(motion_fingerprint(item) for item in training) != tuple(expected_fingerprints)
            or len({motion_fingerprint(item) for item in (*training, *self._validation)}) != len(training) + len(self._validation)
            or payload.get("input_sha256") != dataset_fingerprint((*training, *self._validation))
        ):
            raise ValueError("Live learning requires matching original motion bindings and disjoint bounded whole-round cohorts")
        evaluation = evaluate_model(original, self._validation, identities)
        self.score = _score(evaluation)
        self._output = output.resolve()
        self._output.mkdir(parents=True, exist_ok=False, mode=0o700)
        self._training = list(training)
        self._anchors = checkpoint.anchors if checkpoint is not None else fitting_ids
        self._original_count = len(self._anchors)
        self._window_notice = False
        self._paths: list[str] = []
        self._validation_paths: list[str] = []
        names = tuple(item.file for item in (*checkpoint.training, *checkpoint.validation)) if checkpoint is not None else ()
        for index, item in enumerate((*training, *self._validation)):
            path = self._output / (names[index] if names else f"round-{index:06d}.json")
            save_trajectory(item, path)
            (self._paths if index < len(training) else self._validation_paths).append(str(path))
        prior_lineage = original.training_lineage
        self._lineage = LineageJournal(
            self._output / "training-lineage.jsonl",
            prior_lineage.entries if prior_lineage is not None else tuple(entry_from_round(item) for item in training),
            previous=(model.parent, prior_lineage) if model is not None and prior_lineage is not None else None,
        )
        # Historical exclusions stay compact and survive both fitting-window eviction and explicit run-over-run restart.
        snapshot = self._lineage.snapshot()
        self._known: dict[str, str | None] = {entry.motion_sha256: entry.outcome for entry in snapshot.entries}
        self._known.update({motion_fingerprint(item): item.outcome for item in self._validation})
        self._known_ids = {*snapshot.identities, *(item.round_id for item in self._validation)}
        self._active_path = self._output / "initial.json"
        publish_bytes(data, self._active_path)
        self.checkpoint = self._output / "incumbent.json"
        self._checkpoint_sha = publish_bytes(data, self.checkpoint)
        self._validation_sha = dataset_fingerprint(self._validation)
        self._submitted_sha = ""
        self._process: subprocess.Popen[bytes] | None = None
        self._request: TrainingRequest | None = None
        self._log: TextIO | None = None
        self._pending: tuple[Path, ValidationScore] | None = None
        self._new_rounds = 0
        self._version = 0
        self._closed = False
        self.completed_fits = self.promotions = 0
        self._write(
            "validation.json",
            {
                "validation_sha256": self._validation_sha,
                "rounds": validation_ids,
                "score": asdict(self.score),
                "training_window": self.window,
                "original_training_rounds": self._original_count,
                "original_training_ids": self._anchors,
            },
        )
        _LOGGER.info(
            "Live learner ready: CPU inference; training=%s training_rounds=%d frozen_validation_rounds=%d",
            self.device,
            len(training),
            len(self._validation),
        )

    def _write(self, name: str, payload: dict[str, object]) -> None:
        """
        Exclusively retain one immutable local learner receipt.

        Args:
            name (str): Runtime-owned bounded filename beneath this learner directory.
            payload (dict[str, object]): Numerical or source-binding data without account credentials.

        Returns:
            None: Publishes private finite JSON with the existing exclusive storage primitive.
        """
        publish_bytes((json.dumps(payload, indent=2, allow_nan=False) + "\n").encode(), self._output / name)

    def observe_settlement(self, trajectory: Trajectory) -> None:
        """
        Admit a newly settled whole round only after its live prediction was scored.

        Conflicting labels or changed motion for a known identity propagate ValueError from admission.

        Args:
            trajectory (Trajectory): Collector-owned settled record; incomplete and duplicate motion never enter fitting.

        Returns:
            None: Coalesces new independent data while at most one worker runs.

        """
        with defer_cancellation():
            self._admit_settlement(trajectory)

    def _admit_settlement(self, trajectory: Trajectory) -> None:
        """
        Publish one admitted trajectory and its lineage before updating the rolling fitting state.

        Args:
            trajectory (Trajectory): Independently settled immutable public motion.

        Returns:
            None: Preserves one logical admission through deferred cancellation.

        Raises:
            ValueError: If a lifetime identity or settlement label conflicts with earlier admission.
        """
        if self._closed or not trajectory.complete or not trajectory.result_added or trajectory.outcome is None:
            return
        fingerprint = motion_fingerprint(trajectory)
        if fingerprint in self._known:
            if self._known[fingerprint] != trajectory.outcome:
                raise ValueError("Repeated online motion has conflicting settlement labels")
            return
        if trajectory.round_id in self._known_ids:
            raise ValueError("Online round identity changed its motion")
        if len(self._training) >= self.window and len(self._training) == self._original_count:
            if not self._window_notice:
                _LOGGER.warning("Original training fills the configured window; live admission is paused")
                self._window_notice = True
            return
        path = self._output / f"round-{len(self._known):06d}.json"
        save_trajectory(trajectory, path)
        # Bind the worker request to the exact typed snapshot it will load, including JSON float normalization.
        admitted = load_trajectory(path)
        self._lineage.append(entry_from_round(admitted))
        if len(self._training) >= self.window:
            # Evict only a recent live input; immutable files remain available to any in-flight worker and later replay.
            self._training.pop(self._original_count)
            self._paths.pop(self._original_count)
            if not self._window_notice:
                _LOGGER.info(
                    "Rolling live training window: total=%d pinned_original=%d recent_live=%d",
                    self.window,
                    self._original_count,
                    self.window - self._original_count,
                )
                self._window_notice = True
        self._training.append(admitted)
        self._paths.append(str(path))
        self._known[fingerprint] = trajectory.outcome
        self._known_ids.add(trajectory.round_id)
        self._new_rounds += 1
        self.poll()

    def poll(self) -> None:
        """
        Collect finished work without waiting and start a coalesced immutable batch when due.

        Returns:
            None: Leaves the incumbent active on failure, rejection or ongoing GPU work.

        Raises:
            ValueError: If a finished receipt contradicts its immutable cohort or candidate bytes.
        """
        if self._closed:
            return
        if self._process is not None and self._process.poll() is not None:
            process, request = self._process, self._request
            self._process = None
            if self._log is not None:
                self._log.close()
                self._log = None
            if request is None:
                raise ValueError("Live trainer lost its owned request")
            if process.returncode == 0:
                with Path(request.result).open("rb") as stream:
                    data = stream.read(65537)
                if len(data) > 65536:
                    raise ValueError("Live training receipt exceeds 64 KiB")
                receipt = json.loads(data)
                candidate = Path(request.candidate)
                if candidate.is_symlink() or not candidate.is_file() or candidate.stat().st_size > MAX_MODEL_BYTES:
                    raise ValueError("Live candidate must be an owned bounded weight file")
                if (
                    receipt.get("validation_sha256") != self._validation_sha
                    or receipt.get("training_sha256") != self._submitted_sha
                    or receipt.get("validation_rounds") != len(self._validation)
                    or receipt.get("candidate_sha256") != hashlib.sha256(candidate.read_bytes()).hexdigest()
                    or request.lineage is not None
                    and receipt.get("lineage_count") != request.lineage.count
                ):
                    raise ValueError("Live candidate or fixed validation receipt changed")
                score = _score(receipt)
                self.completed_fits += 1
                if score.improves(self.score) and (self._pending is None or score.improves(self._pending[1])):
                    self._pending = candidate, score
                _LOGGER.info(
                    "Live training completed: version=%d brier=%.6f accuracy=%.4f gate=%s",
                    self._version,
                    score.brier,
                    score.accuracy,
                    "eligible" if score.improves(self.score) else "rejected",
                )
            else:
                _LOGGER.warning("Live training worker exited %s; incumbent retained; see private training log", process.returncode)
        if self._process is None and self._new_rounds >= self.every:
            self._start()

    def _start(self) -> None:
        """
        Launch one explicit immutable batch without passing the game bearer credential.

        Returns:
            None: Starts a supervised child process and resets only the admitted new-round counter.
        """
        self._version += 1
        self._submitted_sha = dataset_fingerprint(tuple(self._training))
        self._request = TrainingRequest(
            tuple(self._paths),
            tuple(self._validation_paths),
            str(self._active_path),
            str(self._output / f"candidate-{self._version:04d}.json"),
            str(self._output / f"result-{self._version:04d}.json"),
            self.device,
            self.epochs,
            anchors=self._anchors,
            lineage=self._lineage.reference(),
        )
        request_path = self._output / f"request-{self._version:04d}.json"
        publish_bytes(encode_training_request(self._request), request_path)
        self._log = (self._output / f"worker-{self._version:04d}.log").open("x", encoding="utf-8")
        self._log_path_private()
        child_env = dict(env)
        child_env.pop("BOUNCEMARKET_PLAYER_ID", None)
        child_env.pop("BOUNCEMARKET_PLAYER_KEY", None)
        child_env.pop("BOUNCEMARKET_PLAYER_SALT", None)
        arguments = [sys.executable, "-m", "bouncemarket.cli.online_worker", "--request", str(request_path)]
        if _LOGGER.isEnabledFor(logging.DEBUG):
            arguments.append("--debug")
        # The parent must own the returned handle before an early signal can unwind this invocation.
        with defer_cancellation():
            self._process = subprocess.Popen(
                arguments,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                env=child_env,
            )
        self._new_rounds = 0
        _LOGGER.info(
            "Started background %s training: version=%d training_rounds=%d CPU betting continues",
            self.device,
            self._version,
            len(self._training),
        )

    def _log_path_private(self) -> None:
        """
        Restrict the newly created diagnostics before the subprocess writes them.

        Returns:
            None: Applies owner-only permissions to the owned worker log.
        """
        (self._output / f"worker-{self._version:04d}.log").chmod(0o600)

    def adopt(self) -> ForecastMethod | None:
        """
        Promote completed improving weights only when the caller enters a new independent round.

        Returns:
            ForecastMethod | None: New portable CPU predictor, or None while the incumbent remains preferred.
        """
        self.poll()
        if self._pending is None:
            return None
        path, score = self._pending
        data = path.read_bytes()
        payload = json.loads(data)
        checkpoint = checkpoint_metadata(payload.get("online")) if payload.get("version") == 4 else None
        method = (
            neural_method(path, key="selected", lineage=self._lineage.snapshot(checkpoint.lineage))
            if checkpoint is not None
            else neural_method(path, key="selected")
        )
        with defer_cancellation():
            self._checkpoint_sha = replace_bytes(data, self.checkpoint, expected_sha256=self._checkpoint_sha, max_bytes=MAX_MODEL_BYTES)
            self._active_path, self.score, self._pending = path, score, None
            self.promotions += 1
            self._write(
                f"promotion-{self.promotions:04d}.json",
                {
                    "model_sha256": method.source_sha256,
                    "score": asdict(score),
                    "validation_sha256": self._validation_sha,
                    "candidate": path.name,
                    "checkpoint": self.checkpoint.name,
                },
            )
        _LOGGER.info(
            "Adopted improved CPU model between rounds: promotion=%d brier=%.6f accuracy=%.4f model=%s",
            self.promotions,
            score.brier,
            score.accuracy,
            method.source_sha256,
        )
        return method

    def close(self) -> None:
        """
        Stop admission, cancel the owned trainer and reap it before returning.

        Returns:
            None: Retains completed candidates and cancellation evidence; never promotes work during shutdown.
        """
        with defer_cancellation():
            self._close_owned()

    def _close_owned(self) -> None:
        """
        Collect the process and persist its outcome while signal delivery is deferred.

        Returns:
            None: Completes the owned drain before cancellation can leave this invocation.
        """
        if self._closed:
            return
        self._closed = True
        forced = False
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                forced = True
                self._process.kill()
                self._process.wait(timeout=5)
            self._process = None
        if self._log is not None:
            self._log.close()
            self._log = None
        self._write(
            "shutdown.json",
            {
                "completed_fits": self.completed_fits,
                "promotions": self.promotions,
                "forced_termination": forced,
                "training_window": self.window,
                "retained_training_rounds": len(self._training),
                "checkpoint": self.checkpoint.name,
                "model_sha256": self._checkpoint_sha,
                "admitted_lineage": asdict(self._lineage.reference()),
            },
        )
        _LOGGER.log(
            logging.WARNING if forced else logging.INFO,
            "Closed live trainer: completed_fits=%d promotions=%d forced=%s",
            self.completed_fits,
            self.promotions,
            forced,
        )

    def __enter__(self) -> OnlineLearner:
        """
        Return the validated runtime owner without starting unnecessary work.

        Returns:
            OnlineLearner: This invocation's trainer owner.
        """
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        """
        Reap owned work for success, failure and interruption without suppressing the triggering error.

        Args:
            exc_type (type[BaseException] | None): Active exception type.
            exc_value (BaseException | None): Active exception instance.
            traceback (TracebackType | None): Original traceback.

        Returns:
            None: Always closes the child and propagates the original outcome.
        """
        self.close()


def _score(report: dict[str, object]) -> ValidationScore:
    """
    Convert scalar evidence without accepting JSON strings, booleans or missing scores.

    Args:
        report (dict[str, object]): Trusted-local evaluation or checked worker receipt.

    Returns:
        ValidationScore: Finite gate values.

    Raises:
        ValueError: If the evaluation lacks numerical scores.
    """
    brier, accuracy = report.get("brier_score"), report.get("accuracy")
    if (
        not isinstance(brier, (float, int))
        or isinstance(brier, bool)
        or not isinstance(accuracy, (float, int))
        or isinstance(accuracy, bool)
    ):
        raise ValueError("Online validation receipt lacks numerical scores")
    return ValidationScore(float(brier), float(accuracy))
