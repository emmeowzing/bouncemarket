"""
Own one cancellable neural-tuning thread, bounded public quote history and round-boundary control adoption.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import deque
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

import cattrs

from bouncemarket.interruptions import defer_cancellation
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.learning.tuning.neural import LossSurrogate, propose_controls
from bouncemarket.learning.tuning.records import PolicyParameters, QuoteRound, TunerSettings, TuningQuote
from bouncemarket.storage import publish_bytes
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from types import TracebackType
    from typing import TextIO

    from bouncemarket.learning.tuning.records import TuningProposal
    from bouncemarket.studies.live.market import MarketQuote
    from bouncemarket.studies.live.predictors import ForecastMethod
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["RuntimePolicyTuner", "load_tuner_settings", "parameters_digest"]

_LOGGER = logging.getLogger(__name__)


def load_tuner_settings(path: Path | None) -> TunerSettings:
    """
    Parse the optional central tuner configuration once without environment or credential lookup.

    Args:
        path (Path | None): Bounded JSON settings file, or None for the declared defaults.

    Returns:
        TunerSettings: Validated grouped objective and workload settings.

    Raises:
        ValueError: If a selected file is unsafe, oversized or violates the named contract.
    """
    if path is None:
        return TunerSettings()
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024:
        raise ValueError("Select a regular tuner JSON configuration no larger than 64 KiB")
    try:
        return record_converter().structure(json.loads(path.read_bytes()), TunerSettings)
    except (TypeError, ValueError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid tuner configuration; use the grouped objective and search contract") from error


def parameters_digest(parameters: PolicyParameters) -> str:
    """
    Identify exact issued controls independently of the forecasting model.

    Args:
        parameters (PolicyParameters): Immutable current control vector.

    Returns:
        str: Canonical SHA-256 control identity.
    """
    return hashlib.sha256(json.dumps(cattrs.unstructure(parameters), sort_keys=True, allow_nan=False).encode()).hexdigest()


class RuntimePolicyTuner:
    """
    Keep training outside order callbacks and admit changes only before a new drop's first decision.

    Attributes:
        current (PolicyParameters): Currently issued controls, initialized exactly from the runtime command.
        completed_fits (int): Successfully harvested numerical proposals, including rejected proposals.
        adoptions (int): Accepted proposals actually issued at a later round boundary.
    """

    current: PolicyParameters
    completed_fits: int
    adoptions: int

    def __init__(
        self,
        start: PolicyParameters,
        settings: TunerSettings,
        output: Path,
        stream: TextIO,
        *,
        shares_per_round: int,
        max_shares: int,
        max_points: float,
        min_points_per_round: float = 0.0,
    ) -> None:
        """
        Initialize the secondary NN and exact starting controls without opening a game connection.

        Args:
            start (PolicyParameters): Exact command-line starting settings.
            settings (TunerSettings): Grouped investor objective and bounded search.
            output (Path): Unused private tuning directory beneath the session.
            stream (TextIO): Caller-owned sanitized audit stream.
            shares_per_round (int): Fixed user per-drop attempt cap.
            max_shares (int): Fixed user run share cap.
            max_points (float): Fixed user worst-case point cap.
            min_points_per_round (float): Fixed per-drop spending target, outside the five learned filters.
        """
        self.current = self._start = start
        self._settings, self._output, self._stream = settings, output, stream
        self._shares_per_round, self._max_shares, self._max_points = shares_per_round, max_shares, max_points
        start.purchase_policy(shares_per_round, min_points_per_round=min_points_per_round)
        self._min_points_per_round = min_points_per_round
        self._initial = LossSurrogate(settings.search.seed).export()
        self._weights = self._initial
        self._center: float | None = None
        self._scale: float | None = None
        self._history: deque[QuoteRound] = deque(maxlen=settings.search.window)
        self._buffers: dict[str, list[TuningQuote]] = {}
        self._scopes: dict[str, str] = {}
        self._invalid: set[str] = set()
        self._seen_ids: set[str] = set()
        self._seen_motion: set[str] = set()
        self._excluded_ids: tuple[str, ...] = ()
        self._excluded_motion: tuple[str, ...] = ()
        self._model_sha = ""
        self._active_round: str | None = None
        self._generation = self._admitted = self._submitted = 0
        self._future: Future[TuningProposal] | None = None
        self._ready: TuningProposal | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._stop = Event()
        self.completed_fits = self.adoptions = 0

    def __enter__(self) -> RuntimePolicyTuner:
        """
        Exclusively retain the command initialization and start one owned worker.

        Returns:
            RuntimePolicyTuner: Active bounded tuning owner.

        Raises:
            RuntimeError: If this owner has already been entered.
        """
        if self._executor is not None or self._stop.is_set():
            raise RuntimeError("Use a new runtime policy tuner for each invocation")
        self._output.mkdir(parents=True, mode=0o700, exist_ok=False)
        payload = {
            "format": "runtime-policy-tuner-v1",
            "start": cattrs.unstructure(self._start),
            "settings": cattrs.unstructure(self._settings),
            "initial_weights": cattrs.unstructure(self._initial),
            "max_shares": self._max_shares,
            "max_points": self._max_points,
            "shares_per_round": self._shares_per_round,
            "min_points_per_round": self._min_points_per_round,
            "objective_basis": "stressed quoted shadow capital; not attributable live execution profit",
        }
        publish_bytes((json.dumps(payload, indent=2, allow_nan=False) + "\n").encode(), self._output / "initialization.json")
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bouncemarket-policy-tuner")
        self._record("tuner_initialized", parameters=self.current, parameters_sha256=parameters_digest(self.current))
        _LOGGER.info(
            "Initialized runtime policy NN from command controls: shadow_capital=%g warmup=%d window=%d cost_reserve=%g",
            self._settings.objective.initial_points,
            self._settings.search.warmup,
            self._settings.search.window,
            self._settings.objective.cost_reserve,
        )
        return self

    def _record(self, event: str, **values: object) -> None:
        """
        Flush bounded parameter/proposal evidence without writing credentials or original account events.

        Args:
            event (str): Stable owned event type.
            **values (object): Named numerical records and bounded identifiers.

        Returns:
            None: Appends a public numerical event to the caller-owned stream.
        """
        self._stream.write(json.dumps({"event": event, **cattrs.unstructure(values)}, allow_nan=False) + "\n")
        self._stream.flush()

    def poll(self) -> None:
        """
        Harvest completed work without waiting or issuing a control change inside a drop.

        Returns:
            None: Retains a completed proposal for the next independent boundary.
        """
        if self._future is None or not self._future.done():
            return
        proposal = self._future.result()
        self._future = None
        self.completed_fits += 1
        data = (json.dumps(cattrs.unstructure(proposal), indent=2, allow_nan=False) + "\n").encode()
        digest = publish_bytes(data, self._output / f"proposal-{proposal.generation:04}.json")
        self._ready = proposal
        if proposal.model_sha256 == self._model_sha and proposal.weights is not None:
            self._weights, self._center, self._scale = proposal.weights, proposal.target_center, proposal.target_scale
        self._record(
            "tuner_proposal",
            generation=proposal.generation,
            model_sha256=proposal.model_sha256,
            accepted=proposal.accepted,
            reason=proposal.reason,
            artifact_sha256=digest,
            validation_loss=proposal.validation.loss,
            reference_loss=proposal.reference.loss,
            validation_trades=proposal.validation.trades,
            minimum_spending_shortfall=proposal.validation.minimum_spending_shortfall,
        )
        _LOGGER.info(
            "Policy NN proposal: generation=%d historical_validation_loss=%s reference_loss=%s accepted=%s",
            proposal.generation,
            proposal.validation.loss,
            proposal.reference.loss,
            proposal.accepted,
        )

    def begin_round(self, round_id: str, method: ForecastMethod) -> PolicyParameters:
        """
        Adopt a ready, still-matching proposal only before the new independent drop's first decision.

        Args:
            round_id (str): Current public capture identity.
            method (ForecastMethod): Issuing forecast model and its exclusion provenance.

        Returns:
            PolicyParameters: Exact currently issued controls.
        """
        self.poll()
        if self._active_round == round_id:
            return self.current
        if method.source_sha256 != self._model_sha:
            # A changed predictor changes its probability calibration; stale-model tuning cannot carry into that scope.
            self._model_sha = method.source_sha256
            self._history.clear()
            self._admitted = self._submitted = 0
            self.current = self._start
            self._weights, self._center, self._scale = self._initial, None, None
            self._ready = None
            self._record("tuner_model_scope", model_sha256=self._model_sha, parameters=self.current)
        self._excluded_ids, self._excluded_motion = method.training_ids, method.training_fingerprints
        self._active_round = round_id
        ready, self._ready = self._ready, None
        if ready is not None and ready.accepted and ready.model_sha256 == self._model_sha and ready.incumbent == self.current:
            self.current = ready.selected
            self.adoptions += 1
            self._record(
                "tuner_adopted",
                generation=ready.generation,
                round_id=round_id,
                model_sha256=self._model_sha,
                parameters=self.current,
                parameters_sha256=parameters_digest(self.current),
            )
            _LOGGER.info(
                "Adopted policy NN controls between drops: generation=%d min_win_probability=%g min_edge=%g "
                "max_share_price=%g min_share_price=%g bet_interval=%g validation_trades=%d min_points_per_round=%g",
                ready.generation,
                self.current.min_win_probability,
                self.current.min_edge,
                self.current.max_share_price,
                self.current.min_bet_points,
                self.current.bet_interval,
                ready.validation.trades,
                self._min_points_per_round,
            )
            if ready.validation.trades == 0 and self._min_points_per_round == 0:
                _LOGGER.info("Tuned validation selected no bets; participation is optional without --min-points-per-round")

        # Only the latest two observed drops can still await an immediately following settlement callback.
        while len(self._buffers) >= 2 and round_id not in self._buffers:
            oldest = next(iter(self._buffers))
            self._buffers.pop(oldest)
            self._scopes.pop(oldest, None)
            self._invalid.discard(oldest)
            self._record("tuner_round_excluded", round_id=oldest, reason="No complete settlement before bounded buffer retirement")
        self._schedule()
        return self.current

    def observe(self, quote: MarketQuote) -> None:
        """
        Retain one actual announcement without evaluating its later outcome.

        Args:
            quote (MarketQuote): Issued probability, operational endpoints, costs and actual receipt time.

        Returns:
            None: Keeps bounded public-only quote evidence for a later complete settlement.
        """
        rows = self._buffers.setdefault(quote.round_id, [])
        scope = self._scopes.setdefault(quote.round_id, quote.model_sha256)
        if scope != quote.model_sha256 or len(rows) >= 2048:
            self._invalid.add(quote.round_id)
            return
        value = TuningQuote(
            quote.frame,
            quote.received_seconds,
            1 - (quote.upper_right if quote.upper_right is not None else quote.probability_right),
            quote.lower_right if quote.lower_right is not None else quote.probability_right,
            quote.left_cost,
            quote.right_cost,
            quote.betting_open,
        )
        if rows and (value.frame < rows[-1].frame or value.seconds < rows[-1].seconds):
            self._invalid.add(quote.round_id)
            return
        rows.append(value)

    def settle(self, trajectory: Trajectory) -> None:
        """
        Admit unique complete motion only after the CLI has committed live outcomes and metrics.

        Args:
            trajectory (Trajectory): Newly settled public drop; partial motion never trains the tuner.

        Returns:
            None: Coalesces a completed current-model window into at most one active fit.
        """
        rows = self._buffers.pop(trajectory.round_id, [])
        scope = self._scopes.pop(trajectory.round_id, "")
        invalid = trajectory.round_id in self._invalid
        self._invalid.discard(trajectory.round_id)
        if not trajectory.complete or not rows or invalid or scope != self._model_sha:
            return
        fingerprint = motion_fingerprint(trajectory)
        if (
            len(self._seen_ids) >= 4096
            or trajectory.round_id in self._seen_ids
            or fingerprint in self._seen_motion
            or trajectory.round_id in self._excluded_ids
            or fingerprint in self._excluded_motion
        ):
            self._record(
                "tuner_round_excluded", round_id=trajectory.round_id, reason="Duplicate, training overlap or history admission bound"
            )
            return
        self._seen_ids.add(trajectory.round_id)
        self._seen_motion.add(fingerprint)
        self._history.append(QuoteRound(trajectory.round_id, fingerprint, scope, tuple(rows), trajectory.outcome == "right"))
        self._admitted += 1
        self._schedule()

    def _schedule(self) -> None:
        """
        Submit only the newest eligible snapshot while preserving one worker and one pending adoption.

        Returns:
            None: Performs no fitting on the caller's live thread.
        """
        search = self._settings.search
        if (
            self._executor is None
            or self._stop.is_set()
            or self._future is not None
            or self._ready is not None
            or len(self._history) < search.warmup
            or self._admitted - self._submitted < search.every
            or self._generation >= 1024
        ):
            return
        self._generation += 1
        self._submitted = self._admitted
        with defer_cancellation():
            self._future = self._executor.submit(
                propose_controls,
                tuple(self._history),
                self.current,
                self._start,
                self._settings,
                self._weights,
                generation=self._generation,
                shares_per_round=self._shares_per_round,
                max_shares=self._max_shares,
                max_points=self._max_points,
                min_points_per_round=self._min_points_per_round,
                cancelled=self._stop.is_set,
                previous_center=self._center,
                previous_scale=self._scale,
            )
        _LOGGER.info("Started policy NN fit: generation=%d independent_drops=%d", self._generation, len(self._history))

    def close(self) -> None:
        """
        Cancel unneeded training, join the owned thread and retain the last actually issued controls.

        Returns:
            None: Repeated closure is safe and no worker remains after return.
        """
        with defer_cancellation():
            self._close_owned()

    def _close_owned(self) -> None:
        """
        Join the policy worker and retain its issued controls inside the cancellation boundary.

        Returns:
            None: Completes the numerical shutdown receipt after all owned work stops.
        """
        if self._executor is None:
            return
        self._stop.set()
        try:
            if self._future is not None:
                self._future.cancel()
                try:
                    self._future.result()
                except CancelledError:
                    _LOGGER.info("Cancelled unfinished policy NN work during shutdown")
                else:
                    self.poll()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        payload = {
            "completed_fits": self.completed_fits,
            "adoptions": self.adoptions,
            "issued_parameters": cattrs.unstructure(self.current),
            "issued_sha256": parameters_digest(self.current),
            "admitted_unique_drops": len(self._seen_ids),
            "joined": True,
            "pending_adoption_generation": self._ready.generation if self._ready is not None else None,
        }
        publish_bytes((json.dumps(payload, indent=2, allow_nan=False) + "\n").encode(), self._output / "shutdown.json")
        _LOGGER.info("Joined policy NN worker: completed_fits=%d adoptions=%d", self.completed_fits, self.adoptions)

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None) -> None:
        """
        Join on normal exit or cancellation while preserving an earlier order failure.

        Args:
            kind (type[BaseException] | None): Existing exception type.
            error (BaseException | None): Earlier caller failure that retains priority.
            traceback (TracebackType | None): Caller-owned existing traceback.

        Returns:
            None: Never suppresses the original caller exception.

        Raises:
            OSError: If local persistence failed without an earlier caller failure.
            ValueError: If numerical validation failed without an earlier caller failure.
            RuntimeError: If the worker failed without an earlier caller failure.
        """
        try:
            self.close()
        except (OSError, ValueError, RuntimeError) as failure:
            if error is None:
                raise
            _LOGGER.error("Policy tuner also failed during shutdown (%s); preserving original failure", type(failure).__name__)
