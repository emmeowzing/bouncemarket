"""
Aggregate observed account and settled betting performance with one eligible pre-close forecast per independent drop.
"""

from __future__ import annotations

import logging
import math
from typing import Literal

from attrs import define, field, frozen

from bouncemarket.game.automation import BettingSummary
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.studies.live.market import MarketQuote
from bouncemarket.studies.live.predictors import ForecastMethod
from bouncemarket.trajectories.records import Trajectory

__all__ = ["ForecastOutcome", "ForecastSummary", "SessionMetrics", "SessionSample", "SessionSnapshot"]

_LOGGER = logging.getLogger(__name__)


@frozen
class ForecastOutcome:
    """
    Bind one independently settled drop to its last observed open-market forecast.

    Attributes:
        round_id (str): Capture-owned public round identity.
        settlement_index (int): One-based observed settlement order, including unscored drops.
        frame (int): Announced causal frame of the selected pre-close forecast.
        probability_right (float): Probability committed before settlement.
        outcome_right (bool): Independently observed right-side result.
        correct (bool): Whether the probability's half-threshold pick matched that result.
        brier_score (float): Squared probability error for this one drop.
        model_sha256 (str): Exact model that issued this pre-settlement forecast.
    """

    round_id: str
    settlement_index: int
    frame: int
    probability_right: float
    outcome_right: bool
    correct: bool
    brier_score: float
    model_sha256: str = ""


@frozen
class ForecastSummary:
    """
    Keep descriptive session accuracy separate from filtered betting win rate.

    Attributes:
        settled_rounds (int): Distinct observed market settlements.
        scored_rounds (int): Complete, non-training drops with an observed open-market forecast.
        accuracy (float | None): Correct selected forecasts divided by scored drops.
        brier_score (float | None): Mean squared probability error, one selected forecast per scored drop.
        incomplete_rounds (int): Settled drops whose motion cannot support training-overlap exclusion.
        training_overlap_rounds (int): Complete drops excluded by a known training identity or motion fingerprint.
        missing_forecast_rounds (int): Otherwise eligible drops without a committed open-market forecast.
    """

    settled_rounds: int
    scored_rounds: int
    accuracy: float | None
    brier_score: float | None
    incomplete_rounds: int
    training_overlap_rounds: int
    missing_forecast_rounds: int


@frozen
class SessionSample:
    """
    Freeze one changed state for numerical reports and background plot rendering.

    Attributes:
        elapsed_seconds (float): Caller-supplied monotonic session time.
        forecast (ForecastSummary): Independent-drop model evidence available at this time.
        betting (BettingSummary): Live or hypothetical counts, account cash and attributable settled returns.
    """

    elapsed_seconds: float
    forecast: ForecastSummary
    betting: BettingSummary


@frozen
class SessionSnapshot:
    """
    Own immutable plot inputs without exposing a model, client, account name or credential to the worker.

    Attributes:
        mode (Literal["live", "dry-run"]): Explicit live or dry-run execution mode.
        model_sha256 (str): Original fixed-model artifact digest, or empty for a synthetic method.
        samples (tuple[SessionSample, ...]): Retained changed-state history in monotonic receipt order, or the latest sample only.
        forecasts (tuple[ForecastOutcome, ...]): Retained independent forecast outcomes; empty for latest-only numerical sampling.
    """

    mode: Literal["live", "dry-run"]
    model_sha256: str
    samples: tuple[SessionSample, ...]
    forecasts: tuple[ForecastOutcome, ...]


@define
class SessionMetrics:
    """
    Accumulate session evidence without I/O, refitting or retrospective prediction.

    Attributes:
        training_ids (tuple[str, ...]): Fixed method's original training identities.
        training_fingerprints (tuple[str, ...]): Fixed method's original motion bindings.
        model_sha256 (str): Exact original fixed-model digest.
        retain_history (bool): Retain full plot snapshots; False keeps only the latest numerical sample while preserving score totals.
    """

    training_ids: tuple[str, ...]
    training_fingerprints: tuple[str, ...]
    model_sha256: str
    retain_history: bool = field(default=True, kw_only=True)
    _pending: dict[str, MarketQuote] = field(factory=dict, init=False, repr=False)
    _settled: set[str] = field(factory=set, init=False, repr=False)
    _forecasts: list[ForecastOutcome] = field(factory=list, init=False, repr=False)
    _samples: list[SessionSample] = field(factory=list, init=False, repr=False)
    _incomplete: int = field(default=0, init=False)
    _overlap: int = field(default=0, init=False)
    _missing: int = field(default=0, init=False)
    _last_seconds: float | None = field(default=None, init=False)
    _bindings: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = field(factory=dict, init=False, repr=False)
    _summary_cache: ForecastSummary | None = field(default=None, init=False, repr=False)

    def register_model(self, method: ForecastMethod) -> None:
        """
        Preserve training exclusions for each issued model without changing earlier round evidence.

        Args:
            method (ForecastMethod): Validated portable model adopted at a new round boundary.

        Returns:
            None: Retains immutable identity and motion bindings indexed by exact artifact digest.
        """
        self._bindings[method.source_sha256] = method.training_ids, method.training_fingerprints
        # Completed outcomes already retain their score and model hash; only pending forecasts need old training exclusions.
        needed = {method.source_sha256, *(quote.model_sha256 for quote in self._pending.values())}
        self._bindings = {digest: binding for digest, binding in self._bindings.items() if digest in needed}

    def observe(self, quote: MarketQuote) -> None:
        """
        Retain only a newly announced open-market forecast without consulting any outcome.

        Args:
            quote (MarketQuote): Already committed public quote from the fixed method.

        Returns:
            None: Replaces an older cutoff only while the same drop remains unsettled and its market is open.
        """
        previous = self._pending.get(quote.round_id)
        if quote.betting_open and quote.round_id not in self._settled and (previous is None or quote.frame > previous.frame):
            self._pending[quote.round_id] = quote

    def settle(self, trajectory: Trajectory) -> None:
        """
        Score one last observed pre-close forecast after independent settlement and training-overlap exclusion.

        Args:
            trajectory (Trajectory): Newly settled public round; incomplete motion is counted but not scored.

        Returns:
            None: Adds at most one independent model observation and emits its running descriptive metrics.

        Raises:
            ValueError: If a supplied round has no independently observed new result.
        """
        if not trajectory.result_added or trajectory.outcome is None:
            raise ValueError("Session accuracy requires an independently observed market result")
        if trajectory.round_id in self._settled:
            return
        self._summary_cache = None
        self._settled.add(trajectory.round_id)
        quote = self._pending.pop(trajectory.round_id, None)
        training_ids, fingerprints = self._bindings.get(
            quote.model_sha256 if quote is not None else "", (self.training_ids, self.training_fingerprints)
        )

        # Full motion supports the same training-overlap exclusion used by retained live studies.
        if not trajectory.complete:
            self._incomplete += 1
        elif trajectory.round_id in training_ids or motion_fingerprint(trajectory) in fingerprints:
            self._overlap += 1
        elif quote is None:
            self._missing += 1
        else:
            truth = trajectory.outcome == "right"
            self._forecasts.append(
                ForecastOutcome(
                    trajectory.round_id,
                    len(self._settled),
                    quote.frame,
                    quote.probability_right,
                    truth,
                    (quote.probability_right >= 0.5) == truth,
                    (quote.probability_right - int(truth)) ** 2,
                    quote.model_sha256,
                )
            )
        summary = self.summary()
        _LOGGER.info(
            "Session forecast accuracy: settled_drops=%d scored_drops=%d accuracy=%s brier=%s incomplete=%d training_overlap=%d "
            "missing_open_forecast=%d selection=last_observed_open_market_forecast_per_drop",
            summary.settled_rounds,
            summary.scored_rounds,
            f"{100 * summary.accuracy:.2f}%" if summary.accuracy is not None else "unavailable",
            f"{summary.brier_score:.6f}" if summary.brier_score is not None else "unavailable",
            summary.incomplete_rounds,
            summary.training_overlap_rounds,
            summary.missing_forecast_rounds,
        )

    def summary(self) -> ForecastSummary:
        """
        Derive descriptive accuracy from one observation per eligible independent drop.

        Returns:
            ForecastSummary: Current counts and means, with empty-cohort scores explicitly unavailable.
        """
        if self._summary_cache is None:
            count = len(self._forecasts)
            self._summary_cache = ForecastSummary(
                len(self._settled),
                count,
                sum(item.correct for item in self._forecasts) / count if count else None,
                math.fsum(item.brier_score for item in self._forecasts) / count if count else None,
                self._incomplete,
                self._overlap,
                self._missing,
            )
        return self._summary_cache

    def sample(self, betting: BettingSummary, elapsed_seconds: float, *, include_history: bool = True) -> SessionSnapshot | None:
        """
        Freeze changed numerical state without creating a data point for every video frame.

        Args:
            betting (BettingSummary): Caller-owned immutable current account and betting totals.
            elapsed_seconds (float): Explicit nonnegative monotonic time since this session began.
            include_history (bool): Copy retained plot history for this return value; False returns only its latest sample.

        Returns:
            SessionSnapshot | None: Newly owned changed-state snapshot under the configured history policy, or None when only time advanced.

        Raises:
            ValueError: If the session time is nonfinite, negative or moves backward.
        """
        if (
            not math.isfinite(elapsed_seconds)
            or elapsed_seconds < 0
            or (self._last_seconds is not None and elapsed_seconds < self._last_seconds)
        ):
            raise ValueError("Session metrics require finite nonnegative monotonic receipt times")
        self._last_seconds = elapsed_seconds
        forecast = self.summary()
        if self._samples and self._samples[-1].betting == betting and self._samples[-1].forecast == forecast:
            return None
        sample = SessionSample(elapsed_seconds, forecast, betting)
        if self.retain_history:
            self._samples.append(sample)
        else:
            self._samples[:] = [sample]
        return self.snapshot(include_history=include_history)

    def snapshot(self, *, include_history: bool = True) -> SessionSnapshot | None:
        """
        Copy retained plot inputs only when the caller is ready to publish them.

        Args:
            include_history (bool): Include retained samples and forecasts; False projects only the latest numerical sample.

        Returns:
            SessionSnapshot | None: Immutable retained state, or None before the first sample.
        """
        if not self._samples:
            return None
        full = include_history and self.retain_history
        samples = tuple(self._samples) if full else (self._samples[-1],)
        return SessionSnapshot(samples[-1].betting.mode, self.model_sha256, samples, tuple(self._forecasts) if full else ())
