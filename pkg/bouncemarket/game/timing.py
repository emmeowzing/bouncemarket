"""
Compare buying now with causal confidence-threshold stopping rules on bounded conditional continuations.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from bisect import bisect_right
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cattrs
from attrs import define, evolve, field, frozen

from bouncemarket.game.purchase import PurchaseChoice, PurchasePolicy, choose_purchase
from bouncemarket.learning.opportunities import projected_probabilities
from bouncemarket.physics.opportunities import ProjectionSettings, project_market_paths
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from bouncemarket.studies.live.predictors import ForecastMethod
    from bouncemarket.trajectories.records import Trajectory

__all__ = [
    "DecisionSettings",
    "TimingSettings",
    "WaitingValue",
    "TimingDecision",
    "WithinRoundTiming",
    "waiting_value",
    "load_timing_settings",
]

_LOGGER = logging.getLogger(__name__)


@frozen
class DecisionSettings:
    """
    Keep stopping-rule resolution and closure margin separate from immutable purchase filters.

    Attributes:
        minimum_gain (float): Minimum modeled probability gain needed to wait, above zero and at most 0.1.
        threshold_step (float): Confidence-grid spacing, 0.005 through 0.1.
        close_guard_seconds (float): Buy an eligible current share when any modeled close is this near, 0.05 through two seconds.
        replan_frames (int): Minimum fresh measured frames between physical projections, one through 60.
    """

    minimum_gain: float = 0.005
    threshold_step: float = 0.01
    close_guard_seconds: float = 0.25
    replan_frames: int = 6

    def __attrs_post_init__(self) -> None:
        """
        Reject undefined timing comparisons and unbounded cadence.

        Returns:
            None: Validates finite thresholds and a bounded refresh interval.

        Raises:
            ValueError: If a decision setting is outside its supported domain.
        """
        if (
            not math.isfinite(self.minimum_gain)
            or not 0 < self.minimum_gain <= 0.1
            or not math.isfinite(self.threshold_step)
            or not 0.005 <= self.threshold_step <= 0.1
            or not math.isfinite(self.close_guard_seconds)
            or not 0.05 <= self.close_guard_seconds <= 2
            or type(self.replan_frames) is not int
            or not 1 <= self.replan_frames <= 60
        ):
            raise ValueError("Use finite bounded confidence gains, threshold spacing, close margin and replanning cadence")


@frozen
class TimingSettings:
    """
    Group the fixed projection workload and within-round decision configuration.

    Attributes:
        projection (ProjectionSettings): Physical ensemble and shared work limits.
        decision (DecisionSettings): Causal stopping comparisons and refresh cadence.
    """

    projection: ProjectionSettings = field(factory=ProjectionSettings)
    decision: DecisionSettings = field(factory=DecisionSettings)


@frozen
class WaitingValue:
    """
    Retain one implementable first-threshold-crossing rule's conditional value range.

    Attributes:
        threshold (float): Stop at the first eligible future confidence at least this large.
        lower (float): Mean stopped confidence, assigning zero to missed or unresolved opportunities.
        upper (float): Same mean with one assigned to unresolved non-crossing tails.
        reached_members (int): Members with an observed modeled first crossing before market close.
        mean_wait_frames (float | None): Mean crossing delay among reached members, absent if none reached.
    """

    threshold: float
    lower: float
    upper: float
    reached_members: int
    mean_wait_frames: float | None


def waiting_value(paths: tuple[tuple[float | None, ...], ...], closed: tuple[bool, ...], threshold: float) -> WaitingValue:
    """
    Evaluate a preselected causal stopping rule without selecting a hindsight maximum on each path.

    Args:
        paths (tuple[tuple[float | None, ...], ...]): Eligible-side confidence in future order; None means neither side qualifies.
        closed (tuple[bool, ...]): Whether each complete modeled market window is known.
        threshold (float): Fixed first-crossing confidence, between zero and one.

    Returns:
        WaitingValue: Equal-weight value with zero for a closed missed window and an explicit unresolved range otherwise.

    Raises:
        ValueError: If members, flags or probability values are invalid.
    """
    if (
        not paths
        or len(paths) != len(closed)
        or any(type(value) is not bool for value in closed)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
        or any(value is not None and (not math.isfinite(value) or not 0 <= value <= 1) for path in paths for value in path)
    ):
        raise ValueError("Stopping rules require matching nonempty members, explicit closure flags and finite probabilities")
    stopped = []
    delays = []
    unresolved = 0
    for path, ended in zip(paths, closed, strict=True):
        crossing = next(((index + 1, value) for index, value in enumerate(path) if value is not None and value >= threshold), None)
        if crossing is not None:
            delay, value = crossing
            delays.append(delay)
            stopped.append(value)
        elif not ended:
            unresolved += 1
    lower = math.fsum(stopped) / len(paths)
    return WaitingValue(
        threshold,
        lower,
        lower + unresolved / len(paths),
        len(stopped),
        math.fsum(delays) / len(delays) if delays else None,
    )


@frozen
class TimingDecision:
    """
    Keep the current causal choice distinct from conditional future diagnostics.

    Attributes:
        action (Literal["buy", "wait"]): Whether the caller may continue its existing purchase-admission checks.
        reason (str): Bounded named decision explanation.
        current_probability (float): Current eligible share's model confidence, never replaced with projected confidence.
        threshold (float | None): Selected future first-crossing rule, absent before a projection.
        waiting_lower (float | None): Resolved conditional waiting value, including missed windows as zero.
        waiting_upper (float | None): Conditional range including unresolved member tails.
        mean_wait_seconds (float | None): Conditional time to first crossing among members that reached the selected rule.
        peak_lower (float | None): Mean known per-path peak, a hindsight diagnostic only.
        peak_upper (float | None): Same diagnostic allowing unresolved tails to reach confidence one.
        members (int): Requested ensemble size, including failed or unfinished members.
        closed_members (int): Members whose modeled close boundary was established.
        native_steps (int): Actual integration work for the latest projection.
        projection_seconds (float): Actual physical projection duration, excluding batched NN inference.
        close_after_seconds (float | None): Earliest established modeled close relative to this observation.
        projection_frame (int | None): Actual measured cutoff that produced the retained projection diagnostics.
        reused_projection (bool): Whether this frame reuses earlier physical work rather than performing it again.
        continuation_upper (float | None): Largest upper value across all candidate rules, including unresolved alternatives.
        threshold_active (bool): Whether the selected rule is resolved closely enough to execute a cached first crossing.
    """

    action: Literal["buy", "wait"]
    reason: str
    current_probability: float
    threshold: float | None = None
    waiting_lower: float | None = None
    waiting_upper: float | None = None
    mean_wait_seconds: float | None = None
    peak_lower: float | None = None
    peak_upper: float | None = None
    members: int = 0
    closed_members: int = 0
    native_steps: int = 0
    projection_seconds: float = 0.0
    close_after_seconds: float | None = None
    projection_frame: int | None = None
    reused_projection: bool = False
    continuation_upper: float | None = None
    threshold_active: bool = False


def load_timing_settings(path: Path | None) -> TimingSettings:
    """
    Load the new grouped timing contract without rewriting legacy tuner settings.

    Args:
        path (Path | None): Explicit JSON path, or None for the bounded timing defaults.

    Returns:
        TimingSettings: Strictly validated fixed settings owned by this invocation.

    Raises:
        ValueError: If the path, size, fields or values violate the timing contract.
    """
    if path is None:
        return TimingSettings()
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024:
        raise ValueError("Select a regular timing JSON configuration no larger than 64 KiB")
    try:
        return record_converter().structure(json.loads(path.read_bytes()), TimingSettings)
    except (TypeError, ValueError, cattrs.ClassValidationError) as error:
        raise ValueError(
            "Invalid timing configuration; use projection/decision groups in a new file, not legacy objective/search settings"
        ) from error


@define
class WithinRoundTiming:
    """
    Replan bounded stopping thresholds while keeping user filters and outcome weights fixed.

    Attributes:
        settings (TimingSettings): Validated invocation-owned limits and stopping controls.
        clock (Callable[[], float]): Monotonic work-budget clock resolved by the owning runtime.
        projections (int): Conditional ensembles evaluated during this invocation.
    """

    settings: TimingSettings
    clock: Callable[[], float] = field(repr=False)
    projections: int = field(default=0, init=False)
    _round: str | None = field(default=None, init=False, repr=False)
    _frame: int = field(default=-1, init=False, repr=False)
    _model: str = field(default="", init=False, repr=False)
    _decision: TimingDecision | None = field(default=None, init=False, repr=False)
    _quotes: tuple[float, float, float | None, bool] | None = field(default=None, init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        """
        Announce the enabled behavior and its fixed workload without touching accounts.

        Returns:
            None: Emits one bounded operational startup log.
        """
        _LOGGER.info(
            "Within-round timing enabled: members=%d native_steps=%d projection_seconds=%g replan_frames=%d; "
            "purchase probability/edge filters stay fixed",
            self.settings.projection.members,
            self.settings.projection.native_steps,
            self.settings.projection.seconds,
            self.settings.decision.replan_frames,
        )

    def decide(
        self,
        trajectory: Trajectory,
        frame: int,
        method: ForecastMethod,
        choice: PurchaseChoice,
        policy: PurchasePolicy,
        minimum_edge: float,
        left_cost: float,
        right_cost: float,
        available: float | None,
        *,
        force_minimum: bool,
    ) -> TimingDecision:
        """
        Compare an actually eligible current share with future first-crossing rules under current quote assumptions.

        Args:
            trajectory (Trajectory): Current measured prefix, possibly containing excluded buffered future coordinates.
            frame (int): Exact announced observed cutoff.
            method (ForecastMethod): Resident position classifier, adopted only between drops by its existing owner.
            choice (PurchaseChoice): Current choice after actual price, cash and probability/edge qualification.
            policy (PurchasePolicy): Fixed user controls; the spending minimum may explicitly bypass probability/edge qualification.
            minimum_edge (float): Fixed user edge threshold.
            left_cost (float): Current executable left quote, held fixed only for conditional future comparisons.
            right_cost (float): Current executable right quote, held fixed only for conditional future comparisons.
            available (float | None): Current observed funds, held fixed only inside the conditional comparison.
            force_minimum (bool): Whether known spending remains below the fixed per-round target.

        Returns:
            TimingDecision: Buy now or await a causal threshold; does not reserve funds, alter filters or place orders.

        Raises:
            ValueError: If the selected outcome model cannot evaluate position-only projected features.
        """
        if method.position_model is None:
            raise ValueError("Within-round timing requires a resident position-only outcome model")
        controls = self.settings.decision
        if self._round != trajectory.round_id or self._model != method.source_sha256:
            self._round, self._model = trajectory.round_id, method.source_sha256
            self._frame, self._decision, self._quotes = -1, None, None
        end = bisect_right(trajectory.samples, frame, key=lambda sample: sample.frame)
        prefix = trajectory.samples[max(0, end - 3) : end]
        if (
            len(prefix) < 3
            or prefix[-1].frame != frame
            or any(right.frame != left.frame + 1 for left, right in zip(prefix, prefix[1:], strict=False))
        ):
            return TimingDecision("wait", "awaiting_velocity_prefix", choice.probability)
        quotes = (left_cost, right_cost, available, force_minimum)
        previous = self._decision
        if (
            previous is not None
            and quotes == self._quotes
            and 0 <= frame - self._frame < controls.replan_frames
            and (previous.action == "wait" or choice.probability >= previous.current_probability - controls.minimum_gain)
        ):
            # The preselected threshold is executable on fresh observations; projected peaks never replace observed confidence.
            reached = previous.threshold_active and previous.threshold is not None and choice.probability >= previous.threshold
            remaining = (
                max(0.0, previous.close_after_seconds - (frame - self._frame) / trajectory.fps)
                if previous.close_after_seconds is not None
                else None
            )
            closing = remaining is not None and remaining <= controls.close_guard_seconds
            better_now = (
                previous.continuation_upper is not None and choice.probability + controls.minimum_gain >= previous.continuation_upper
            )
            action: Literal["buy", "wait"] = "buy" if reached or closing or better_now or previous.action == "buy" else "wait"
            if reached:
                reason = "threshold_reached"
            elif closing:
                reason = "close_guard"
            elif better_now:
                reason = "current_opportunity"
            else:
                reason = previous.reason
            return evolve(
                previous,
                action=action,
                reason=reason,
                current_probability=choice.probability,
                close_after_seconds=remaining,
                reused_projection=True,
            )
        if choice.probability >= 1 - controls.minimum_gain:
            return TimingDecision("buy", "confidence_near_one", choice.probability)
        seed = int.from_bytes(hashlib.sha256(f"{self.settings.projection.seed}:{trajectory.round_id}:{frame}".encode()).digest()[:8], "big")
        try:
            projection = project_market_paths(trajectory, frame, self.settings.projection, seed=seed, clock=self.clock)
        except ValueError as error:
            # A missing velocity prefix or unsupported physical state cannot create a fictional future opportunity.
            _LOGGER.debug("Timing projection unavailable: %s", error)
            return TimingDecision("buy", "projection_unavailable", choice.probability)
        probabilities = projected_probabilities(method.position_model, trajectory.board, projection)
        paths = tuple(
            tuple(
                selected.probability
                if (
                    selected := choose_purchase(
                        1 - value,
                        value,
                        left_cost,
                        right_cost,
                        policy,
                        minimum_edge,
                        available,
                        force_minimum=force_minimum,
                        prefer_probability=True,
                    )
                )
                is not None
                else None
                for value in path
            )
            for path in probabilities
        )
        closed = tuple(path.closed for path in projection.paths)
        thresholds = tuple(min(1.0, index * controls.threshold_step) for index in range(math.ceil(1.0 / controls.threshold_step) + 1))
        values = tuple(waiting_value(paths, closed, threshold) for threshold in thresholds)
        best = max(values, key=lambda value: (value.lower, -(value.mean_wait_frames or math.inf), value.threshold)) if values else None
        continuation_upper = max((value.upper for value in values), default=0.0)
        peaks = tuple(max((choice.probability, *(value for value in path if value is not None))) for path in paths)
        close_times = tuple(path.close_after_frames / trajectory.fps for path in projection.paths if path.close_after_frames is not None)
        earliest = min(close_times) if close_times else None
        guard = earliest is not None and earliest <= controls.close_guard_seconds
        # An unfinished alternative is uncertainty about waiting, not evidence that the current point is best.
        # Only arm a cached threshold once alternatives cannot materially improve on its resolved value.
        wait = continuation_upper > choice.probability + controls.minimum_gain and not guard
        unresolved = best is not None and continuation_upper > best.lower + controls.minimum_gain
        reason = "current_opportunity"
        if guard:
            reason = "close_guard"
        elif wait:
            reason = "unresolved_continuation" if unresolved else "better_conditional_threshold"
        decision = TimingDecision(
            "wait" if wait else "buy",
            reason,
            choice.probability,
            best.threshold if best is not None else None,
            best.lower if best is not None else None,
            best.upper if best is not None else None,
            best.mean_wait_frames / trajectory.fps if best is not None and best.mean_wait_frames is not None else None,
            math.fsum(peaks) / len(peaks),
            math.fsum(peak if ended else 1.0 for peak, ended in zip(peaks, closed, strict=True)) / len(peaks),
            len(paths),
            sum(closed),
            projection.native_steps,
            projection.elapsed_seconds,
            earliest,
            projection_frame=frame,
            continuation_upper=continuation_upper,
            threshold_active=best is not None and not unresolved,
        )
        self.projections += 1
        self._frame, self._decision, self._quotes = frame, decision, quotes
        _LOGGER.debug(
            "Timing decision: frame=%d action=%s reason=%s current=%.6f threshold=%s waiting=[%s,%s] "
            "continuation_upper=%s threshold_active=%s closed=%d/%d steps=%d",
            frame,
            decision.action,
            decision.reason,
            choice.probability,
            decision.threshold,
            decision.waiting_lower,
            decision.waiting_upper,
            decision.continuation_upper,
            decision.threshold_active,
            decision.closed_members,
            decision.members,
            decision.native_steps,
        )
        return decision

    def release_round(self, round_id: str) -> None:
        """
        Release the bounded cached plan when its owning round retires.

        Args:
            round_id (str): Actual retired public round identity.

        Returns:
            None: Idempotently clears only the matching active plan.
        """
        if self._round == round_id:
            self._round, self._decision, self._quotes = None, None, None
