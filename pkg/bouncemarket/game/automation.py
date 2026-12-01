"""
Bound explicitly invoked one-share automation using the packaged or caller-selected CPU model.
"""

from __future__ import annotations

import json
import logging
import math
from bisect import bisect_right
from collections.abc import Callable
from http import HTTPStatus
from typing import TYPE_CHECKING, Literal

from attrs import asdict, define, evolve, field, frozen, setters

from bouncemarket.exceptions import GameError, OrderError
from bouncemarket.game.account import AccountState, AccountSummary, execution_cost
from bouncemarket.game.client import buy_share
from bouncemarket.game.purchase import PurchasePolicy, choose_purchase, spending_target_pending
from bouncemarket.latency import processing_stage
from bouncemarket.learning.inference import predict_probability
from bouncemarket.studies.live.predictors import ForecastMethod

if TYPE_CHECKING:
    from typing import TextIO

    from bouncemarket.game.models import GameState, PlayerConfig
    from bouncemarket.game.timing import WithinRoundTiming
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["AutomaticBuyer", "BettingPerformance", "BettingSummary", "HypotheticalResults", "PurchasePolicy"]

_LOGGER = logging.getLogger(__name__)


@frozen
class HypotheticalResults:
    """
    Keep quote-based paper results separate from server-confirmed orders and account profit.

    Attributes:
        share_attempts (int): Hypothetical share reservations under the configured run limits.
        simulated_shares (int): Paper purchases committed at observed quotes without transport.
        wins (int): Simulated shares matching an observed market result.
        losses (int): Simulated shares on the other side of an observed market result.
        unsettled_shares (int): Paper purchases awaiting an observed settlement.
        points_reserved (int): One hypothetical budget point per reserved attempt.
        settled_net_points (float): Settled one-point payouts minus their observed quote costs, excluding pending shares and market impact.
    """

    share_attempts: int
    simulated_shares: int
    wins: int
    losses: int
    unsettled_shares: int
    points_reserved: int
    settled_net_points: float


@frozen
class BettingPerformance:
    """
    Describe settled shares with explicit cost coverage and a named pricing basis.

    Attributes:
        basis (Literal["execution", "quoted"]): Reconciled server charges for live bets or observed quotes for hypothetical shares.
        settled_orders (int): Accepted or simulated shares with an independently observed outcome.
        win_rate (float | None): Winning-share fraction, unavailable before the first settlement.
        priced_settled_orders (int): Settled shares whose charge is known under this pricing basis.
        unpriced_settled_orders (int): Settled shares without an attributable execution charge.
        spent_points (float | None): Total settled-share costs, unavailable when any settled charge is unknown.
        payout_points (int): One-point payouts for the invocation's known winning shares.
        settled_net_points (float | None): Payouts minus settled costs, unavailable when any settled charge is unknown.
        average_net_points (float | None): Net points per settled share with complete cost coverage.
        average_win_points (float | None): Mean net gain per winning share when all winning costs are known.
        average_loss_points (float | None): Mean signed net loss per losing share when all losing costs are known.
        return_on_cost (float | None): Settled net divided by settled cost when costs are complete and positive.
    """

    basis: Literal["execution", "quoted"]
    settled_orders: int
    win_rate: float | None
    priced_settled_orders: int
    unpriced_settled_orders: int
    spent_points: float | None
    payout_points: int
    settled_net_points: float | None
    average_net_points: float | None
    average_win_points: float | None
    average_loss_points: float | None
    return_on_cost: float | None


@frozen
class BettingSummary:
    """
    Separate confirmed results from attempted orders whose acceptance or settlement is unresolved.

    Attributes:
        order_attempts (int): Live requests reserved before transport, including failed or unknown outcomes; zero for dry-run.
        accepted_orders (int): Requests the server confirmed accepting.
        failed_or_unknown_orders (int): Requests without confirmed acceptance.
        wins (int): Accepted bets whose side matched the independently observed settlement.
        losses (int): Accepted bets whose side differed from settlement.
        unsettled_orders (int): Accepted bets without an observed market settlement.
        worst_case_points_reserved (int): One full game point retained per live attempt; zero for dry-run.
        mode (Literal["live", "dry-run"]): Explicit execution mode for this invocation.
        hypothetical (HypotheticalResults | None): Paper share counts and quote-based outcomes, present only in dry-run mode.
        account (AccountSummary | None): Requested numerical account observations, separate from attributable bot returns.
        performance (BettingPerformance | None): Settled-share win rate, cost coverage and average/net returns.
        rejected_orders (int | None): Confirmed refusals; unavailable in legacy manually constructed summaries.
        unknown_orders (int | None): Attempts whose acceptance remains unknown; unavailable in legacy summaries.
    """

    order_attempts: int
    accepted_orders: int
    failed_or_unknown_orders: int
    wins: int
    losses: int
    unsettled_orders: int
    worst_case_points_reserved: int
    mode: Literal["live", "dry-run"] = "live"
    hypothetical: HypotheticalResults | None = None
    account: AccountSummary | None = None
    performance: BettingPerformance | None = None
    rejected_orders: int | None = None
    unknown_orders: int | None = None


@frozen
class _BetRecord:
    """
    Retain one attempt's public side, quote, confirmed acceptance and observed settlement.

    Attributes:
        attempt (int): Run-wide reserved share-attempt identity.
        frame (int): Announced causal frame at which this share was attempted.
        side (Literal["left", "right"]): Selected one-share side.
        quoted_cost (float): Decision-time quote, not a confirmed fill price.
        accepted (bool): Whether the server confirmed acceptance.
        outcome (Literal["left", "right"] | None): Newly observed market result, absent until settlement.
        simulated (bool): Whether the share is a hypothetical quote-based purchase with no server request.
        execution_cost (float | None): Charge reconciled from one-share holdings, spending and cash changes in the accepted response.
        model_sha256 (str): Exact issuing model revision retained through later settlement.
        policy_sha256 (str): Exact runtime control-vector identity retained through settlement.
        rejected (bool): Whether a non-timeout client response confirmed refusal, separate from unknown acceptance.
    """

    attempt: int
    frame: int
    side: Literal["left", "right"]
    quoted_cost: float
    accepted: bool = False
    outcome: Literal["left", "right"] | None = None
    simulated: bool = False
    execution_cost: float | None = None
    model_sha256: str = ""
    policy_sha256: str = ""
    rejected: bool = False


@define
class AutomaticBuyer:
    """
    Own explicit run and per-round share limits and never retry an uncertain request.

    Attributes:
        config (PlayerConfig): Existing player's explicit origin and credential, excluded from representations.
        model (PathClassifier | ForecastMethod): Fixed CPU weights or a shared native-hypothesis predictor selected before the session.
        max_orders (int): Positive run-wide single-share attempt limit; the CLI names this max_shares.
        max_points (float): Finite worst-case reservation budget of at least one point, without an upper ceiling.
        minimum_edge (float): Required model probability minus quoted one-share cost.
        attempted (set[str]): Drop identities with at least one reserved attempt, including unknown outcomes.
        orders (int): Live or hypothetical share-attempt count reserved under this invocation's limits.
        stream (TextIO | None): Caller-owned public audit sink for attempts and outcomes, never player credentials.
        policy (PurchasePolicy): Fixed quantity, spacing, observed-price and modeled-probability controls.
        clock (Callable[[], float] | None): Injected monotonic clock sampled after inference, required for positive bet_interval.
        dry_run (bool): Fixed invocation mode that simulates quote-based purchases and outcomes without calling the order transport.
        require_account (bool): Wait for an initial numerical account snapshot before live orders; standalone callers may opt out.
        policy_sha256 (str): Optional issuing tuner-control digest, separate from the forecast model.
        timing (WithinRoundTiming | None): Explicit within-round stopping controller; never changes purchase filters or weights.
    """

    config: PlayerConfig = field(repr=False)
    model: PathClassifier | ForecastMethod = field(repr=False)
    max_orders: int
    max_points: float
    minimum_edge: float = 0.05
    attempted: set[str] = field(factory=set)
    orders: int = 0
    stream: TextIO | None = field(default=None, repr=False)
    policy: PurchasePolicy = field(factory=PurchasePolicy, kw_only=True)
    clock: Callable[[], float] | None = field(default=None, kw_only=True, repr=False)
    dry_run: bool = field(default=False, kw_only=True, on_setattr=setters.frozen)
    require_account: bool = field(default=False, kw_only=True)
    policy_sha256: str = field(default="", kw_only=True)
    timing: WithinRoundTiming | None = field(default=None, kw_only=True, repr=False)

    # Derive totals from immutable attempt states so interruption cannot split updates to separate counters.
    _bets: dict[str, tuple[_BetRecord, ...]] = field(factory=dict, init=False, repr=False)
    _summary_cache: BettingSummary | None = field(default=None, init=False, repr=False)
    _last_purchase_finished_seconds: float | None = field(default=None, init=False, repr=False)
    _first_decision_seconds: float | None = field(default=None, init=False, repr=False)
    _account: AccountState | None = field(default=None, init=False, repr=False)
    _starting_points: float | None = field(default=None, init=False, repr=False)
    _account_updates: int = field(default=0, init=False, repr=False)
    _account_source: Literal["stream", "order_response"] = field(default="stream", init=False)
    _receipt_account: AccountState | None = field(default=None, init=False, repr=False)
    _receipt_round: str | None = field(default=None, init=False, repr=False)
    _minimum_reported: set[str] = field(factory=set, init=False, repr=False)
    _unpriced_minimum_round: str | None = field(default=None, init=False, repr=False)
    _last_timing_action: tuple[str, str, str] | None = field(default=None, init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        """
        Reject unbounded or invalid game-point authorization before opening a stream.

        Returns:
            None: Confirms finite explicit order and worst-case point budgets.

        Raises:
            ValueError: If limits or the probability edge are invalid, or positive spacing has no injected monotonic clock.
        """
        if (
            type(self.max_orders) is not int
            or self.max_orders < 1
            or not math.isfinite(self.max_points)
            or self.max_points < 1
            or not math.isfinite(self.minimum_edge)
            or not 0 < self.minimum_edge < 1
        ):
            raise ValueError(
                "Authorize a positive --max-shares (--max-orders) limit, a finite worst-case budget of at least 1 game point "
                "and a positive probability edge below one"
            )
        if self.policy.bet_interval > 0 and self.clock is None:
            raise ValueError("--bet-interval requires an explicit monotonic clock in the buyer runtime")
        _LOGGER.info(
            "Purchase controls: mode=%s max_shares=%d max_points=%g shares_per_round=%d bet_interval=%g "
            "min_bet_points=%g max_share_price=%g min_win_probability=%g min_edge=%g min_points_per_round=%g",
            "dry-run" if self.dry_run else "live",
            self.max_orders,
            self.max_points,
            self.policy.shares_per_round,
            self.policy.bet_interval,
            self.policy.min_bet_points,
            self.policy.max_share_price,
            self.policy.min_win_probability,
            self.minimum_edge,
            self.policy.min_points_per_round,
        )
        if self.require_account and not self.dry_run:
            _LOGGER.info("Waiting for the initial server account balance before live purchases")

    def observe_account(self, state: AccountState, *, source: Literal["stream", "order_response"] = "stream") -> None:
        """
        Log requested numerical account changes without retaining identifiers or raw private events.

        Args:
            state (AccountState): Validated numeric server snapshot, independently owned by this invocation.
            source (Literal["stream", "order_response"]): Actual transport that supplied the observation.

        Returns:
            None: Retains the first pre-order cash baseline and latest received state; identical values do not produce repeated logs.
        """
        if self._account == state:
            return
        if self._account is None and self.orders == 0:
            self._starting_points = state.points
        self._account = state
        self._account_source = source
        self._account_updates += 1
        summary = self._account_summary()
        assert summary is not None
        self._record({"event": "account_update", "account": asdict(summary)})
        _LOGGER.info(
            "Account points: start=%s current=%.6f change=%s change_percent=%s open_left=%d open_right=%d "
            "round_spent=%.6f last_round_net=%+.6f source=%s",
            _number(summary.starting_points),
            summary.current_points,
            _number(summary.change_points, signed=True),
            _number(summary.change_percent, signed=True),
            summary.left_shares,
            summary.right_shares,
            summary.round_spent_points,
            summary.last_round_net_points,
            source,
        )

    def observe(self, trajectory: Trajectory, frame: int, state: GameState) -> None:
        """
        Submit one qualified share on a fresh frame while retaining run, per-round and worst-case budget ownership.

        Args:
            trajectory (Trajectory): Current caller-owned prefix with optional capture-relative receipt timing.
            frame (int): Announced server cutoff, excluding future buffered coordinates.
            state (GameState): Same update's public order-admission status and actual one-share costs.

        Returns:
            None: Abstains or reserves one full point before a single order request; no action is retried.

        Raises:
            ValueError: If a forecast, quote or supplied clock is invalid.
            GameError: If an order has an unknown outcome or an unhandled refusal; its reservation remains consumed.
        """
        if _LOGGER.isEnabledFor(logging.DEBUG):
            cutoff = bisect_right(trajectory.samples, frame, key=lambda sample: sample.frame)
            sample = trajectory.samples[cutoff - 1] if cutoff else None
            position = f"({sample.x:.3f}, {sample.y:.3f}) at frame {sample.frame}" if sample is not None else "unavailable"
            _LOGGER.debug(
                "Betting observation: round=%s frame=%d seconds=%.3f position=%s market_open=%s attempts=%d/%d reserved=%d budget=%g",
                trajectory.round_id,
                frame,
                frame / trajectory.fps,
                position,
                state.betting_open,
                self.orders,
                self.max_orders,
                self.orders,
                self.max_points,
            )

        if not state.dropping or not state.betting_open or state.costs is None:
            _LOGGER.debug("Betting decision: wait for an open dropping market with executable costs")
            return
        if (self.require_account or self.policy.min_points_per_round > 0) and not self.dry_run and self._account is None:
            _LOGGER.debug("Betting decision: wait for the initial numerical account snapshot")
            return
        bets = self._bets.get(trajectory.round_id, ())
        if (trajectory.round_id in self.attempted and not bets) or (bets and not bets[-1].accepted and not bets[-1].simulated):
            _LOGGER.debug("Betting decision: hold; an earlier share attempt has no confirmed acceptance")
            return
        round_attempts = len(bets) if bets else int(trajectory.round_id in self.attempted)
        if round_attempts >= self.policy.shares_per_round:
            _LOGGER.debug("Betting decision: hold; round share limit reached (%d/%d)", round_attempts, self.policy.shares_per_round)
            return
        if bets and frame <= bets[-1].frame:
            _LOGGER.debug("Betting decision: wait for a fresh frame after the last share attempt")
            return
        if self.orders >= self.max_orders or self.orders + 1 > self.max_points:
            _LOGGER.debug("Betting decision: stop; the next attempt would exceed an authorized share or point budget")
            return
        received_seconds = trajectory.arrivals[-1].received_seconds if trajectory.arrivals else None
        costs = state.costs
        if any(not math.isfinite(cost) or not 0 <= cost <= 1 for cost in (costs.left, costs.right)):
            raise ValueError("Automatic orders require finite one-share costs between zero and one game point")
        lower = upper = None
        if isinstance(self.model, ForecastMethod):
            value = self.model.predict(trajectory, frame)
            probability = value.probability_right
            if probability is None:
                _LOGGER.debug("Betting decision: abstain; the fixed model has no available forecast")
                self._record(
                    {"event": "order_abstention", "round_id": trajectory.round_id, "frame": frame, "reason": value.unavailable_reason}
                )
                return
            lower, upper = value.lower, value.upper
        else:
            probability = predict_probability(self.model, trajectory, frame)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Automatic orders require a finite probability between zero and one")
        left_probability = 1 - (upper if upper is not None else probability)
        right_probability = lower if lower is not None else probability
        left = left_probability - costs.left
        right = right_probability - costs.right
        _LOGGER.debug(
            "Betting metrics: round=%s frame=%d probability_right=%.6f lower=%s upper=%s "
            "left_cost=%.6f right_cost=%.6f left_edge=%.6f right_edge=%.6f minimum_edge=%.6f "
            "min_bet_points=%.6f max_share_price=%.6f min_win_probability=%.6f round_attempts=%d/%d",
            trajectory.round_id,
            frame,
            probability,
            lower,
            upper,
            costs.left,
            costs.right,
            left,
            right,
            self.minimum_edge,
            self.policy.min_bet_points,
            self.policy.max_share_price,
            self.policy.min_win_probability,
            round_attempts,
            self.policy.shares_per_round,
        )
        available = self._account.points if not self.dry_run and self._account is not None else None
        spent = self._round_spent_points(trajectory.round_id) if self.policy.min_points_per_round > 0 else None
        force_minimum = spending_target_pending(spent, self.policy.min_points_per_round)
        if self.policy.min_points_per_round > 0 and spent is None and self._unpriced_minimum_round != trajectory.round_id:
            self._unpriced_minimum_round = trajectory.round_id
            _LOGGER.info("Minimum spending paused for this drop: an accepted execution charge is unavailable; normal filters remain active")
        with processing_stage("Policy: probability, edge, price and funds filters"):
            choice = choose_purchase(
                left_probability,
                right_probability,
                costs.left,
                costs.right,
                self.policy,
                self.minimum_edge,
                available,
                force_minimum=force_minimum,
                prefer_probability=self.timing is not None,
            )
        if choice is None:
            _LOGGER.debug(
                "Betting decision: wait; neither side meets the %s filters",
                "quoted-price and observed-funds" if force_minimum else "edge, quoted-price, win-probability and observed-funds",
            )
            return
        timing_decision = None
        if self.timing is not None:
            if not isinstance(self.model, ForecastMethod):
                raise ValueError("Within-round timing requires the shared resident forecast binding")
            # Avoid physical work while a prior accepted share still owns the cooldown.
            if self.clock is not None and self._last_purchase_finished_seconds is not None:
                elapsed = self.clock() - self._last_purchase_finished_seconds
                if not math.isfinite(elapsed) or elapsed < 0:
                    raise ValueError("The purchase clock must advance monotonically with finite elapsed seconds")
                if elapsed < self.policy.bet_interval:
                    return
            with processing_stage("Within-round conditional opportunity timing"):
                timing_decision = self.timing.decide(
                    trajectory,
                    frame,
                    self.model,
                    choice,
                    self.policy,
                    self.minimum_edge,
                    costs.left,
                    costs.right,
                    available,
                    force_minimum=force_minimum,
                )
            self._record(
                {
                    "event": "timing_decision",
                    "round_id": trajectory.round_id,
                    "frame": frame,
                    "model_sha256": self.model.source_sha256,
                    "timing": asdict(timing_decision),
                }
            )
            status = (trajectory.round_id, timing_decision.action, timing_decision.reason)
            if status != self._last_timing_action:
                self._last_timing_action = status
                _LOGGER.info(
                    "Bet timing: action=%s reason=%s frame=%d current_probability=%.6f threshold=%s waiting=[%s,%s] "
                    "continuation_upper=%s threshold_active=%s closed=%d/%d",
                    timing_decision.action,
                    timing_decision.reason,
                    frame,
                    timing_decision.current_probability,
                    timing_decision.threshold,
                    timing_decision.waiting_lower,
                    timing_decision.waiting_upper,
                    timing_decision.continuation_upper,
                    timing_decision.threshold_active,
                    timing_decision.closed_members,
                    timing_decision.members,
                )
            if timing_decision.action == "wait":
                return
        # Inference can be slow, so spacing uses the actual attempt clock rather than the earlier observation timestamp.
        now = self.clock() if self.clock is not None else None
        if now is not None and not math.isfinite(now):
            raise ValueError("The purchase clock must return finite monotonic seconds")
        if now is not None and self._last_purchase_finished_seconds is not None:
            elapsed = now - self._last_purchase_finished_seconds
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("The purchase clock must advance monotonically with finite elapsed seconds")
            if elapsed < self.policy.bet_interval:
                _LOGGER.debug("Betting decision: wait; next share is eligible in %.3f seconds", self.policy.bet_interval - elapsed)
                return
        side = choice.side
        quoted_cost = choice.cost
        # Resolve pre-order spending before the dry-run reservation becomes a paper fill.
        if self.policy.min_points_per_round == 0:
            spent = self._round_spent_points(trajectory.round_id)

        # A failed response may follow acceptance; reserve the attempt and full-point budget before any transport effect.
        self.attempted.add(trajectory.round_id)
        # Invalidate before reserving so interruption cleanup always derives totals from the latest attempt states.
        self._summary_cache = None
        self.orders += 1
        model_sha256 = self.model.source_sha256 if isinstance(self.model, ForecastMethod) else ""
        attempt = _BetRecord(
            self.orders,
            frame,
            side,
            quoted_cost,
            simulated=self.dry_run,
            model_sha256=model_sha256,
            policy_sha256=self.policy_sha256,
        )
        self._bets[trajectory.round_id] = (*bets, attempt)
        if self._first_decision_seconds is None:
            self._first_decision_seconds = now
        event: dict[str, object] = {
            "event": "hypothetical_order_attempt" if self.dry_run else "order_attempt",
            "mode": "dry-run" if self.dry_run else "live",
            "round_id": trajectory.round_id,
            "frame": frame,
            "side": side,
            "probability_right": probability,
            "model_sha256": model_sha256,
            "policy_sha256": self.policy_sha256,
            "minimum_edge": self.minimum_edge,
            "conditional_lower_right": lower,
            "conditional_upper_right": upper,
            "quoted_cost": costs.left if side == "left" else costs.right,
            "attempt": self.orders,
            "round_attempt": round_attempts + 1,
            "received_seconds": received_seconds,
            "decision_seconds": now - self._first_decision_seconds
            if now is not None and self._first_decision_seconds is not None
            else None,
            "modeled_win_probability": left_probability if side == "left" else right_probability,
            "purchase_policy": asdict(self.policy),
            "forced_minimum": force_minimum,
            "timing": asdict(timing_decision) if timing_decision is not None else None,
            "round_spent_points_before": spent,
            "spending_basis": "quoted" if self.dry_run else "execution",
            "reserved_points": self.orders,
        }
        self._record(event)
        _LOGGER.info(
            "%s: round=%s frame=%d side=%s probability_right=%.6f quoted_cost=%.6f edge=%.6f attempts=%d/%d reserved=%d budget=%g "
            "forced_minimum=%s",
            "Hypothetical bet attempt" if self.dry_run else "Bet attempt",
            trajectory.round_id,
            frame,
            side,
            probability,
            costs.left if side == "left" else costs.right,
            left if side == "left" else right,
            self.orders,
            self.max_orders,
            self.orders,
            self.max_points,
            force_minimum,
        )
        # Dry-run commits a paper fill at the observed quote; all order transport stays inside the live-only branch.
        if not self.dry_run:
            account_metrics = self.require_account or self._account is not None
            before = self._receipt_account if self._receipt_round == trajectory.round_id else self._account
            try:
                with processing_stage("Order transport and response completion", "wait"):
                    receipt = buy_share(self.config, side, account_metrics=True) if account_metrics else buy_share(self.config, side)
            except GameError as error:
                if isinstance(error, OrderError) and error.rejected:
                    # A refusal cannot settle as a purchased share. Hold the entire drop, retaining both budget reservations.
                    self._bets[trajectory.round_id] = (*bets, evolve(attempt, rejected=True))
                    self._record(dict(event, event="order_rejected", http_status=error.status_code, reason=error.reason))
                    may_continue = error.status_code == HTTPStatus.CONFLICT or (
                        error.status_code == HTTPStatus.BAD_REQUEST and error.reason in {"market_closed", "insufficient_points"}
                    )
                    _LOGGER.warning(
                        "Bet rejected: round=%s side=%s http_status=%s reason=%s; reservation retained; %s",
                        trajectory.round_id,
                        side,
                        error.status_code,
                        error.reason,
                        "holding this drop and continuing collection" if may_continue else "stopping this session",
                    )
                    if may_continue:
                        self._finish_purchase_clock(now)
                        return
                else:
                    self._record(
                        dict(
                            event,
                            event="order_failed_or_unknown",
                            http_status=error.status_code if isinstance(error, OrderError) else None,
                        )
                    )
                    _LOGGER.error(
                        "Bet failed or outcome unknown: round=%s side=%s http_status=%s; reservation retained",
                        trajectory.round_id,
                        side,
                        error.status_code if isinstance(error, OrderError) else None,
                    )
                raise
            charge = execution_cost(before, receipt, side) if account_metrics and receipt is not None else None
            self._summary_cache = None
            self._bets[trajectory.round_id] = (*bets, evolve(attempt, accepted=True, execution_cost=charge))
            event["execution_cost"] = charge
            if account_metrics and receipt is not None:
                self._receipt_account = receipt
                self._receipt_round = trajectory.round_id
                self.observe_account(receipt, source="order_response")
            _LOGGER.info("Bet charge: share_attempt=%d execution_cost=%s quoted_cost=%.6f", self.orders, _number(charge), quoted_cost)
        if self.clock is not None:
            event["purchase_finished_seconds"] = self._finish_purchase_clock(now)
        self._record(dict(event, event="hypothetical_order" if self.dry_run else "order_accepted"))
        _LOGGER.info(
            "%s: round=%s side=%s share_attempt=%d round_attempt=%d",
            "Hypothetical buy" if self.dry_run else "Bet accepted",
            trajectory.round_id,
            side,
            self.orders,
            round_attempts + 1,
        )

    def _finish_purchase_clock(self, started: float | None) -> float | None:
        """
        Apply completion-time spacing to an accepted purchase or a confirmed nonfatal refusal.

        Args:
            started (float | None): Attempt-start monotonic time, absent when no clock was configured.

        Returns:
            float | None: Completion time relative to the first decision, or unavailable without a clock.

        Raises:
            ValueError: If the owned clock becomes nonfinite or moves backward through the request.
        """
        if self.clock is None:
            return None
        finished = self.clock()
        if not math.isfinite(finished) or started is not None and finished < started:
            raise ValueError("The purchase clock must advance monotonically through request completion")
        self._last_purchase_finished_seconds = finished
        return finished - self._first_decision_seconds if self._first_decision_seconds is not None else None

    def _round_spent_points(self, round_id: str) -> float | None:
        """
        Count this invocation's accepted charges without treating quotes or refusals as actual spending.

        Args:
            round_id (str): Independent drop whose accepted shares are counted.

        Returns:
            float | None: Reconciled execution spending, paper quoted spending in dry-run, or None for any unpriced accepted share.
        """
        charges = tuple(
            bet.quoted_cost if bet.simulated else bet.execution_cost
            for bet in self._bets.get(round_id, ())
            if bet.accepted or bet.simulated
        )
        if any(cost is None for cost in charges):
            return None
        return math.fsum(cost for cost in charges if cost is not None)

    def _report_minimum(self, round_id: str) -> None:
        """
        Report spending-target completion once per settled drop, including drops with no orders.

        Args:
            round_id (str): Independent settled drop.

        Returns:
            None: Emits bounded numerical evidence and preserves unavailable execution attribution.
        """
        target = self.policy.min_points_per_round
        if target <= 0 or round_id in self._minimum_reported:
            return
        self._minimum_reported.add(round_id)
        spent = self._round_spent_points(round_id)
        met = None if spent is None else not spending_target_pending(spent, target)
        attempts = len(self._bets.get(round_id, ()))
        self._record(
            {
                "event": "minimum_spending_result",
                "round_id": round_id,
                "basis": "quoted" if self.dry_run else "execution",
                "target_points": target,
                "spent_points": spent,
                "met": met,
                "shortfall_points": (0.0 if met else max(0.0, target - spent)) if spent is not None else None,
                "round_attempts": attempts,
                "shares_per_round": self.policy.shares_per_round,
            }
        )
        _LOGGER.info(
            "Round minimum spending: target=%g spent=%s met=%s attempts=%d/%d basis=%s",
            target,
            _number(spent),
            met,
            attempts,
            self.policy.shares_per_round,
            "quoted" if self.dry_run else "execution",
        )

    def settle(self, trajectory: Trajectory) -> None:
        """
        Report an accepted bet's win or loss once a new settlement is observed, independently of motion completeness.

        Args:
            trajectory (Trajectory): Round with a newly observed market result; motion may be incomplete.

        Returns:
            None: Logs and records one result per accepted bet; repeated settlements do not change totals.

        Raises:
            ValueError: If the supplied round has no new settlement evidence.
        """
        if not trajectory.result_added or trajectory.outcome is None:
            raise ValueError("Bet results require a newly observed settlement for this round")
        self._report_minimum(trajectory.round_id)
        bets = self._bets.get(trajectory.round_id, ())
        pending = tuple(bet for bet in bets if (bet.accepted or bet.simulated) and bet.outcome is None)
        if not pending:
            return
        # Settle the whole round in one state replacement before output, without changing uncertain acceptance.
        self._summary_cache = None
        self._bets[trajectory.round_id] = tuple(
            evolve(bet, outcome=trajectory.outcome) if (bet.accepted or bet.simulated) and bet.outcome is None else bet for bet in bets
        )
        summary = self.summary()
        paper = summary.hypothetical
        for bet in pending:
            won = bet.side == trajectory.outcome
            self._record(
                {
                    "event": "hypothetical_bet_result" if bet.simulated else "bet_result",
                    "mode": summary.mode,
                    "round_id": trajectory.round_id,
                    "attempt": bet.attempt,
                    "frame": bet.frame,
                    "model_sha256": bet.model_sha256,
                    "policy_sha256": bet.policy_sha256,
                    "side": bet.side,
                    "outcome": trajectory.outcome,
                    "won": won,
                    "quoted_cost": bet.quoted_cost,
                    "execution_cost": bet.execution_cost,
                    "execution_net_points": int(won) - bet.execution_cost if bet.execution_cost is not None else None,
                    "wins": paper.wins if paper is not None else summary.wins,
                    "losses": paper.losses if paper is not None else summary.losses,
                    "quoted_net_points": (int(won) - bet.quoted_cost) if bet.simulated else None,
                }
            )
            if bet.simulated:
                assert paper is not None
                _LOGGER.info(
                    "Hypothetical bet result: round=%s share_attempt=%d side=%s outcome=%s result=%s "
                    "quoted_net=%+.6f wins=%d losses=%d unsettled=%d cumulative_settled_net=%+.6f",
                    trajectory.round_id,
                    bet.attempt,
                    bet.side,
                    trajectory.outcome,
                    "WON" if won else "LOST",
                    int(won) - bet.quoted_cost,
                    paper.wins,
                    paper.losses,
                    paper.unsettled_shares,
                    paper.settled_net_points,
                )
                continue
            _LOGGER.info(
                "Bet result: round=%s share_attempt=%d side=%s outcome=%s result=%s quoted_cost=%.6f execution_cost=%s "
                "net_points=%s wins=%d losses=%d unsettled=%d",
                trajectory.round_id,
                bet.attempt,
                bet.side,
                trajectory.outcome,
                "WON" if won else "LOST",
                bet.quoted_cost,
                _number(bet.execution_cost),
                _number(int(won) - bet.execution_cost if bet.execution_cost is not None else None, signed=True),
                summary.wins,
                summary.losses,
                summary.unsettled_orders,
            )
        self._log_performance(summary)

    def summary(self) -> BettingSummary:
        """
        Derive totals from confirmed attempt states without mutating or emitting evidence.

        Returns:
            BettingSummary: Current attempt, acceptance, settlement and reservation counts, without inferred account profit.
        """
        if self._summary_cache is None:
            self._summary_cache = self._summarize_bets()
        return evolve(self._summary_cache, account=self._account_summary())

    def _summarize_bets(self) -> BettingSummary:
        """
        Rebuild exact bet aggregates only after an attempt or settlement changes.

        Returns:
            BettingSummary: Counts and full-history sums from immutable attempt records, cached between public frame updates.
        """
        accepted = tuple(bet for bets in self._bets.values() for bet in bets if bet.accepted)
        if self.dry_run:
            simulated = tuple(bet for bets in self._bets.values() for bet in bets if bet.simulated)
            paper = HypotheticalResults(
                self.orders,
                len(simulated),
                sum(bet.outcome == bet.side for bet in simulated),
                sum(bet.outcome is not None and bet.outcome != bet.side for bet in simulated),
                sum(bet.outcome is None for bet in simulated),
                self.orders,
                math.fsum(int(bet.outcome == bet.side) - bet.quoted_cost for bet in simulated if bet.outcome is not None),
            )
            return BettingSummary(
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                mode="dry-run",
                hypothetical=paper,
                account=self._account_summary(),
                performance=self._performance(),
                rejected_orders=0,
                unknown_orders=0,
            )
        rejected = sum(bet.rejected for bets in self._bets.values() for bet in bets)
        return BettingSummary(
            self.orders,
            len(accepted),
            self.orders - len(accepted),
            sum(bet.outcome == bet.side for bet in accepted),
            sum(bet.outcome is not None and bet.outcome != bet.side for bet in accepted),
            sum(bet.outcome is None for bet in accepted),
            self.orders,
            account=self._account_summary(),
            performance=self._performance(),
            rejected_orders=rejected,
            unknown_orders=self.orders - len(accepted) - rejected,
        )

    def _account_summary(self) -> AccountSummary | None:
        """
        Derive latest observed cash and holdings without attributing all account activity to this bot.

        Returns:
            AccountSummary | None: Numerical account observations, unavailable before the first valid snapshot.
        """
        if self._account is None:
            return None
        state = self._account
        change = state.points - self._starting_points if self._starting_points is not None else None
        percent = change / self._starting_points * 100 if change is not None and self._starting_points else None
        if percent is not None and not math.isfinite(percent):
            percent = None
        return AccountSummary(
            self._starting_points,
            state.points,
            change,
            percent,
            state.shares.left,
            state.shares.right,
            state.spent,
            state.last_won,
            self._account_updates,
            self._account_source,
        )

    def _performance(self) -> BettingPerformance:
        """
        Compute settled-share returns using reconciled charges or explicitly hypothetical quotes.

        Returns:
            BettingPerformance: Win rate and complete-coverage cost/return metrics, preserving unknown execution charges.
        """
        settled = tuple(bet for bets in self._bets.values() for bet in bets if (bet.accepted or bet.simulated) and bet.outcome is not None)
        wins = tuple(bet for bet in settled if bet.outcome == bet.side)
        losses = tuple(bet for bet in settled if bet.outcome != bet.side)
        costs = tuple(bet.quoted_cost if bet.simulated else bet.execution_cost for bet in settled)
        known = tuple(cost for cost in costs if cost is not None)
        spent = math.fsum(known) if len(known) == len(settled) else None
        net = len(wins) - spent if spent is not None else None
        return_on_cost = net / spent if net is not None and spent else None
        if return_on_cost is not None and not math.isfinite(return_on_cost):
            return_on_cost = None

        def average(bets: tuple[_BetRecord, ...], *, won: bool) -> float | None:
            """
            Average a result class only when every share in that class has a known charge.

            Args:
                bets (tuple[_BetRecord, ...]): Settled shares with the same win/loss result.
                won (bool): Whether each share receives the one-point winning payout.

            Returns:
                float | None: Signed mean net points, or unavailable for an empty or incompletely priced class.
            """
            values = tuple(bet.quoted_cost if bet.simulated else bet.execution_cost for bet in bets)
            priced = tuple(value for value in values if value is not None)
            return int(won) - math.fsum(priced) / len(bets) if bets and len(priced) == len(bets) else None

        return BettingPerformance(
            "quoted" if self.dry_run else "execution",
            len(settled),
            len(wins) / len(settled) if settled else None,
            len(known),
            len(settled) - len(known),
            spent,
            len(wins),
            net,
            net / len(settled) if net is not None and settled else None,
            average(wins, won=True),
            average(losses, won=False),
            return_on_cost,
        )

    def _log_performance(self, summary: BettingSummary) -> None:
        """
        Emit running win rate and attributable averages without substituting quotes for missing live charges.

        Args:
            summary (BettingSummary): Previously derived immutable totals.

        Returns:
            None: Logs numerical performance and its cost coverage on the configured progress stream.
        """
        performance = summary.performance
        if performance is None:
            return
        _LOGGER.info(
            "%s performance: settled=%d win_rate=%s net_points=%s average_per_bet=%s average_win=%s average_loss=%s "
            "return_on_cost=%s priced_settled=%d/%d basis=%s",
            "Hypothetical" if self.dry_run else "Betting",
            performance.settled_orders,
            _number(100 * performance.win_rate if performance.win_rate is not None else None, suffix="%"),
            _number(performance.settled_net_points, signed=True),
            _number(performance.average_net_points, signed=True),
            _number(performance.average_win_points, signed=True),
            _number(performance.average_loss_points, signed=True),
            _number(100 * performance.return_on_cost if performance.return_on_cost is not None else None, suffix="%"),
            performance.priced_settled_orders,
            performance.settled_orders,
            performance.basis,
        )

    def report(self) -> BettingSummary:
        """
        Emit session totals while preserving unknown acceptance and outstanding settlement.

        Returns:
            BettingSummary: Current attempt, acceptance, settlement and reservation counts, without inferred account profit.
        """
        summary = self.summary()
        self._record({"event": "automation_summary", **asdict(summary)})
        self._log_performance(summary)
        if summary.hypothetical is not None:
            paper = summary.hypothetical
            _LOGGER.info(
                "Hypothetical results: shares=%d wins=%d losses=%d unsettled=%d settled_quoted_net=%+.6f "
                "hypothetical_points_reserved=%d live_order_attempts=0",
                paper.simulated_shares,
                paper.wins,
                paper.losses,
                paper.unsettled_shares,
                paper.settled_net_points,
                paper.points_reserved,
            )
            return summary
        _LOGGER.info(
            "Betting results: attempts=%d accepted=%d wins=%d losses=%d unsettled=%d failed_or_unknown=%d "
            "reserved_points=%d rejected=%s unknown=%s",
            summary.order_attempts,
            summary.accepted_orders,
            summary.wins,
            summary.losses,
            summary.unsettled_orders,
            summary.failed_or_unknown_orders,
            summary.worst_case_points_reserved,
            summary.rejected_orders,
            summary.unknown_orders,
        )
        return summary

    def _record(self, event: dict[str, object]) -> None:
        """
        Flush one bounded decision or explicitly requested numerical account event.

        Args:
            event (dict[str, object]): Decision, attempt or numeric account metrics, never names, credentials or raw private payloads.

        Returns:
            None: Appends and flushes the event when an explicit audit stream was supplied.
        """
        if self.stream is not None:
            self.stream.write(json.dumps(event, allow_nan=False) + "\n")
            self.stream.flush()


def _number(value: float | None, *, signed: bool = False, suffix: str = "") -> str:
    """
    Format available numerical metrics while keeping missing values explicit.

    Args:
        value (float | None): Finite metric or unavailable evidence.
        signed (bool): Whether to include an explicit positive sign.
        suffix (str): Fixed unit suffix supplied by this module.

    Returns:
        str: Six-decimal value with optional sign/unit, or the word unavailable.
    """
    if value is None:
        return "unavailable"
    return (f"{value:+.6f}" if signed else f"{value:.6f}") + suffix
