"""
Query attributable live returns and purchase-time confidence from a bounded private automation-event prefix.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Literal

import cattrs
from attrs import frozen

from bouncemarket.game.purchase import PurchasePolicy
from bouncemarket.studies.live.session import ForecastSummary
from bouncemarket.trajectories.serialization import record_converter

__all__ = ["BettingGroup", "BettingReport", "read_betting_report"]

_LOGGER = logging.getLogger(__name__)


@frozen
class _Projection:
    """
    Project only the recorded computational coverage needed by the execution report.

    Attributes:
        members (int): Requested projection members, including unfinished hypotheses.
        closed_members (int): Members with a known modeled close boundary.
        reason (str): Recorded bounded timing explanation, absent in older minimal projections.
    """

    members: int
    closed_members: int
    reason: str = ""


@frozen
class _Order:
    """
    Retain decision evidence without account configuration or raw stream fields.

    Attributes:
        attempt (int): Session-local reserved request number.
        round_id (str): Internal settlement join key, never exported.
        forced_minimum (bool): Whether the spending target was active when the share was selected.
        modeled_win_probability (float): Actual selected-side probability at purchase time.
        quoted_cost (float): Decision-time one-share quote, separate from the execution charge.
        minimum_edge (float): Caller-selected edge requirement at this decision.
        purchase_policy (PurchasePolicy): Recorded immutable filters.
        frame (int): Actual announced decision cutoff.
        side (Literal["left", "right"]): Selected outcome.
        timing (_Projection | None): Optional projection coverage, absent for untimed orders.
    """

    attempt: int
    round_id: str
    forced_minimum: bool
    modeled_win_probability: float
    quoted_cost: float
    minimum_edge: float
    purchase_policy: PurchasePolicy
    frame: int
    side: Literal["left", "right"]
    timing: _Projection | None = None


@frozen
class _Result:
    """
    Retain attributable settlement facts without exporting the round identity.

    Attributes:
        attempt (int): Matching accepted request number.
        round_id (str): Matching internal round key.
        won (bool): Observed selected-side outcome.
        outcome (Literal["left", "right"]): Independently observed market result, including partial motion captures.
        execution_cost (float | None): Attributed server charge, unavailable when reconciliation failed.
        execution_net_points (float | None): One-point payout minus that attributed charge.
    """

    attempt: int
    round_id: str
    won: bool
    outcome: Literal["left", "right"]
    execution_cost: float | None
    execution_net_points: float | None


@frozen
class _Round:
    """
    Validate observed market completions independently of whether an order was placed.

    Attributes:
        round_id (str): Internal capture-owned round key.
        outcome (Literal["left", "right"]): Observed market result.
    """

    round_id: str
    outcome: Literal["left", "right"]


@frozen
class _Quote:
    """
    Retain a later recorded forecast only for retrospective order-time comparison.

    Attributes:
        round_id (str): Internal round join key, never exported.
        frame (int): Announced forecast cutoff.
        probability_right (float): Already committed probability without retrospective inference.
        betting_open (bool): Whether the observed state still reported an open market.
    """

    round_id: str
    frame: int
    probability_right: float
    betting_open: bool


@frozen
class BettingGroup:
    """
    Describe one accepted-order group with execution coverage and decision-time quality.

    Attributes:
        accepted_orders (int): Confirmed accepted requests in this group.
        settled_orders (int): Accepted requests with an observed result.
        wins (int): Winning settled shares.
        win_rate (float | None): Winning fraction among settled shares, absent before settlement.
        mean_modeled_probability (float | None): Mean purchase-time confidence for the same settled shares.
        brier_score (float | None): Selected-side probability error for those settled shares.
        priced_orders (int): Settled shares with reconciled charges and net returns.
        spent_points (float | None): Settled costs, absent if any settled charge is unknown.
        settled_net_points (float | None): Attributable settled net, absent with incomplete cost coverage.
        return_on_cost (float | None): Settled net divided by positive complete costs.
        below_probability_filter (int): Accepted shares below their recorded probability requirement.
        below_edge_filter (int): Accepted shares below their recorded quoted-edge requirement.
        negative_quoted_edge (int): Accepted shares whose modeled probability was below the quote.
        timed_orders (int): Accepted requests retaining a physical-projection record.
        unfinished_projection_orders (int): Timed requests with fewer closed members than requested.
        close_guard_orders (int): Timed requests explicitly permitted by the modeled close guard.
    """

    accepted_orders: int
    settled_orders: int
    wins: int
    win_rate: float | None
    mean_modeled_probability: float | None
    brier_score: float | None
    priced_orders: int
    spent_points: float | None
    settled_net_points: float | None
    return_on_cost: float | None
    below_probability_filter: int
    below_edge_filter: int
    negative_quoted_edge: int
    timed_orders: int
    unfinished_projection_orders: int
    close_guard_orders: int


@frozen
class BettingReport:
    """
    Separate execution yield from the later forecast score and retain unresolved evidence explicitly.

    Attributes:
        source_sha256 (str): Digest of the exact input prefix read, including a possible unfinished final line.
        source_bytes (int): Number of input bytes inspected under the caller's bound.
        incomplete_tail (bool): Whether an unfinished last JSONL line was excluded from interpretation.
        settled_rounds (int): Observed market completions, including no-purchase and partial-motion captures.
        attempted_orders (int): Distinct explicitly recorded live order reservations.
        rejected_orders (int): Requests explicitly refused by the server.
        unknown_orders (int): Explicitly uncertain acceptance outcomes.
        pending_attempts (int): Reservations without an accepted, rejected or unknown event in this prefix.
        unsettled_orders (int): Accepted shares without an observed settlement.
        unsupported_order_events (int): Unrecognized execution-event kinds that prevent a complete yield claim.
        duplicate_events (int): Repeated identical logical accepted/result/settlement facts, counted once.
        net_points_per_round (float | None): Complete attributable net per observed settlement, absent with unresolved exposure.
        late_forecast (ForecastSummary | None): Last recorded last-open-market forecast metric, separate from purchase-time quality.
        all_orders (BettingGroup): Every confirmed accepted live share.
        minimum_active (BettingGroup): Shares selected while the minimum-spending target was active.
        ordinary (BettingGroup): Shares selected while the minimum-spending target was inactive.
        traded_rounds (int): Distinct rounds containing accepted shares.
        traded_rounds_with_later_forecasts (int): Traded rounds with a later observed open-market forecast.
        losing_orders_with_later_correct_forecasts (int): Lost shares followed by a later correct observed forecast.
        orders_with_later_opposite_forecasts (int): Accepted shares followed by a later opposite observed pick.
    """

    source_sha256: str
    source_bytes: int
    incomplete_tail: bool
    settled_rounds: int
    attempted_orders: int
    rejected_orders: int
    unknown_orders: int
    pending_attempts: int
    unsettled_orders: int
    unsupported_order_events: int
    duplicate_events: int
    net_points_per_round: float | None
    late_forecast: ForecastSummary | None
    all_orders: BettingGroup
    minimum_active: BettingGroup
    ordinary: BettingGroup
    traded_rounds: int = 0
    traded_rounds_with_later_forecasts: int = 0
    losing_orders_with_later_correct_forecasts: int = 0
    orders_with_later_opposite_forecasts: int = 0


def _mapping(value: object) -> dict[str, object]:
    """
    Narrow one decoded object without coercing keys or retaining a caller-owned mapping.

    Args:
        value (object): Decoded JSON container.

    Returns:
        dict[str, object]: New string-keyed view for typed projection.

    Raises:
        ValueError: If the input is not a string-keyed object.
    """
    if not isinstance(value, dict):
        raise ValueError("Expected an automation-event object")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError("Expected string automation-event keys")
        result[key] = item
    return result


def _group(orders: tuple[_Order, ...], results: dict[int, _Result]) -> BettingGroup:
    """
    Summarize a selected immutable order group using only confirmed matching settlements.

    Args:
        orders (tuple[_Order, ...]): Accepted-order projection for one group.
        results (dict[int, _Result]): Validated session-local outcome joins, never mutated.

    Returns:
        BettingGroup: Descriptive purchase quality and attributable returns with unknown costs preserved.
    """
    settled = tuple((order, results[order.attempt]) for order in orders if order.attempt in results)
    count = len(settled)
    wins = sum(result.won for _, result in settled)
    costs = tuple(result.execution_cost for _, result in settled if result.execution_cost is not None)
    nets = tuple(result.execution_net_points for _, result in settled if result.execution_net_points is not None)
    spent = math.fsum(costs) if len(costs) == count else None
    net = math.fsum(nets) if len(nets) == count else None
    return BettingGroup(
        len(orders),
        count,
        wins,
        wins / count if count else None,
        math.fsum(order.modeled_win_probability for order, _ in settled) / count if count else None,
        math.fsum((order.modeled_win_probability - result.won) ** 2 for order, result in settled) / count if count else None,
        len(costs),
        spent,
        net,
        net / spent if net is not None and spent is not None and spent > 0 else None,
        sum(order.modeled_win_probability < order.purchase_policy.min_win_probability for order in orders),
        sum(order.modeled_win_probability - order.quoted_cost < order.minimum_edge for order in orders),
        sum(order.modeled_win_probability < order.quoted_cost for order in orders),
        sum(order.timing is not None for order in orders),
        sum(order.timing is not None and order.timing.closed_members < order.timing.members for order in orders),
        sum(order.timing is not None and order.timing.reason == "close_guard" for order in orders),
    )


def read_betting_report(path: Path, *, max_bytes: int = 256 * 1024 * 1024) -> BettingReport:
    """
    Read one bounded append-only live log prefix without collecting, betting or exporting account identities.

    Native filesystem errors propagate from the selected input without changing their exception type.

    Args:
        path (Path): Explicit session directory or automation-events.jsonl file.
        max_bytes (int): Positive aggregate input-byte bound, independent of record counts.

    Returns:
        BettingReport: Source-bound live execution evidence; an unfinished final line remains explicit.

    Raises:
        ValueError: If the input exceeds its bound, contains invalid or conflicting facts, or describes paper execution.
    """
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("Use a positive betting-report source-byte budget")
    source = path / "automation-events.jsonl" if path.is_dir() else path
    size = source.stat().st_size
    if size > max_bytes:
        raise ValueError("Betting evidence exceeds the selected dataset byte budget")
    with source.open("rb") as stream:
        data = stream.read(size)
    if len(data) != size:
        raise ValueError("Betting evidence was truncated while reading its prefix")
    incomplete = bool(data and not data.endswith(b"\n"))
    lines = data.splitlines()
    if incomplete:
        lines = lines[:-1]
    _LOGGER.info("Reading %d complete automation records from %d bounded bytes", len(lines), size)

    # Event projections intentionally ignore unrelated fields while retaining strict scalar and named-record validation.
    converter = record_converter().copy(forbid_extra_keys=False)
    orders: dict[int, _Order] = {}
    results: dict[int, _Result] = {}
    rounds: dict[str, _Round] = {}
    explicit_rounds: set[str] = set()
    quotes: dict[str, _Quote] = {}
    attempts: set[int] = set()
    rejected: set[int] = set()
    unknown: set[int] = set()
    late: ForecastSummary | None = None
    duplicates = unsupported = 0
    for number, line in enumerate(lines, 1):
        try:
            row = _mapping(json.loads(line))
            event = converter.structure(row["event"], str)
            if event.startswith("hypothetical_") or row.get("mode") not in {None, "live"}:
                raise ValueError("Paper evidence is outside the live-execution report contract")
            if event == "order_accepted":
                order = converter.structure(row, _Order)
                if (
                    order.attempt < 1
                    or order.frame < 0
                    or not order.round_id
                    or any(not math.isfinite(value) or not 0 <= value <= 1 for value in (order.modeled_win_probability, order.quoted_cost))
                    or not math.isfinite(order.minimum_edge)
                    or not 0 < order.minimum_edge < 1
                    or order.timing is not None
                    and not 0 <= order.timing.closed_members <= order.timing.members
                ):
                    raise ValueError("Invalid accepted-order evidence")
                if order.attempt in orders:
                    if orders[order.attempt] != order:
                        raise ValueError("Conflicting accepted-order evidence")
                    duplicates += 1
                orders[order.attempt] = order
            elif event == "bet_result":
                result = converter.structure(row, _Result)
                cost, net = result.execution_cost, result.execution_net_points
                if (
                    result.attempt < 1
                    or not result.round_id
                    or (cost is None) != (net is None)
                    or cost is not None
                    and (not math.isfinite(cost) or not 0 <= cost <= 1)
                    or net is not None
                    and (not math.isfinite(net) or cost is None or not math.isclose(net, result.won - cost, abs_tol=1e-8))
                ):
                    raise ValueError("Invalid execution-cost evidence")
                if result.attempt in results:
                    if results[result.attempt] != result:
                        raise ValueError("Conflicting order-settlement evidence")
                    duplicates += 1
                results[result.attempt] = result
                observed = _Round(result.round_id, result.outcome)
                if result.round_id in rounds and rounds[result.round_id] != observed:
                    raise ValueError("Conflicting observed market outcome")
                rounds[result.round_id] = observed
            elif event == "settlement":
                settled = converter.structure(row, _Round)
                if not settled.round_id:
                    raise ValueError("Invalid market-settlement evidence")
                if settled.round_id in rounds:
                    if rounds[settled.round_id] != settled:
                        raise ValueError("Conflicting market-settlement evidence")
                    duplicates += int(settled.round_id in explicit_rounds)
                rounds[settled.round_id] = settled
                explicit_rounds.add(settled.round_id)
            elif event in {"order_attempt", "order_rejected", "order_unknown"}:
                attempt = converter.structure(row["attempt"], int)
                if attempt < 1:
                    raise ValueError("Invalid order reservation")
                attempts.add(attempt)
                if event == "order_rejected":
                    rejected.add(attempt)
                elif event == "order_unknown":
                    unknown.add(attempt)
            elif event == "session_metrics":
                sample = _mapping(row["sample"])
                late = converter.structure(sample["forecast"], ForecastSummary)
            elif event == "quote_forecast":
                quote = converter.structure(row["quote"], _Quote)
                if (
                    not quote.round_id
                    or quote.frame < 0
                    or not math.isfinite(quote.probability_right)
                    or not 0 <= quote.probability_right <= 1
                ):
                    raise ValueError("Invalid committed quote forecast")
                previous = quotes.get(quote.round_id)
                if quote.betting_open and quote.round_id not in rounds and (previous is None or quote.frame >= previous.frame):
                    quotes[quote.round_id] = quote
            elif event.startswith("order_"):
                unsupported += 1
        except KeyError, TypeError, ValueError, cattrs.ClassValidationError:
            # Validation internals can include private payloads; even debug diagnostics expose only the bounded row number.
            raise ValueError(f"Invalid or unsupported live automation evidence at line {number}") from None

    # A settlement without its accepted decision cannot establish the stated probability or bot-owned cost attribution.
    if any(
        attempt not in orders or orders[attempt].round_id != result.round_id or (orders[attempt].side == result.outcome) != result.won
        for attempt, result in results.items()
    ):
        raise ValueError("Betting settlements lack matching accepted decisions or observed market completions")
    if not set(orders) <= attempts:
        raise ValueError("Accepted betting evidence lacks prior order reservations")
    if set(orders) & (rejected | unknown) or rejected & unknown:
        raise ValueError("Betting acceptance outcomes conflict for one reserved request")
    all_orders = tuple(orders.values())
    total = _group(all_orders, results)
    unsettled = len(orders) - len(results)
    pending = len(attempts - orders.keys() - rejected - unknown)
    complete = not incomplete and not unsettled and not pending and not unknown and not unsupported
    # The forecast recorder excludes incomplete motion, while buyer outcomes and session counters still own real game completions.
    settled_count = max(len(rounds), late.settled_rounds if late is not None else 0)
    yield_per_round = (
        total.settled_net_points / settled_count if complete and settled_count and total.settled_net_points is not None else None
    )
    later = tuple(
        (order, quotes[order.round_id]) for order in all_orders if order.round_id in quotes and quotes[order.round_id].frame > order.frame
    )
    report = BettingReport(
        hashlib.sha256(data).hexdigest(),
        size,
        incomplete,
        settled_count,
        len(attempts),
        len(rejected),
        len(unknown),
        pending,
        unsettled,
        unsupported,
        duplicates,
        yield_per_round,
        late,
        total,
        _group(tuple(order for order in all_orders if order.forced_minimum), results),
        _group(tuple(order for order in all_orders if not order.forced_minimum), results),
        traded_rounds=len({order.round_id for order in all_orders}),
        traded_rounds_with_later_forecasts=len({order.round_id for order, _ in later}),
        losing_orders_with_later_correct_forecasts=sum(
            order.attempt in results
            and not results[order.attempt].won
            and ("right" if quote.probability_right >= 0.5 else "left") == rounds[order.round_id].outcome
            for order, quote in later
        ),
        orders_with_later_opposite_forecasts=sum(
            ("right" if quote.probability_right >= 0.5 else "left") != order.side for order, quote in later
        ),
    )
    _LOGGER.info(
        "Betting report complete: settlements=%d accepted=%d unsettled=%d unknown=%d net_points_per_round=%s",
        report.settled_rounds,
        total.accepted_orders,
        unsettled,
        len(unknown),
        yield_per_round,
    )
    return report
