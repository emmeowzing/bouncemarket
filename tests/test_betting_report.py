"""
Verify execution-time evidence, all-round yield, cost coverage and private-field exclusion without game transport.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from attrs import asdict
from bouncemarket.game.betting_report import read_betting_report
from bouncemarket.game.purchase import PurchasePolicy
from bouncemarket.studies.live.session import ForecastSummary


def _events() -> list[dict[str, object]]:
    """
    Build two attributable shares and one no-purchase round using synthetic private-field sentinels.

    Returns:
        list[dict[str, object]]: Immutable-fact wire examples with different quote and execution costs.
    """
    events: list[dict[str, object]] = [
        {"event": "account_update", "account": {"player": "SYNTHETIC_PRIVATE_BEARER", "name": "synthetic-private-name"}}
    ]
    policy = asdict(PurchasePolicy(min_win_probability=0.88, min_points_per_round=1))
    for attempt, probability, quote, cost, won in ((1, 0.6, 0.8, 0.6, False), (2, 0.9, 0.3, 0.2, True)):
        identity = f"synthetic-private-round-{attempt}"
        events.extend(
            (
                {"event": "order_attempt", "attempt": attempt},
                {
                    "event": "order_accepted",
                    "attempt": attempt,
                    "round_id": identity,
                    "forced_minimum": attempt == 1,
                    "modeled_win_probability": probability,
                    "frame": 10,
                    "side": "right",
                    "quoted_cost": quote,
                    "minimum_edge": 0.1,
                    "purchase_policy": policy,
                    "timing": {"members": 8, "closed_members": 2, "unused_private_field": "SYNTHETIC_PRIVATE_BEARER"},
                },
                {
                    "event": "quote_forecast",
                    "quote": {"round_id": identity, "frame": 20, "probability_right": float(won), "betting_open": True},
                },
                {"event": "settlement", "round_id": identity, "outcome": "right" if won else "left"},
                {
                    "event": "bet_result",
                    "attempt": attempt,
                    "round_id": identity,
                    "won": won,
                    "outcome": "right" if won else "left",
                    "execution_cost": cost,
                    "execution_net_points": float(won) - cost,
                },
            )
        )
    events.extend(
        (
            {"event": "settlement", "round_id": "synthetic-no-purchase", "outcome": "left"},
            {"event": "session_metrics", "sample": {"forecast": asdict(ForecastSummary(3, 3, 1.0, 0.01, 0, 0, 0))}},
        )
    )
    return events


def _write(path: Path, events: list[dict[str, object]]) -> None:
    """
    Write complete synthetic event lines without retaining credentials or contacting the game.

    Args:
        path (Path): Owned fixture destination.
        events (list[dict[str, object]]): Synthetic logical facts in stream order.

    Returns:
        None: Creates one newline-terminated JSONL test source.
    """
    path.write_text("".join(json.dumps(event) + "\n" for event in events))


def test_report_uses_execution_costs_and_all_rounds_without_exporting_private_fields(tmp_path: Path) -> None:
    """
    Keep late forecast accuracy distinct from the decisions that actually spent points.

    Args:
        tmp_path (Path): Synthetic numerical evidence directory.

    Returns:
        None: Quotes do not substitute for fills, abstentions remain in the denominator, and identifiers stay absent.
    """
    source = tmp_path / "automation-events.jsonl"
    _write(source, _events())
    report = read_betting_report(tmp_path)
    assert report.settled_rounds == 3 and report.all_orders.settled_orders == 2
    assert report.all_orders.win_rate == 0.5 and report.all_orders.mean_modeled_probability == pytest.approx(0.75)
    assert report.late_forecast is not None and report.late_forecast.accuracy == 1
    assert report.all_orders.spent_points == pytest.approx(0.8) and report.all_orders.settled_net_points == pytest.approx(0.2)
    assert report.net_points_per_round == pytest.approx(0.2 / 3)
    assert report.minimum_active.below_probability_filter == report.minimum_active.negative_quoted_edge == 1
    assert report.minimum_active.settled_net_points == pytest.approx(-0.6)
    assert report.ordinary.settled_net_points == pytest.approx(0.8)
    assert report.all_orders.unfinished_projection_orders == 2
    assert report.traded_rounds == report.traded_rounds_with_later_forecasts == 2
    assert report.losing_orders_with_later_correct_forecasts == report.orders_with_later_opposite_forecasts == 1
    exported = json.dumps(asdict(report))
    assert "SYNTHETIC_PRIVATE_BEARER" not in exported and "synthetic-private" not in exported


def test_unpriced_or_pending_effects_prevent_a_complete_yield_claim(tmp_path: Path) -> None:
    """
    Preserve unresolved charges and an unfinished stream tail instead of inventing a profitable complete result.

    Args:
        tmp_path (Path): Owned incomplete synthetic source.

    Returns:
        None: Known win counts survive, but unavailable costs and pending acceptance leave net yield unknown.
    """
    events = _events()
    result = next(event for event in events if event["event"] == "bet_result")
    result["execution_cost"] = result["execution_net_points"] = None
    events.append({"event": "order_attempt", "attempt": 3})
    source = tmp_path / "events.jsonl"
    _write(source, events)
    with source.open("ab") as stream:
        stream.write(b'{"event":"order_accepted"')
    report = read_betting_report(source)
    assert report.incomplete_tail and report.pending_attempts == 1
    assert report.all_orders.wins == 1 and report.all_orders.priced_orders == 1
    assert report.all_orders.settled_net_points is None and report.net_points_per_round is None


def test_betting_report_rejects_conflicts_bounds_and_paper_inputs(tmp_path: Path) -> None:
    """
    Refuse unsupported evidence with bounded diagnostics that never echo its private payload.

    Args:
        tmp_path (Path): Owned malformed and contradictory sources.

    Returns:
        None: Conflicts, byte overflow and hypothetical execution remain distinct from measured live yield.
    """
    source = tmp_path / "events.jsonl"
    events = _events()
    accepted = next(event for event in events if event["event"] == "order_accepted")
    events.append({**accepted, "modeled_win_probability": 0.1, "unused": "SYNTHETIC_PRIVATE_BEARER"})
    _write(source, events)
    with pytest.raises(ValueError, match="Invalid or unsupported live automation evidence") as failure:
        read_betting_report(source)
    assert "SYNTHETIC_PRIVATE_BEARER" not in str(failure.value)
    with pytest.raises(ValueError, match="byte budget"):
        read_betting_report(source, max_bytes=1)
    _write(source, [{"event": "hypothetical_order_attempt", "mode": "dry-run"}])
    with pytest.raises(ValueError, match="Invalid or unsupported live automation evidence"):
        read_betting_report(source)


def test_unknown_execution_events_remain_explicit(tmp_path: Path) -> None:
    """
    Preserve unsupported execution coverage rather than silently certifying a partial protocol.

    Args:
        tmp_path (Path): Owned future-version synthetic event stream.

    Returns:
        None: Known settled statistics remain queryable while whole-session yield is withheld.
    """
    source = tmp_path / "events.jsonl"
    _write(source, [*_events(), {"event": "order_future_version", "unused": "synthetic"}])
    report = read_betting_report(source)
    assert report.all_orders.settled_net_points == pytest.approx(0.2)
    assert report.unsupported_order_events == 1 and report.net_points_per_round is None


def test_partial_capture_settlements_keep_actual_trade_losses_and_no_order_rounds(tmp_path: Path) -> None:
    """
    Reconcile buyer outcomes independently of the stricter complete-motion forecast recorder.

    Args:
        tmp_path (Path): Synthetic partial capture with an attributable accepted loss.

    Returns:
        None: A missing forecast-recorder settlement does not erase a real trade or omit a recorded no-order market completion.
    """
    source = tmp_path / "events.jsonl"
    events = [event for event in _events() if not (event["event"] == "settlement" and event.get("round_id") == "synthetic-private-round-1")]
    _write(source, events)
    report = read_betting_report(source)
    assert report.settled_rounds == 3 and report.all_orders.settled_orders == 2
    assert report.all_orders.settled_net_points == pytest.approx(0.2)
    assert report.net_points_per_round == pytest.approx(0.2 / 3)


def test_incomplete_tail_and_contradictory_acceptance_cannot_certify_yield(tmp_path: Path) -> None:
    """
    Withhold complete yield when the unparsed suffix or acceptance lifecycle leaves execution evidence incomplete.

    Args:
        tmp_path (Path): Synthetic append-only source directory.

    Returns:
        None: An unfinished event with no preceding reservation remains uncertain, and contradictory outcomes are rejected.
    """
    source = tmp_path / "events.jsonl"
    _write(source, _events())
    with source.open("ab") as stream:
        stream.write(b'{"event":"order_attempt"')
    report = read_betting_report(source)
    assert report.pending_attempts == 0 and report.incomplete_tail
    assert report.net_points_per_round is None
    _write(source, [*_events(), {"event": "order_rejected", "attempt": 1}])
    with pytest.raises(ValueError, match="acceptance outcomes conflict"):
        read_betting_report(source)


def test_report_cli_requires_expected_source_without_exporting_private_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Exercise the shared standalone leaf against a retained digest and a mismatched source requirement.

    Args:
        tmp_path (Path): Synthetic local event directory.
        monkeypatch (pytest.MonkeyPatch): Process argument boundary, without any network patch or game client.
        capsys (pytest.CaptureFixture[str]): Numerical stdout and bounded diagnostic capture.

    Returns:
        None: A matching source prints attributable numbers; a mismatch returns failure without evidence contents.
    """
    from bouncemarket.cli.commands import betting_results

    source = tmp_path / "events.jsonl"
    _write(source, _events())
    digest = read_betting_report(source).source_sha256
    arguments = ["betting-results", "--input", str(source), "--expected-sha256", digest]
    monkeypatch.setattr(sys, "argv", arguments)
    assert betting_results.main() == 0
    exported = capsys.readouterr().out
    assert json.loads(exported)["source_sha256"] == digest and "SYNTHETIC_PRIVATE_BEARER" not in exported
    monkeypatch.setattr(sys, "argv", [*arguments[:-1], "0" * 64])
    assert betting_results.main() == 2
    assert capsys.readouterr().out == ""
