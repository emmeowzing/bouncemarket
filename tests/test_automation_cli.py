"""
Verify live bet results and diagnostic streams through the real CLI without game access.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest
from attrs import evolve
from bouncemarket import env
from bouncemarket.cli.app import main
from bouncemarket.cli.commands import automation as automation_cli
from bouncemarket.cli.parser import build_parser
from bouncemarket.exceptions import GameError
from bouncemarket.game import automation, capture
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.studies.live import predictors
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.trajectories.records import Arrival, Trajectory

from tests.support import analytic_round


@pytest.mark.parametrize(("share_flag", "edge_flag"), [("--max-shares", "--min-edge"), ("--max-orders", "--minimum-edge")])
def test_purchase_control_names_and_legacy_aliases(share_flag: str, edge_flag: str) -> None:
    """
    Resolve streamlined share controls and compatible legacy names into one canonical namespace.

    Args:
        share_flag (str): Primary run-wide share cap or its existing compatibility alias.
        edge_flag (str): Primary edge threshold or its existing compatibility alias.

    Returns:
        None: Quantities above 100 and every configured eligibility/timing value survive parsing without executing orders.
    """
    arguments = build_parser().parse_args(
        [
            "auto-bet",
            "--dry-run",
            "--base-url",
            "https://example.test",
            share_flag,
            "10000",
            "--max-points",
            "10000",
            edge_flag,
            "0.1",
            "--shares-per-round",
            "5",
            "--bet-interval",
            "1.5",
            "--max-share-price",
            "0.6",
            "--min-win-probability",
            "0.8",
            "--output",
            "build/synthetic-orders",
        ]
    )
    assert arguments.max_shares == 10000 and arguments.min_edge == 0.1
    assert arguments.shares_per_round == 5 and arguments.bet_interval == 1.5
    assert arguments.max_share_price == 0.6 and arguments.min_win_probability == 0.8
    assert arguments.dry_run


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("dry_run", [False, True])
def test_automation_streams_results_and_preserves_unknown_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], debug: bool, accepted: bool, dry_run: bool
) -> None:
    """
    Exercise INFO stdout, DEBUG metrics, settlement results and failure cleanup without a terminal or real orders.

    Args:
        tmp_path (Path): Exclusive synthetic automation output directory.
        monkeypatch (pytest.MonkeyPatch): Fixed model, synthetic player and offline capture/transport boundaries.
        capsys (pytest.CaptureFixture[str]): Separate non-TTY stdout and stderr capture.
        debug (bool): Whether intermediate position and decision diagnostics were requested.
        accepted (bool): Whether the synthetic order transport confirms acceptance or fails with an unknown outcome.
        dry_run (bool): Whether the CLI must simulate every purchase without calling that transport.

    Returns:
        None: Live feed levels, result counts, evidence, unresolved status and resource cleanup match the actual outcome.
    """
    released: set[str] = set()
    now = 0.0
    monkeypatch.setattr(automation_cli, "monotonic", lambda: now)
    method = ForecastMethod("selected", lambda trajectory, frame: ForecastValue(0.9), (), (), "synthetic", "", "Fixed", released.add)
    monkeypatch.setattr(predictors, "neural_method", lambda path, **kwargs: method)
    player_id = "00000000-0000-4000-8000-000000000001"
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", player_id)

    def buy(config: PlayerConfig, side: Literal["left", "right"]) -> None:
        """
        Confirm one synthetic order or preserve its unknown acceptance.

        Args:
            config (PlayerConfig): Synthetic player used only in memory.
            side (Literal["left", "right"]): Chosen one-share side.

        Returns:
            None: Confirms acceptance without any HTTP request.

        Raises:
            GameError: If the controlled order outcome is unknown.
        """
        if dry_run:
            pytest.fail("Dry-run submitted a live order")
        assert config.player_id == player_id and side == "right"
        if not accepted:
            raise GameError("Synthetic order outcome is unknown")

    def collect(
        config: PlayerConfig,
        output: Path,
        *,
        rounds: int,
        seconds: float,
        on_market: Callable[[Trajectory, int, GameState], None],
        on_round: Callable[[Trajectory], None],
        on_retire: Callable[[str], None],
        on_result: Callable[[Trajectory], None],
    ) -> int:
        """
        Issue two independent forecasts before their winning and losing settlements.

        Args:
            config (PlayerConfig): Synthetic player configuration.
            output (Path): CLI-owned output root.
            rounds (int): Requested two-round target.
            seconds (float): Explicit bounded connection budget.
            on_market (Callable[[Trajectory, int, GameState], None]): Real forecast/order callback.
            on_round (Callable[[Trajectory], None]): Real settlement callback.
            on_retire (Callable[[str], None]): Real inference retirement callback.
            on_result (Callable[[Trajectory], None]): Real bet-result callback, independent of complete motion.

        Returns:
            int: One complete motion record; the other settled bet lacks the observed launch.
        """
        nonlocal now
        assert config.player_id == player_id and output.exists() and rounds == 2 and seconds > 0
        cases: tuple[tuple[str, Literal["left", "right"]], ...] = (("won", "right"), ("lost", "left"))
        for round_id, outcome in cases:
            now = 0.0 if round_id == "won" else 2.0
            trajectory = evolve(analytic_round(round_id), outcome=outcome, arrivals=(Arrival(0.5, 10, 0, 11),))
            if round_id == "lost":
                trajectory = evolve(trajectory, start_observed=False, complete=False, incomplete_reason="Started mid-drop")
            on_market(trajectory, 10, GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6)))
            on_retire(round_id)
            on_result(trajectory)
            if trajectory.complete:
                on_round(trajectory)
        return 1

    monkeypatch.setattr(automation, "buy_share", buy)
    monkeypatch.setattr(capture, "capture_rounds", collect)
    output = tmp_path / "orders"
    arguments = ["--debug"] if debug else []
    arguments.extend(
        [
            "--device",
            "cpu",
            "auto-bet",
            "--base-url",
            "https://example.test",
            "--max-shares",
            "2",
            "--max-points",
            "10000",
            "--shares-per-round",
            "2",
            "--bet-interval",
            "1",
            "--max-share-price",
            "0.6",
            "--min-win-probability",
            "0.9",
            "--min-edge",
            "0.05",
            "--rounds",
            "2",
            "--output",
            str(output),
        ]
    )

    if dry_run:
        arguments.append("--dry-run")

    # Own only this invocation's handlers so pytest's logging configuration cannot mask real CLI stream routing.
    root = logging.getLogger()
    with monkeypatch.context() as logging_scope:
        logging_scope.setattr(root, "handlers", [])
        logging_scope.setattr(root, "level", root.level)
        try:
            status = main(arguments)
        finally:
            for handler in root.handlers:
                handler.close()
    captured = capsys.readouterr()
    assert status == (0 if accepted or dry_run else 2)
    attempt_label = "Hypothetical bet attempt" if dry_run else "Bet attempt"
    assert "INFO Starting auto-bet command" in captured.out and f"INFO {attempt_label}:" in captured.out
    assert ("DEBUG Betting observation:" in captured.out) == debug
    assert ("DEBUG Betting metrics:" in captured.out) == debug
    events_text = (output / "automation-events.jsonl").read_text()
    events = [json.loads(line) for line in events_text.splitlines()]
    summary = events[-1]
    assert summary["event"] == "automation_summary"
    attempts = [event for event in events if event["event"] == ("hypothetical_order_attempt" if dry_run else "order_attempt")]
    assert attempts[0]["purchase_policy"] == {
        "shares_per_round": 2,
        "bet_interval": 1.0,
        "max_share_price": 0.6,
        "min_win_probability": 0.9,
    }
    if dry_run:
        assert summary["mode"] == "dry-run"
        assert summary["order_attempts"] == summary["accepted_orders"] == summary["worst_case_points_reserved"] == 0
        assert summary["wins"] == summary["losses"] == summary["failed_or_unknown_orders"] == 0
        assert summary["hypothetical"]["share_attempts"] == summary["hypothetical"]["simulated_shares"] == 2
        assert summary["hypothetical"]["wins"] == summary["hypothetical"]["losses"] == 1
        assert summary["hypothetical"]["settled_net_points"] == pytest.approx(-0.2)
        assert "Hypothetical buy:" in captured.out and "Bet accepted:" not in captured.out
    else:
        assert summary["order_attempts"] == (2 if accepted else 1)
        assert summary["wins"] == summary["losses"] == int(accepted)
        assert summary["failed_or_unknown_orders"] == int(not accepted)
    assert summary["unsettled_orders"] == 0
    assert "won" in released
    if accepted or dry_run:
        assert "result=WON" in captured.out and "result=LOST" in captured.out
        summaries = [json.loads(line) for line in captured.out.splitlines() if line.startswith("{")]
        assert len(summaries) == 1 and summaries[0]["complete_rounds"] == 1
        assert (summaries[0]["hypothetical"]["wins"] if dry_run else summaries[0]["wins"]) == 1
        assert not captured.err and "lost" in released
    else:
        assert "Bet failed or outcome unknown" in captured.err and "Bet result:" not in captured.out
    assert player_id not in captured.out + captured.err + events_text
