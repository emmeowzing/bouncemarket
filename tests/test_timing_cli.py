"""
Verify fixed filters, timing compatibility aliases and round-boundary model ownership through the real CLI.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from attrs import evolve
from bouncemarket import env
from bouncemarket.cli.app import main
from bouncemarket.cli.parser import build_parser
from bouncemarket.game import capture
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.game.timing import TimingDecision, WithinRoundTiming
from bouncemarket.learning.network import PathClassifier
from bouncemarket.studies.live import predictors
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.trajectories.records import Arrival, Trajectory

from tests.support import analytic_round


@pytest.mark.parametrize("flag", ["--time-bets", "--tune-policy"])
@pytest.mark.parametrize("minimum_points", [0.0, 0.25])
def test_runtime_times_each_drop_without_adopting_stricter_filters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], flag: str, minimum_points: float
) -> None:
    """
    Preserve command filters across independently settled drops while timing delays each paper purchase to a fresh frame.

    Args:
        tmp_path (Path): Exclusive synthetic session output.
        monkeypatch (pytest.MonkeyPatch): Controlled timing and public stream, with no game connection or learning worker.
        capsys (pytest.CaptureFixture[str]): Actual structured CLI result.
        flag (str): Preferred timing option or compatible old spelling.
        minimum_points (float): Disabled or fixed per-round minimum spending target.

    Returns:
        None: Both drops buy under the original filters at the selected frame; no live filter tuner is constructed.
    """
    method = ForecastMethod(
        "fixed", lambda item, frame: ForecastValue(0.8), (), (), "synthetic", "fixed-model", "Fixed", position_model=PathClassifier(19)
    )
    monkeypatch.setattr(predictors, "neural_method", lambda path, **kwargs: method)
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", "00000000-0000-4000-8000-000000000001")
    observed: list[tuple[str, int]] = []

    def decide(controller: WithinRoundTiming, trajectory: Trajectory, frame: int, *args: object, **kwargs: object) -> TimingDecision:
        """
        Expose the selected within-drop action without performing physical work.

        Args:
            controller (WithinRoundTiming): Actual session timing owner.
            trajectory (Trajectory): Actual synthetic public prefix.
            frame (int): Announced causal frame.
            *args (object): Fixed model and purchase inputs.
            **kwargs (object): Fixed target qualification state.

        Returns:
            TimingDecision: Wait at frame ten and buy at frame eleven.
        """
        assert controller.settings.projection.members == 8
        observed.append((trajectory.round_id, frame))
        return TimingDecision("wait" if frame == 10 else "buy", "synthetic", 0.8)

    def forbidden(*args: object, **kwargs: object) -> None:
        """
        Reject unexpected account mutation, order transport or legacy filter fitting.

        Args:
            *args (object): Unused boundary inputs.
            **kwargs (object): Unused named inputs.

        Returns:
            None: Never returns normally.

        Raises:
            AssertionError: If the offline session crosses a removed or unauthorized boundary.
        """
        raise AssertionError("No live order, account creation or filter tuner is authorized")

    monkeypatch.setattr(WithinRoundTiming, "decide", decide)
    monkeypatch.setattr("bouncemarket.game.automation.buy_share", forbidden)
    monkeypatch.setattr("bouncemarket.game.benchmark_player.fresh_player", forbidden)
    monkeypatch.setattr("bouncemarket.learning.tuning.runtime.RuntimePolicyTuner", forbidden)

    def collect(config: PlayerConfig, output: Path, **callbacks: Callable[..., object]) -> int:
        """
        Drive actual collection callbacks through two synthetic independent drops.

        Args:
            config (PlayerConfig): Explicit synthetic existing observer.
            output (Path): Owned local evidence directory.
            **callbacks (Callable[..., object]): Actual CLI observation and settlement callbacks.

        Returns:
            int: Two complete independently settled drops.
        """
        assert config.base_url == "https://example.test" and output.exists()
        for index, identity in enumerate(("first", "second")):
            trajectory = evolve(analytic_round(identity, x=140), arrivals=(Arrival(index * 10.0, 11, 0, 12),))
            prefix = evolve(trajectory, complete=False, result_added=False, outcome=None, incomplete_reason="Synthetic prefix")
            for frame in (10, 11):
                callbacks["on_market"](prefix, frame, GameState(True, True, MarketPrices(0.7, 0.3), costs=MarketPrices(0.7, 0.3)))
            callbacks["on_result"](trajectory)
            callbacks["on_round"](trajectory)
            callbacks["on_retire"](identity)
        return 2

    monkeypatch.setattr(capture, "capture_rounds", collect)
    status = main(
        [
            "--device",
            "cpu",
            "auto-bet",
            "--base-url",
            "https://example.test",
            "--max-shares",
            "5",
            "--max-points",
            "5",
            "--shares-per-round",
            "1",
            "--min-points-per-round",
            str(minimum_points),
            "--min-win-probability",
            "0.7",
            "--min-edge",
            "0.2",
            "--max-share-price",
            "0.6",
            "--min-share-price",
            "0.1",
            flag,
            "--dry-run",
            "--output",
            str(tmp_path / "session"),
        ]
    )
    assert status == 0 and observed == [("first", 10), ("first", 11), ("second", 10), ("second", 11)]
    records = [json.loads(line) for line in (tmp_path / "session/automation-events.jsonl").read_text().splitlines()]
    attempts = [row for row in records if row["event"] == "hypothetical_order_attempt"]
    assert len(attempts) == 2 and all(row["frame"] == 11 for row in attempts)
    assert attempts[0]["policy_sha256"] == attempts[1]["policy_sha256"]
    assert all(row["minimum_edge"] == 0.2 and row["purchase_policy"]["min_win_probability"] == 0.7 for row in attempts)
    assert all(row["purchase_policy"]["min_points_per_round"] == minimum_points for row in attempts)
    final = json.loads(next(line for line in capsys.readouterr().out.splitlines() if line.startswith("{")))
    assert final["order_attempts"] == 0 and final["hypothetical"]["simulated_shares"] == 2
    assert final["tuning"] is None and final["timing"] is not None and not (tmp_path / "session/tuning").exists()


def test_timing_aliases_share_one_configuration_owner() -> None:
    """
    Resolve both supported spellings into the same canonical parsed inputs without loading Torch during help.

    Returns:
        None: Legacy names remain usable while the new option names own configuration.
    """
    command = [
        "auto-bet",
        "--base-url",
        "https://example.test",
        "--max-shares",
        "1",
        "--max-points",
        "1",
        "--output",
        "build/synthetic-timing",
    ]
    preferred = build_parser().parse_args([*command, "--time-bets", "--timing-config", "build/timing.json"])
    legacy = build_parser().parse_args([*command, "--tune-policy", "--tuner-config", "build/timing.json"])
    assert preferred.time_bets and legacy.time_bets and preferred.timing_config == legacy.timing_config
