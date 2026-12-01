"""
Exercise runtime policy initialization and issuance through the real betting CLI without a game connection.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from attrs import evolve
from bouncemarket import env
from bouncemarket.cli.app import main
from bouncemarket.game import capture
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.learning.tuning.records import PolicyParameters, TunerSettings
from bouncemarket.learning.tuning.runtime import parameters_digest
from bouncemarket.studies.live import predictors
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.trajectories.records import Arrival, Trajectory

from tests.support import analytic_round

if TYPE_CHECKING:
    from bouncemarket.studies.live.market import MarketQuote


@pytest.mark.parametrize("minimum_points", [0.0, 0.25])
def test_runtime_command_initializes_tuner_and_issues_only_new_drop_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    minimum_points: float,
) -> None:
    """
    Preserve exact command starts, fixed caps, score-before-learning and dry-run transport while issuing changed filters.

    Args:
        tmp_path (Path): Exclusive synthetic session output.
        monkeypatch (pytest.MonkeyPatch): Controlled tuner and public stream.
        capsys (pytest.CaptureFixture[str]): Actual structured CLI summary.
        minimum_points (float): Disabled target or fixed floor surviving the stricter next-drop controls.

    Returns:
        None: The stricter next-drop filter abstains only when the fixed spending floor is disabled.
    """
    start = PolicyParameters(0.7, 0.2, 0.6, 0.0, 0.1)
    changed = evolve(start, min_win_probability=0.9)
    method = ForecastMethod("fixed", lambda item, frame: ForecastValue(0.8), (), (), "synthetic", "fixed-model", "Fixed")
    monkeypatch.setattr(predictors, "neural_method", lambda path, **kwargs: method)
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", "00000000-0000-4000-8000-000000000001")
    observed: list[str] = []

    class ControlledTuner:
        """
        Supply deterministic boundary controls without background timing or live game access.
        """

        completed_fits = 1
        adoptions = 1
        current = start

        def begin_round(self, round_id: str, model: ForecastMethod) -> PolicyParameters:
            """
            Keep the first drop's controls stable and change only on the second independent identity.

            Args:
                round_id (str): Actual public synthetic drop.
                model (ForecastMethod): Shared fixed forecast revision.

            Returns:
                PolicyParameters: Exact start or predeclared next-drop setting.
            """
            assert model == method
            self.current = changed if round_id == "second" else start
            return self.current

        def observe(self, quote: MarketQuote) -> None:
            """
            Retain callback ordering evidence for each causal quote.

            Args:
                quote (MarketQuote): Same issued probability and executable costs used by the buyer.

            Returns:
                None: Records only the synthetic public drop identity.
            """
            observed.append(quote.round_id)

        def settle(self, trajectory: Trajectory) -> None:
            """
            Verify that the real CLI committed outcomes before admitting a tuning label.

            Args:
                trajectory (Trajectory): Newly settled complete synthetic drop.

            Returns:
                None: Confirms scored-before-learning stream ownership.
            """
            records = [json.loads(line) for line in (tmp_path / "session/automation-events.jsonl").read_text().splitlines()]
            assert any(row["event"] == "session_metrics" and row["sample"]["forecast"]["scored_rounds"] >= 1 for row in records)
            if trajectory.round_id == "first":
                assert any(row["event"] == "hypothetical_bet_result" for row in records)

    def factory(
        initial: PolicyParameters,
        settings: TunerSettings,
        output: Path,
        stream: io.TextIOWrapper,
        *,
        shares_per_round: int,
        max_shares: int,
        max_points: float,
        min_points_per_round: float,
    ) -> nullcontext[ControlledTuner]:
        """
        Observe initialization by the real runtime command without starting a trainer.

        Args:
            initial (PolicyParameters): Exact command-provided starting filters.
            settings (TunerSettings): Parsed grouped investor defaults.
            output (Path): New private tuning destination.
            stream (io.TextIOWrapper): Caller-owned numerical audit stream.
            shares_per_round (int): Immutable user per-drop cap.
            max_shares (int): Immutable user run cap.
            max_points (float): Immutable user point reservations.
            min_points_per_round (float): Immutable per-drop spending target.

        Returns:
            nullcontext[ControlledTuner]: Controlled entered owner.
        """
        assert initial == start and output == tmp_path / "session/tuning"
        assert shares_per_round == 1 and max_shares == 5 and max_points == 5
        assert min_points_per_round == minimum_points
        assert settings.objective.drawdown_weight == 0.1 and not stream.closed
        return nullcontext(ControlledTuner())

    monkeypatch.setattr("bouncemarket.learning.tuning.runtime.RuntimePolicyTuner", factory)

    def forbidden(*args: object, **kwargs: object) -> None:
        """
        Reject unexpected order transport or fresh-account creation.

        Args:
            *args (object): Unused inputs.
            **kwargs (object): Unused named inputs.

        Returns:
            None: Never returns normally.

        Raises:
            AssertionError: If the offline test attempts an external mutation.
        """
        raise AssertionError("No order or account mutation is authorized")

    monkeypatch.setattr("bouncemarket.game.automation.buy_share", forbidden)
    monkeypatch.setattr("bouncemarket.game.benchmark_player.fresh_player", forbidden)

    def collect(config: PlayerConfig, output: Path, **callbacks: Callable[..., object]) -> int:
        """
        Drive the actual CLI callbacks through two complete drops and repeated frames.

        Args:
            config (PlayerConfig): Synthetic existing observer.
            output (Path): Owned session output.
            **callbacks (Callable[..., object]): Actual CLI callbacks.

        Returns:
            int: Two complete independently settled drops.
        """
        assert config.base_url == "https://example.test" and output.exists()
        for index, identity in enumerate(("first", "second")):
            trajectory = evolve(analytic_round(identity, x=140), arrivals=(Arrival(index * 10.0, 11, 0, 12),))
            prefix = evolve(trajectory, complete=False, result_added=False, outcome=None, incomplete_reason="Synthetic prefix")
            for frame in (10, 11):
                callbacks["on_market"](prefix, frame, GameState(True, True, MarketPrices(0.7, 0.3), costs=MarketPrices(0.7, 0.3)))
            callbacks["on_retire"](identity)
            callbacks["on_result"](trajectory)
            callbacks["on_round"](trajectory)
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
            "--tune-policy",
            "--dry-run",
            "--output",
            str(tmp_path / "session"),
        ]
    )
    assert status == 0 and observed == ["first", "first", "second", "second"]
    records = [json.loads(line) for line in (tmp_path / "session/automation-events.jsonl").read_text().splitlines()]
    attempts = [row for row in records if row["event"] == "hypothetical_order_attempt"]
    assert len(attempts) == (2 if minimum_points else 1) and attempts[0]["round_id"] == "first"
    assert attempts[0]["policy_sha256"] == parameters_digest(start) and attempts[0]["minimum_edge"] == 0.2
    assert all(row["purchase_policy"]["min_points_per_round"] == minimum_points for row in attempts)
    if minimum_points:
        assert attempts[1]["round_id"] == "second" and attempts[1]["forced_minimum"]
        assert attempts[1]["policy_sha256"] == parameters_digest(changed)
    final = json.loads(next(line for line in capsys.readouterr().out.splitlines() if line.startswith("{")))
    assert final["order_attempts"] == 0 and final["hypothetical"]["simulated_shares"] == (2 if minimum_points else 1)
    assert final["tuning"]["parameters"]["min_win_probability"] == 0.9
