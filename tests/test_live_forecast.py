"""
Verify live inference cutoffs and cooperative cleanup without a player connection.
"""

from __future__ import annotations

import json
import signal
from collections.abc import Generator
from pathlib import Path

import bouncemarket.game.board as board_module
import bouncemarket.game.client as game_module
import cattrs
import pytest
from bouncemarket import env
from bouncemarket.cli.app import main
from bouncemarket.cli.lifecycle import cancellation_scope
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.learning.training import train_model
from bouncemarket.physics.calibration.fitting import calibrate

from tests.support import analytic_round


def test_live_forecasts_ignore_buffered_future(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Keep physical and learned live forecasts independent of future buffered coordinates.

    Args:
        tmp_path (Path): Isolated physical and learned model artifacts.
        monkeypatch (pytest.MonkeyPatch): Scoped player configuration, board, and public stream.
        capsys (pytest.CaptureFixture[str]): Captured public JSON Lines.

    Returns:
        None: Forecasts from identical visible prefixes remain equal after future coordinates change.
    """
    example = analytic_round()
    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps({"calibration": cattrs.unstructure(calibrate((example,)))}), encoding="utf-8")
    model = tmp_path / "model.json"
    train_model(tuple(analytic_round(f"synthetic-{index}", x=30 + index * 30, vx=0) for index in range(4)), model, epochs=2)
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", "00000000-0000-4000-8000-000000000001")
    monkeypatch.setattr(board_module, "fetch_board", lambda base_url: example.board)
    forecasts = []
    for future_offset in (0.0, 90.0):

        def watch(
            config: PlayerConfig, *, events: int = 10, seconds: float = 30.0, buffer_offset: float = future_offset
        ) -> Generator[GameState]:
            """
            Supply a public prefix plus deliberately alterable future buffering.

            Args:
                config (PlayerConfig): Synthetic player configuration.
                events (int): Explicit public event budget.
                seconds (float): Explicit stream time budget.
                buffer_offset (float): Perturbation bound to this synthetic feed instance.

            Yields:
                GameState: Synthetic countdown and buffered drop updates.
            """
            prices = MarketPrices(0.5, 0.5)
            positions = tuple((sample.x + (buffer_offset if sample.frame > 10 else 0), sample.y) for sample in example.samples)
            yield GameState(False, True, prices)
            yield GameState(True, True, prices, frame=0, first_position=0, positions=positions[:20])
            yield GameState(True, True, prices, frame=10, first_position=20, positions=positions[20:30])

        monkeypatch.setattr(game_module, "watch_game", watch)
        assert (
            main(
                [
                    "watch",
                    "--base-url",
                    "https://game.example",
                    "--parameters",
                    str(fit),
                    "--model",
                    str(model),
                    "--horizon",
                    "100",
                ]
            )
            == 0
        )
        rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        forecasts.append(rows[-1]["forecast"])
    assert forecasts[0] == forecasts[1]
    assert forecasts[0]["observed_until_frame"] == 10
    assert forecasts[0]["landing_side"] == "left"


def test_repeated_cancellation_preserves_cleanup() -> None:
    """
    Admit cancellation once and restore preexisting signal ownership after cleanup.

    Returns:
        None: Registered termination handlers are exercised directly without sending process-killing signals.
    """
    previous = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    with cancellation_scope():
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler) and handler is not previous[signal.SIGTERM]
        with pytest.raises(KeyboardInterrupt):
            handler(signal.SIGTERM, None)
        handler(signal.SIGINT, None)
    assert {number: signal.getsignal(number) for number in previous} == previous
