"""
Keep explicitly invoked game-point automation bounded even when an order response is unknown.
"""

from __future__ import annotations

from typing import Literal

import pytest
from attrs import evolve
from bouncemarket.exceptions import GameError
from bouncemarket.game import automation
from bouncemarket.game.automation import AutomaticBuyer
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.learning.network import PathClassifier

from tests.support import analytic_round


def test_automatic_buyer_reserves_worst_case_points_and_never_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Enforce closed-market abstention, one attempt per drop, shared point budgets and failure ownership.

    Args:
        monkeypatch (pytest.MonkeyPatch): Fixed probability and an order spy that never contacts the game.

    Returns:
        None: Both successful and unknown orders consume their reserved attempt without a retry.
    """
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    model = PathClassifier(7)
    buyer = AutomaticBuyer(config, model, max_orders=2, max_points=1)
    calls: list[str] = []
    failure = False

    def buy(selected: PlayerConfig, side: Literal["left", "right"]) -> None:
        """
        Record one authorized synthetic attempt and optionally simulate an unknown transport outcome.

        Args:
            selected (PlayerConfig): Expected synthetic existing player configuration.
            side (Literal["left", "right"]): Selected one-share side.

        Returns:
            None: Records the attempt.

        Raises:
            GameError: When the controlled response outcome is unknown.
        """
        assert selected is config
        calls.append(side)
        if failure:
            raise GameError("Order outcome is unknown; check before retrying")

    monkeypatch.setattr(automation, "buy_share", buy)
    monkeypatch.setattr(automation, "predict_probability", lambda classifier, trajectory, frame: 0.9)
    trajectory = analytic_round()
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6))
    buyer.observe(trajectory, 10, evolve(state, betting_open=False))
    assert calls == []
    buyer.observe(trajectory, 10, state)
    buyer.observe(trajectory, 30, state)
    buyer.observe(evolve(trajectory, round_id="another"), 10, state)
    assert calls == ["right"] and buyer.orders == 1
    failure = True
    uncertain = AutomaticBuyer(config, model, max_orders=2, max_points=2)
    with pytest.raises(GameError, match="unknown"):
        uncertain.observe(trajectory, 10, state)
    uncertain.observe(trajectory, 30, state)
    assert calls == ["right", "right"] and uncertain.orders == 1
    with pytest.raises(ValueError, match="Authorize"):
        AutomaticBuyer(config, model, max_orders=0, max_points=1)
