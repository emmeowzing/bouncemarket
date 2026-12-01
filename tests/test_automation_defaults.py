"""
Verify bounded auto-bet onboarding and credential precedence without any live player action.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path

import pytest
from bouncemarket import env
from bouncemarket.cli import configuration
from bouncemarket.cli.app import main
from bouncemarket.cli.commands import automation
from bouncemarket.cli.parser import build_parser
from bouncemarket.exceptions import GameError
from bouncemarket.game import capture, player_key
from bouncemarket.game.models import PlayerConfig


def test_live_defaults_are_bounded_and_historical_filter_defaults_remain_independent() -> None:
    """
    Give explicit automation finite run limits while preserving current and offline research's starting controls.

    Returns:
        None: The live command needs no numerical arguments and every live setting remains explicitly overridable.
    """
    parser = build_parser()
    selected = parser.parse_args(["auto-bet"])
    assert selected.max_shares == selected.max_points == 60
    assert selected.rounds == 20 and selected.seconds is None
    assert selected.shares_per_round == 1 and selected.bet_interval == 0
    assert selected.min_win_probability == 0 and selected.min_edge == 0.05 and selected.max_share_price == 1
    assert selected.min_bet_points == selected.min_points_per_round == 0
    assert selected.output is None and not selected.time_bets and not selected.live_learn
    overridden = parser.parse_args(["auto-bet", "--max-shares", "4", "--max-points", "5", "--min-edge", "0.2", "--rounds", "2"])
    assert overridden.max_shares == 4 and overridden.max_points == 5 and overridden.min_edge == 0.2 and overridden.rounds == 2
    offline = argparse.ArgumentParser()
    automation.configure_policy_filters(offline)
    historical = offline.parse_args([])
    assert historical.min_win_probability == 0 and historical.max_share_price == 1
    assert historical.bet_interval == 0 and historical.min_edge == 0.05


@pytest.mark.parametrize("explicit,configured", [(None, None), (None, "configured.gpg"), ("explicit.gpg", "configured.gpg")])
def test_default_key_follows_explicit_and_environment_configuration(
    monkeypatch: pytest.MonkeyPatch, explicit: str | None, configured: str | None
) -> None:
    """
    Keep one credential owner and preserve established explicit, environment and local fallback precedence.

    Args:
        monkeypatch (pytest.MonkeyPatch): Central environment snapshot and encrypted-reader boundary.
        explicit (str | None): Optional operator-selected encrypted key.
        configured (str | None): Optional established environment key path.

    Returns:
        None: The fallback is used only after explicit and environment inputs, and a browser credential still wins.
    """
    monkeypatch.delitem(env, "BOUNCEMARKET_PLAYER_ID", raising=False)
    monkeypatch.delitem(env, "BOUNCEMARKET_PLAYER_KEY", raising=False)
    if configured is not None:
        monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_KEY", configured)
    expected = Path(explicit or configured or ".config/local/observer.gpg")
    loaded = []

    def load(path: Path, origin: str) -> PlayerConfig:
        """
        Replace only encrypted credential retrieval with a synthetic configuration.

        Args:
            path (Path): Selected recovery path, without reading any secret.
            origin (str): Synthetic game origin, never contacted.

        Returns:
            PlayerConfig: Validated synthetic observer.
        """
        loaded.append(path)
        assert path == expected
        return PlayerConfig(origin, "00000000-0000-4000-8000-000000000001")

    monkeypatch.setattr(player_key, "load_player_key", load)
    arguments = argparse.Namespace(
        base_url="https://example.test",
        player_key=Path(explicit) if explicit else None,
        default_player_key=Path(".config/local/observer.gpg"),
    )
    assert configuration.player_config(arguments).base_url == "https://example.test" and loaded == [expected]
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", "00000000-0000-4000-8000-000000000002")
    assert configuration.player_config(arguments).player_id.endswith("0002") and loaded == [expected]


def test_default_run_owns_a_unique_private_output_and_never_requires_live_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Run the real selected model with only collection replaced, proving default paths and finite limits reach their owner.

    Args:
        tmp_path (Path): Empty checkout-shaped runtime directory.
        monkeypatch (pytest.MonkeyPatch): Synthetic account resolution and no-network collection boundary.

    Returns:
        None: Two dry-run invocations use distinct private event sinks and the advertised complete-round and optional time controls.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        configuration, "player_config", lambda arguments: PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    )
    outputs: list[Path] = []

    def collect(config: PlayerConfig, output: Path, **callbacks: Callable[..., object] | int | float | bool) -> int:
        """
        Observe actual startup ownership and stop without network, orders, or artificial market events.

        Args:
            config (PlayerConfig): Synthetic numerical observer.
            output (Path): Resolved session destination.
            **callbacks (Callable[..., object] | int | float | bool): Actual bounded collector controls and handlers.

        Returns:
            int: Zero observed complete captures.
        """
        assert config.base_url == "https://example.test"
        assert callbacks["rounds"] == 20 and callbacks["seconds"] is None
        assert output.parent == Path("build") and output.name.startswith("live-bet-")
        assert output.stat().st_mode & 0o077 == 0
        assert (output / "automation-events.jsonl").stat().st_mode & 0o077 == 0
        outputs.append(output)
        return 0

    monkeypatch.setattr(capture, "capture_rounds", collect)
    root = logging.getLogger()
    with monkeypatch.context() as scope:
        scope.setattr(root, "handlers", [])
        scope.setattr(root, "level", root.level)
        try:
            assert main(["auto-bet", "--dry-run"]) == 0
            assert main(["auto-bet", "--dry-run"]) == 0
        finally:
            for handler in root.handlers:
                handler.close()
    assert len(outputs) == len(set(outputs)) == 2


def test_empty_environment_key_does_not_select_the_local_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve an explicit missing-credential failure when a local default would otherwise be available.

    Args:
        monkeypatch (pytest.MonkeyPatch): Shared process input snapshot with an intentionally empty key setting.

    Returns:
        None: The empty environment value is rejected before any encrypted file or account access.
    """
    monkeypatch.delitem(env, "BOUNCEMARKET_PLAYER_ID", raising=False)
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_KEY", "")
    arguments = argparse.Namespace(base_url="https://example.test", player_key=None, default_player_key=Path("unused.gpg"))
    with pytest.raises(GameError, match="BOUNCEMARKET_PLAYER_KEY is explicitly empty"):
        configuration.player_config(arguments)
