"""
Check installed command behavior and machine-readable output boundaries.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Generator
from pathlib import Path

import bouncemarket.game.board as board_module
import bouncemarket.game.client as game_module
import pytest
from bouncemarket import env
from bouncemarket.cli.app import main
from bouncemarket.game.board import parse_board
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from rich.console import Console


def test_study_json_and_stderr_logs() -> None:
    """
    Keep audit logs separate from the installed command's JSON report.

    Returns:
        None: Exit status, CPU selection, and output streams are asserted.
    """
    result = subprocess.run(
        [str(Path(sys.executable).with_name("bouncemarket")), "study", "--train-samples", "32", "--test-samples", "32", "--epochs", "1"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["device"] == "cpu"
    assert "Starting" in result.stderr
    assert "Completed" in result.stderr


@pytest.mark.parametrize("arguments", [[], ["study", "--threads", "0"], ["study", "--threads", "invalid"]])
def test_usage_errors(arguments: list[str]) -> None:
    """
    Reject missing command selection and malformed thread limits.

    Args:
        arguments (list[str]): Invalid explicit command arguments.

    Returns:
        None: The parser's usage exit status is asserted.
    """
    with pytest.raises(SystemExit) as failure:
        main(arguments)
    assert failure.value.code == 2


def test_invalid_study_config() -> None:
    """
    Return an input failure for invalid workload configuration.

    Returns:
        None: The command reports a bounded input error.
    """
    assert main(["study", "--epochs", "0"]) == 2


def test_help() -> None:
    """
    Expose the offline and read-only workflows in installed help.

    Returns:
        None: Both subcommands are discoverable.
    """
    result = subprocess.run([str(Path(sys.executable).with_name("bouncemarket")), "--help"], capture_output=True, text=True, check=True)
    assert "study" in result.stdout
    assert "board" in result.stdout


@pytest.mark.parametrize("command", ["watch", "buy", "play"])
def test_missing_credential(monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    """
    Refuse player workflows before network access when the credential is missing.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped central environment override.
        command (str): Player command to exercise.

    Returns:
        None: Each workflow reports missing configuration.
    """
    monkeypatch.delitem(env, "BOUNCEMARKET_PLAYER_ID", raising=False)
    arguments = [command, "--base-url", "https://game.example"]
    if command == "buy":
        arguments.append("left")
    assert main(arguments) == 2


def test_board_command(board_payload: dict[str, object], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Exercise board command serialization with an injected synthetic board reader.

    Args:
        board_payload (dict[str, object]): Synthetic geometry fixture.
        monkeypatch (pytest.MonkeyPatch): Scoped reader override.
        capsys (pytest.CaptureFixture[str]): Captured command output.

    Returns:
        None: The board command emits validated JSON.
    """
    monkeypatch.setattr(board_module, "fetch_board", lambda base_url: parse_board(board_payload))
    assert main(["board", "--base-url", "https://game.example"]) == 0
    assert json.loads(capsys.readouterr().out)["width"] == 100


@pytest.mark.parametrize("command", ["watch", "buy", "play"])
def test_player_commands(monkeypatch: pytest.MonkeyPatch, command: str) -> None:
    """
    Exercise every player command using synthetic actions and public state.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped environment, stream, action, and terminal overrides.
        command (str): Player command to dispatch.

    Returns:
        None: Each command completes without contacting the game.
    """
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", "00000000-0000-4000-8000-000000000001")

    def watch(config: PlayerConfig, *, events: int = 10, seconds: float = 30.0) -> Generator[GameState]:
        """
        Supply one synthetic public update.

        Args:
            config (PlayerConfig): Explicit player configuration.
            events (int): Requested event limit.
            seconds (float): Requested time limit.

        Yields:
            GameState: Synthetic market with no private player data.
        """
        yield GameState(False, True, MarketPrices(0.5, 0.5))

    monkeypatch.setattr(game_module, "watch_game", watch)
    monkeypatch.setattr(game_module, "buy_share", lambda config, side: None)
    monkeypatch.setattr(Console, "input", lambda self, prompt: "q")
    arguments = [command, "--base-url", "https://game.example"]
    if command == "buy":
        arguments.append("left")
    assert main(arguments) == 0
