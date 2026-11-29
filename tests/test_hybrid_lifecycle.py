"""
Retire native inference state for abandoned and interrupted drops without fabricating settlement.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pytest
from bouncemarket.game import capture
from bouncemarket.game.board import Board
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.trajectories.serialization import load_trajectory

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.mark.parametrize("exit_mode", ("normal", "interrupt", "disk-error"))
def test_capture_retires_abandoned_and_active_inference_without_settling(
    exit_mode: Literal["normal", "interrupt", "disk-error"], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Release an abandoned predecessor before another drop consumes the bounded inference cache.

    Args:
        exit_mode (Literal["normal", "interrupt", "disk-error"]): Controlled capture termination boundary.
        tmp_path (Path): Isolated raw-record destination.
        monkeypatch (pytest.MonkeyPatch): Local stream/geometry and optional disk-failure injection, without network access.

    Returns:
        None: Every observed cache is retired on reset or exit, including failed record preservation, and no partial settles.
    """
    board = Board(200, 400, 2, 1, 350, (), 0, 5)
    prices = MarketPrices(0.5, 0.5)
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    active: set[str] = set()
    observed: set[str] = set()
    retired: set[str] = set()
    settled: list[Trajectory] = []
    closed: list[bool] = []

    def stream(selected: PlayerConfig, *, events: int, seconds: float) -> Iterator[GameState]:
        """
        Yield repeated observed resets without independent settlement.

        Args:
            selected (PlayerConfig): Synthetic observer configuration.
            events (int): Existing bounded event allowance.
            seconds (float): Existing capture allowance.

        Yields:
            GameState: Idle transition, then ten short drops without a result.

        Raises:
            KeyboardInterrupt: At the explicit active-drop cancellation boundary.
        """
        assert selected is config
        try:
            yield GameState(False, True, prices)
            for index in range(10):
                positions = tuple((50.0 + index, float(frame)) for frame in range(4))
                yield GameState(True, True, prices, frame=2, first_position=0, positions=positions[:3])
                yield GameState(True, True, prices, frame=3, first_position=0, positions=positions)
                if exit_mode == "interrupt":
                    raise KeyboardInterrupt
        finally:
            closed.append(True)

    def observe(trajectory: Trajectory, frame: int) -> None:
        """
        Enforce a single active-round cache, stricter than the live predictor's configured bound.

        Args:
            trajectory (Trajectory): Current incomplete measured prefix.
            frame (int): Announced observed cutoff.

        Returns:
            None: Records ownership and rejects leaked predecessor state.
        """
        observed.add(trajectory.round_id)
        active.add(trajectory.round_id)
        assert len(active) == 1

    def retire(round_id: str) -> None:
        """
        Idempotently release only the named round's inference state.

        Args:
            round_id (str): Closed, abandoned or capture-owned active round.

        Returns:
            None: Removes cache ownership without adding a settlement.
        """
        active.discard(round_id)
        retired.add(round_id)

    def fail_save(trajectory: Trajectory, path: Path) -> str:
        """
        Fail raw publication independently of inference retirement.

        Args:
            trajectory (Trajectory): Pending owned partial record.
            path (Path): Selected exclusive destination.

        Returns:
            str: No successful digest is returned by this failure fixture.

        Raises:
            OSError: Represents an explicit controlled disk failure.
        """
        raise OSError("Synthetic disk failure")

    monkeypatch.setattr(capture, "fetch_board", lambda origin: board)
    monkeypatch.setattr(capture, "watch_game", stream)
    if exit_mode == "disk-error":
        monkeypatch.setattr(capture, "save_trajectory", fail_save)
    if exit_mode == "normal":
        assert capture.capture_rounds(config, tmp_path, rounds=1, on_prefix=observe, on_round=settled.append, on_retire=retire) == 0
    else:
        error = KeyboardInterrupt if exit_mode == "interrupt" else OSError
        with pytest.raises(error):
            capture.capture_rounds(config, tmp_path, rounds=1, on_prefix=observe, on_round=settled.append, on_retire=retire)
    assert observed and observed <= retired and not active and not settled
    assert closed == [True]
    if exit_mode == "normal":
        records = tuple(load_trajectory(path) for path in tmp_path.glob("round-*.json"))
        assert len(records) == 10 and all(not item.complete and item.outcome is None for item in records)
