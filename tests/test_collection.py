"""
Verify historical import, complete-drop capture, and interrupted publication boundaries.
"""

from __future__ import annotations

import json
from collections.abc import Generator
from http import HTTPStatus
from pathlib import Path

import bouncemarket.game.capture as collection
import cattrs
import httpx
import pytest
from bouncemarket.game.board import Board, parse_board
from bouncemarket.game.capture import capture_rounds
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.game.replays import fetch_replay
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory

_CONFIG = PlayerConfig("https://game.example", "00000000-0000-4000-8000-000000000001")


def test_public_replay_discards_player_data(board_payload: dict[str, object]) -> None:
    """
    Import historical motion and settlement while excluding names and trade records.

    Args:
        board_payload (dict[str, object]): Synthetic public board response.

    Returns:
        None: Three read-only requests produce a complete sanitized example.
    """
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Serve the observed public replay protocol with synthetic private metadata.

        Args:
            request (httpx.Request): Read-only import request.

        Returns:
            httpx.Response: Synthetic board, page record, or replay path.
        """
        requests.append(request)
        if request.url.path == "/board":
            return httpx.Response(HTTPStatus.OK, json=board_payload)
        if request.url.path.endswith("/replay"):
            return httpx.Response(HTTPStatus.OK, json={"path": [[50, 0], [51, 80], [52, 158]]})
        metadata = {"outcome": "right", "frames": 3, "username": "synthetic-private-name", "trades": ["synthetic-private-trade"]}
        return httpx.Response(HTTPStatus.OK, text=f'<script type="application/json" id="record">{json.dumps(metadata)}</script>')

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = fetch_replay("https://game.example", "synthetic-public", client=client)
        assert not client.is_closed
    assert result.complete and result.result_added
    assert len(requests) == 3 and all(request.method == "GET" for request in requests)
    assert "synthetic-private" not in json.dumps(cattrs.unstructure(result))
    assert all("player" not in request.url.params for request in requests)


@pytest.mark.parametrize("defect", ["bad-path", "wrong-count", "missing-result"])
def test_invalid_historical_evidence(board_payload: dict[str, object], defect: str) -> None:
    """
    Reject malformed paths and absent or contradictory settlement evidence.

    Args:
        board_payload (dict[str, object]): Synthetic board response.
        defect (str): Historical contract violation to introduce.

    Returns:
        None: Invalid history never becomes a complete training example.
    """

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Supply one deliberately invalid historical contract.

        Args:
            request (httpx.Request): Synthetic public request.

        Returns:
            httpx.Response: Board, invalid path, or invalid metadata.
        """
        if request.url.path == "/board":
            return httpx.Response(HTTPStatus.OK, json=board_payload)
        if request.url.path.endswith("/replay"):
            path = [[50, 0], [51, 80], [52, 158]] if defect != "bad-path" else [["synthetic-secret", 0]]
            return httpx.Response(HTTPStatus.OK, json={"path": path})
        metadata: dict[str, object] = {"outcome": "right", "frames": 3}
        if defect == "wrong-count":
            metadata["frames"] = 9
        if defect == "missing-result":
            del metadata["outcome"]
        return httpx.Response(HTTPStatus.OK, text=f'<script id="record">{json.dumps(metadata)}</script>')

    with httpx.Client(transport=httpx.MockTransport(respond)) as client, pytest.raises(ValueError) as failure:
        fetch_replay("https://game.example", "synthetic-public", client=client)
    assert "synthetic-secret" not in str(failure.value)


def install_capture(monkeypatch: pytest.MonkeyPatch, board: Board, *, interrupted: bool = False) -> list[bool]:
    """
    Install a finite two-round public feed without network or real player actions.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped stream and board reader overrides.
        board (Board): Known synthetic geometry.
        interrupted (bool): Raise cancellation during the first drop when true.

    Returns:
        list[bool]: A tracker whose appended value proves stream cleanup.
    """
    closed: list[bool] = []
    prices = MarketPrices(0.5, 0.5)

    def watch(config: PlayerConfig, *, events: int = 10, seconds: float = 30.0) -> Generator[GameState]:
        """
        Yield independently settled synthetic examples with the same outcome.

        Args:
            config (PlayerConfig): Existing synthetic player configuration.
            events (int): Explicit event budget.
            seconds (float): Explicit time budget.

        Yields:
            GameState: Idle, drop, and new settlement phases.

        Raises:
            KeyboardInterrupt: When exercising active-drop cancellation.
        """
        try:
            yield GameState(False, True, prices)
            for _ in range(2):
                yield GameState(True, True, prices, frame=0, first_position=0, positions=((50, 0), (51, 80), (52, 158)))
                if interrupted:
                    raise KeyboardInterrupt
                yield GameState(False, True, prices, last_bucket="right")
        finally:
            closed.append(True)

    monkeypatch.setattr(collection, "fetch_board", lambda base_url: board)
    monkeypatch.setattr(collection, "watch_game", watch)
    return closed


def test_complete_round_capture(board_payload: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Count each launch-to-new-result example even when consecutive market results match.

    Args:
        board_payload (dict[str, object]): Synthetic board geometry.
        tmp_path (Path): Isolated capture directory.
        monkeypatch (pytest.MonkeyPatch): Scoped public feed overrides.

    Returns:
        None: Exact round count, separate identities, complete data, and stream closure are asserted.
    """
    closed = install_capture(monkeypatch, parse_board(board_payload))
    assert capture_rounds(_CONFIG, tmp_path, rounds=2) == 2
    records = [load_trajectory(path) for path in tmp_path.glob("round-*.json")]
    assert len(records) == 2 and len({record.round_id for record in records}) == 2
    assert all(record.complete and record.outcome == "right" for record in records)
    assert closed == [True]


def test_interrupted_capture_keeps_partial(board_payload: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Retain active motion without inventing a settlement after cancellation.

    Args:
        board_payload (dict[str, object]): Synthetic board geometry.
        tmp_path (Path): Isolated capture directory.
        monkeypatch (pytest.MonkeyPatch): Scoped interrupted feed.

    Returns:
        None: The partial example remains readable and carries no new market result.
    """
    closed = install_capture(monkeypatch, parse_board(board_payload), interrupted=True)
    results: list[Trajectory] = []
    with pytest.raises(KeyboardInterrupt):
        capture_rounds(_CONFIG, tmp_path, rounds=2, on_result=results.append)
    records = [load_trajectory(path) for path in tmp_path.glob("round-*.json")]
    assert len(records) == 1 and not records[0].complete and not records[0].result_added
    assert closed == [True]
    assert not results


def test_signal_between_settlement_and_publication(
    board_payload: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Preserve a settled example when the first write is interrupted.

    Args:
        board_payload (dict[str, object]): Synthetic board geometry.
        tmp_path (Path): Isolated capture directory.
        monkeypatch (pytest.MonkeyPatch): Scoped first-write cancellation.

    Returns:
        None: Cleanup publishes the pending complete example exactly once.
    """
    install_capture(monkeypatch, parse_board(board_payload))
    attempts: list[bool] = []

    def save(trajectory: Trajectory, path: Path) -> str:
        """
        Interrupt the first write and permit the owned cleanup retry.

        Args:
            trajectory (Trajectory): Pending settled example.
            path (Path): Exclusive output destination.

        Returns:
            str: Successful final content digest.

        Raises:
            KeyboardInterrupt: Before the first publication.
        """
        if not attempts:
            attempts.append(True)
            raise KeyboardInterrupt
        return save_trajectory(trajectory, path)

    monkeypatch.setattr(collection, "save_trajectory", save)
    results: list[Trajectory] = []
    with pytest.raises(KeyboardInterrupt):
        capture_rounds(_CONFIG, tmp_path, rounds=2, on_result=results.append)
    records = [load_trajectory(path) for path in tmp_path.glob("round-*.json")]
    assert len(records) == 1 and records[0].complete
    assert results == records


def test_mid_drop_capture_reports_a_new_result_without_complete_motion(
    board_payload: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Deliver observed settlement even when the missing launch prevents a complete research example.

    Args:
        board_payload (dict[str, object]): Synthetic board geometry.
        tmp_path (Path): Isolated capture directory.
        monkeypatch (pytest.MonkeyPatch): Public feed beginning during an active drop.

    Returns:
        None: Bet-result evidence is available while complete-round scoring remains unavailable.
    """
    prices = MarketPrices(0.5, 0.5)
    states = (
        GameState(True, True, prices, frame=0, first_position=0, positions=((50, 0), (51, 80), (52, 158))),
        GameState(False, True, prices, last_bucket="right"),
    )
    monkeypatch.setattr(collection, "fetch_board", lambda base_url: parse_board(board_payload))
    monkeypatch.setattr(collection, "watch_game", lambda config, **kwargs: (state for state in states))
    results: list[Trajectory] = []
    complete: list[Trajectory] = []
    assert capture_rounds(_CONFIG, tmp_path, rounds=1, on_result=results.append, on_round=complete.append) == 0
    assert len(results) == 1 and not complete and not results[0].complete
    assert results[0].result_added and results[0].outcome == "right"
    assert [load_trajectory(path) for path in tmp_path.glob("round-*.json")] == results
