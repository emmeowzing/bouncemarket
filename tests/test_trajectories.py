"""
Verify frame ownership, round completion, and wire-compatible persisted trajectories.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from bouncemarket.game.board import parse_board
from bouncemarket.game.models import GameState, MarketPrices
from bouncemarket.game.tracking import RoundTracker
from bouncemarket.trajectories.kinematics import ephemerides
from bouncemarket.trajectories.records import Sample, Trajectory, bottom_contact
from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory


def test_internal_board_tuple_projection(board_payload: dict[str, object]) -> None:
    """
    Validate a board inside a trajectory without treating immutable tuple pins as malformed JSON arrays.

    Args:
        board_payload (dict[str, object]): Synthetic public geometry.

    Returns:
        None: The internal-to-wire projection preserves valid nested geometry.
    """
    trajectory = Trajectory(
        "synthetic-example",
        "synthetic",
        parse_board(board_payload),
        (Sample(0, 50, 0),),
        incomplete_reason="Round still in progress",
    )
    assert trajectory.board.pins == ((25.0, 40.0), (75.0, 80.0))


def test_round_requires_launch_bottom_and_result(board_payload: dict[str, object]) -> None:
    """
    Complete a round only after its first drop, bottom evidence, and new market result.

    Args:
        board_payload (dict[str, object]): Synthetic public geometry.

    Returns:
        None: Lifecycle boundaries and reset-independent examples are asserted.
    """
    tracker = RoundTracker(parse_board(board_payload), "synthetic-session")
    prices = MarketPrices(0.5, 0.5)
    assert tracker.push(GameState(False, True, prices), 0.0) is None
    assert tracker.push(GameState(True, True, prices, frame=0, first_position=0, positions=((50, 0), (51, 60), (52, 158))), 1.0) is None
    result = tracker.push(GameState(False, True, prices, last_bucket="right"), 2.0)
    assert result is not None and result.complete
    assert result.start_observed and result.result_added
    assert bottom_contact(result.samples, result.board) == "observed"
    assert tracker.push(GameState(True, True, prices, frame=0, first_position=0, positions=((40, 0),)), 3.0) is None
    partial = tracker.interrupted()
    assert partial is not None and not partial.complete
    assert partial.round_id != result.round_id
    assert partial.samples == (Sample(0, 40, 0),)


def test_settlement_without_bottom_remains_partial(board_payload: dict[str, object]) -> None:
    """
    Refuse to declare completion from a phase change alone.

    Args:
        board_payload (dict[str, object]): Synthetic public geometry.

    Returns:
        None: Missing bottom evidence remains an incomplete example.
    """
    tracker = RoundTracker(parse_board(board_payload), "synthetic-session")
    prices = MarketPrices(0.5, 0.5)
    tracker.push(GameState(False, True, prices), 0)
    tracker.push(GameState(True, True, prices, frame=0, first_position=0, positions=((40, 0), (40, 1))), 1)
    result = tracker.push(GameState(False, True, prices, last_bucket="left"), 2)
    assert result is not None and not result.complete
    assert result.result_added


def test_frame_reset_preserves_interrupted_example(board_payload: dict[str, object]) -> None:
    """
    Preserve an interrupted round when a new ball appears without an observed settlement.

    Args:
        board_payload (dict[str, object]): Synthetic public geometry.

    Returns:
        None: A reset creates a new example and never supplies the missing result.
    """
    tracker = RoundTracker(parse_board(board_payload), "synthetic-session")
    prices = MarketPrices(0.5, 0.5)
    tracker.push(GameState(True, True, prices, frame=10, first_position=10, positions=((50, 20),)), 1)
    partial = tracker.push(GameState(True, True, prices, frame=0, first_position=0, positions=((60, 0),)), 2)
    assert partial is not None and not partial.complete and not partial.result_added
    next_example = tracker.interrupted()
    assert next_example is not None and next_example.round_id != partial.round_id
    assert next_example.samples[0].x == 60


def test_round_storage_and_strict_lifecycle(board_payload: dict[str, object], tmp_path: Path) -> None:
    """
    Round-trip immutable geometry and reject coercible completion evidence.

    Args:
        board_payload (dict[str, object]): Synthetic public geometry.
        tmp_path (Path): Isolated output directory.

    Returns:
        None: Exact replay, exclusive writes, and strict boolean evidence are asserted.
    """
    trajectory = Trajectory(
        "synthetic-example",
        "synthetic",
        parse_board(board_payload),
        (Sample(0, 50, 0), Sample(1, 51, 80), Sample(2, 52, 158)),
        start_observed=True,
        result_added=True,
        outcome="right",
        complete=True,
    )
    path = tmp_path / "round-synthetic-example.json"
    assert len(save_trajectory(trajectory, path)) == 64
    assert load_trajectory(path) == trajectory
    with pytest.raises(FileExistsError):
        save_trajectory(trajectory, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["complete"] = "false"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid stored"):
        load_trajectory(path)


def test_ephemerides_do_not_cross_missing_frames(board_payload: dict[str, object]) -> None:
    """
    Refuse derivatives across missing frames or a round reset.

    Args:
        board_payload (dict[str, object]): Synthetic public geometry.

    Returns:
        None: Missing-frame differentiation is rejected.
    """
    trajectory = Trajectory(
        "synthetic-gap",
        "synthetic",
        parse_board(board_payload),
        (Sample(0, 20, 0), Sample(1, 20, 1), Sample(4, 20, 4)),
        incomplete_reason="Missing frames",
    )
    with pytest.raises(ValueError, match="consecutive"):
        ephemerides(trajectory)


def test_constant_velocity_ephemerides(board_payload: dict[str, object]) -> None:
    """
    Preserve known velocity units on a synthetic uninterrupted path.

    Args:
        board_payload (dict[str, object]): Synthetic public geometry.

    Returns:
        None: Velocity and zero acceleration are checked against independent analytic values.
    """
    trajectory = Trajectory(
        "synthetic-linear",
        "synthetic",
        parse_board(board_payload),
        tuple(Sample(frame, 20 + frame, 2 * frame) for frame in range(10)),
        incomplete_reason="Synthetic prefix",
    )
    motion = ephemerides(trajectory)
    np.testing.assert_allclose(motion[:, 3], 60)
    np.testing.assert_allclose(motion[:, 4], 120)
    np.testing.assert_allclose(motion[:, 5:], 0, atol=1e-8)
