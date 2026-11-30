"""
Exercise the complete local campaign with deterministic public transport boundaries.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from attrs import evolve
from bouncemarket.game import board as geometry
from bouncemarket.game import capture as collection
from bouncemarket.game import replays
from bouncemarket.game.board import Board
from bouncemarket.game.models import PlayerConfig
from bouncemarket.studies.refresh import RefreshConfig, run_refresh
from bouncemarket.trajectories.records import Arrival, Trajectory
from bouncemarket.trajectories.serialization import save_trajectory

from tests.support import canonical_round


def test_refresh_freezes_real_models_before_one_shared_live_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Run real fitting, inference, reporting and rendering with synthetic network-boundary evidence.

    Args:
        tmp_path (Path): Isolated development collection and campaign artifacts.
        monkeypatch (pytest.MonkeyPatch): Deterministic public board, replay and stream adapters.

    Returns:
        None: Historical training, independent live commitment, every study family and artifact provenance are verified.
    """
    output = tmp_path / "campaign"
    development = tmp_path / "development"
    development.mkdir()
    for index in range(4):
        trajectory = evolve(canonical_round(f"live-development-{index}", start=81 + index * 40), source="live")
        save_trajectory(trajectory, development / f"round-{index}.json")

    def board(base_url: str, *, client: httpx.Client | None = None) -> Board:
        """
        Supply known geometry without contacting a live service.

        Args:
            base_url (str): Explicit synthetic game origin.
            client (httpx.Client | None): Unused transport injection.

        Returns:
            Board: Independent analytic fixture geometry.
        """
        return canonical_round().board

    def history(base_url: str, share_id: str, *, client: httpx.Client | None = None) -> Trajectory:
        """
        Re-fetch the explicitly selected synthetic historical segment.

        Args:
            base_url (str): Explicit synthetic game origin.
            share_id (str): Selected fixture replay identity.
            client (httpx.Client | None): Unused transport injection.

        Returns:
            Trajectory: Complete historical motion distinct from development and live test data.
        """
        assert share_id == "test-segment"
        return evolve(canonical_round("replay-test-segment", start=195), source="historical")

    def capture(
        config: PlayerConfig,
        destination: Path,
        *,
        rounds: int = 100,
        seconds: float = 3600.0,
        on_prefix: Callable[[Trajectory, int], None] | None = None,
        on_round: Callable[[Trajectory], None] | None = None,
    ) -> int:
        """
        Announce later independent drops after verifying fixed-model publication.

        Args:
            config (PlayerConfig): In-memory synthetic observer.
            destination (Path): Collector-owned round directory.
            rounds (int): Required independent test sample size.
            seconds (float): Explicit collection budget.
            on_prefix (Callable[[Trajectory, int], None] | None): Shared current-prefix callback.
            on_round (Callable[[Trajectory], None] | None): Saved-settlement callback.

        Returns:
            int: Complete later test records collected.
        """
        assert on_prefix is not None and on_round is not None
        assert (output / "forecast-methods.json").exists()
        for path in (output / "models").glob("model-*.json"):
            model = json.loads(path.read_text())
            assert "replay-test-segment" in model["training_rounds"]
            assert not any(key.startswith("live-test-") for key in model["training_rounds"])
        destination.mkdir()
        for index in range(rounds):
            trajectory = evolve(canonical_round(f"live-test-{index}", start=280 + index * 10), source="live")
            for frame in (2, 15, 30):
                snapshot = evolve(
                    trajectory,
                    complete=False,
                    result_added=False,
                    outcome=None,
                    incomplete_reason="In progress",
                    arrivals=(Arrival(frame / 60, frame, 0, len(trajectory.samples)),),
                )
                on_prefix(snapshot, frame)
            save_trajectory(trajectory, destination / f"round-{index}.json")
            on_round(trajectory)
        return rounds

    monkeypatch.setattr(geometry, "fetch_board", board)
    monkeypatch.setattr(replays, "fetch_replay", history)
    monkeypatch.setattr(collection, "capture_rounds", capture)
    config = PlayerConfig("https://game.example", "00000000-0000-4000-8000-000000000001")
    report = run_refresh(config, RefreshConfig(output, ("test-segment",), 4, 2, epochs=1, stride=1, development_dataset=development))
    assert report["target_reached"] and report["later_live_test_rounds"] == 2
    assert report["historical_training_rounds"] == ("replay-test-segment",)
    assert (output / "motion" / "replay-test-segment" / "velocity.png").exists()
    assert (output / "synthetic-features" / "feature-comparison.png").exists()
    assert (output / "brier-replay" / "brier-time.csv").exists()
    online = json.loads((output / "live" / "live-comparison.json").read_text())
    assert len(online["methods"]) == 8
    assert {method["unseen_rounds"] for method in online["methods"]} == {2}
    training_ids = report["training_rounds"]
    assert isinstance(training_ids, list)
    assert not any("synthetic-" in key for key in training_ids)
    events = [json.loads(line) for line in (output / "live" / "online-predictions.jsonl").read_text().splitlines()]
    assert all(event["event"] != "settlement" for event in events[:24])
    with pytest.raises(ValueError, match="new refresh"):
        RefreshConfig(output, ("test-segment",))

    # A presentation refresh reuses saved scores and weights, with no new history or stream callbacks.
    from bouncemarket.visualization.saved import render_saved_studies

    restored = tmp_path / "restored"
    render_saved_studies(output, (development, output / "history", output / "live/rounds"), restored)
    assert (restored / "historical/trajectory.png").exists()
    assert (restored / "historical/data/study.json").exists()
    assert (restored / "features/position-accuracy-depth.png").exists()
    assert not list(restored.glob("*.png"))
