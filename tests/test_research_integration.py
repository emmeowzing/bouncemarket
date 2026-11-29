"""
Exercise historical batches, configurable samples, and online NN callbacks through the public CLI.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from attrs import evolve
from bouncemarket import env
from bouncemarket.cli.app import main
from bouncemarket.game import capture as collection
from bouncemarket.game import replays
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.learning.datasets import dataset_rounds
from bouncemarket.trajectories.records import Arrival, Sample, Trajectory
from bouncemarket.trajectories.serialization import save_trajectory

from tests.support import analytic_round


def test_public_history_and_online_cli_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Import a resumable public batch, compare samples, and commit forecasts before synthetic live settlement.

    Args:
        tmp_path (Path): Isolated datasets and study artifacts.
        monkeypatch (pytest.MonkeyPatch): Synthetic network boundaries and runtime player credential.

    Returns:
        None: Import deduplication, repeatable CLI options, and online report ownership are asserted.
    """
    requested: list[str] = []

    def fetch(base_url: str, share_id: str, *, client: httpx.Client | None = None) -> Trajectory:
        """
        Return an independent historical fixture through the observed adapter contract.

        Args:
            base_url (str): Explicit synthetic origin.
            share_id (str): Known synthetic public share identifier.
            client (httpx.Client | None): Optional caller-owned transport, unused by this fixture.

        Returns:
            Trajectory: Complete historical example with distinct motion.
        """
        requested.append(share_id)
        return evolve(analytic_round(f"replay-{share_id}", x=25 + int(share_id[-1]) * 20), source="historical")

    monkeypatch.setattr(replays, "fetch_replay", fetch)
    identifiers = [f"synthetic-{index}" for index in range(4)]
    manifest = tmp_path / "shares.json"
    manifest.write_text(json.dumps(identifiers))
    history = tmp_path / "history"
    imports = ["import-history", "--base-url", "https://game.example", "--manifest", str(manifest), "--output", str(history)]
    assert main(imports) == 0
    assert main(imports + ["--resume"]) == 0
    assert requested == identifiers

    # Exercise equivalent stored samples without making another endpoint request.
    comparison = tmp_path / "comparison"
    assert main(["compare", "--dataset", str(history), "--sample-size", "1", "--sample-size", "4", "--output", str(comparison)]) == 0
    model = tmp_path / "model.json"
    assert (
        main(
            [
                "train",
                "--dataset",
                str(history),
                "--features",
                "acceleration",
                "--derivative-window",
                "9",
                "--epochs",
                "2",
                "--output",
                str(model),
            ]
        )
        == 0
    )

    def capture(
        config: PlayerConfig,
        output: Path,
        *,
        rounds: int = 100,
        seconds: float = 3600.0,
        on_prefix: Callable[[Trajectory, int], None] | None = None,
        on_round: Callable[[Trajectory], None] | None = None,
        on_market: Callable[[Trajectory, int, GameState], None] | None = None,
        on_retire: Callable[[str], None] | None = None,
    ) -> int:
        """
        Announce buffered prefixes and save each complete fixture before its settlement callback.

        Args:
            config (PlayerConfig): Runtime synthetic observer.
            output (Path): Collector-owned round directory.
            rounds (int): Requested complete sample size.
            seconds (float): Explicit finite reception budget.
            on_prefix (Callable[[Trajectory, int], None] | None): Current-frame inference observer.
            on_round (Callable[[Trajectory], None] | None): Saved-settlement observer.
            on_market (Callable[[Trajectory, int, GameState], None] | None): Same-prefix public quote observer.
            on_retire (Callable[[str], None] | None): Idempotent completed-round inference release.

        Returns:
            int: Complete fixture count.
        """
        assert on_prefix is not None and on_round is not None
        output.mkdir()
        for index in range(rounds):
            trajectory = evolve(analytic_round(f"live-{index}", x=40 + index * 30), source="live")
            for frame in (2, 15, 30, 45, 60):
                snapshot = evolve(
                    trajectory,
                    complete=False,
                    result_added=False,
                    outcome=None,
                    incomplete_reason="In progress",
                    arrivals=(Arrival(frame / 60, frame, 0, len(trajectory.samples)),),
                )
                if on_market is not None:
                    on_market(snapshot, frame, GameState(True, True, MarketPrices(0.5, 0.5), frame=frame, costs=MarketPrices(0.5, 0.5)))
                on_prefix(snapshot, frame)
            save_trajectory(trajectory, output / f"round-{index}.json")
            on_round(trajectory)
            if on_retire is not None:
                on_retire(trajectory.round_id)
        return rounds

    monkeypatch.setattr(collection, "capture_rounds", capture)
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", "00000000-0000-4000-8000-000000000001")
    online = tmp_path / "online"
    assert (
        main(
            [
                "live-test",
                "--base-url",
                "https://game.example",
                "--model",
                str(model),
                "--rounds",
                "3",
                "--prediction-stride",
                "1",
                "--output",
                str(online),
            ]
        )
        == 0
    )
    report = json.loads((online / "online-evaluation.json").read_text())
    assert report["complete_rounds"] == report["unseen_rounds"] == 3
    assert report["committed_predictions"] == 15
    events = [json.loads(line) for line in (online / "online-predictions.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events[:6]] == ["prediction"] * 5 + ["settlement"]


def test_dataset_count_is_independent_of_byte_budget(tmp_path: Path) -> None:
    """
    Load more than the former fixed drop limit while retaining an explicit source-size guard.

    Args:
        tmp_path (Path): Isolated compact independent record inventory.

    Returns:
        None: 1001 records load and an insufficient explicit byte budget fails.
    """
    compact = evolve(analytic_round(), samples=(Sample(0, 40, 0), Sample(1, 40, 50), Sample(2, 40, 100)))
    for index in range(1001):
        save_trajectory(evolve(compact, round_id=f"synthetic-{index:04d}"), tmp_path / f"round-{index:04d}.json")
    assert len(dataset_rounds(tmp_path)) == 1001
    with pytest.raises(ValueError, match="budget"):
        dataset_rounds(tmp_path, max_bytes=1)
