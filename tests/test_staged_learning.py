"""
Verify frozen validation, causal stage scoring and portable default-model loading.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable
from importlib.resources import as_file, files
from pathlib import Path

import pytest
from attrs import evolve
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.datasets import split_rounds
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.training import train_model
from bouncemarket.studies.live import staged
from bouncemarket.studies.live.staged import StageRecorder, run_staged_study
from bouncemarket.studies.live.staged_rendering import progress_curves, render_staged_report
from bouncemarket.trajectories.records import Arrival, Trajectory
from bouncemarket.trajectories.serialization import save_trajectory

from tests.support import analytic_round


def test_fixed_validation_survives_dataset_growth() -> None:
    """
    Keep the exact original validation identity separate as new complete rounds join training.

    Returns:
        None: Checks growing partitions, conflict rejection and explicit empty validation failure.
    """
    rounds = tuple(analytic_round(f"base-{index}", x=30 + 20 * index) for index in range(8))
    for size in (4, 6, 8):
        training, validation = split_rounds(rounds[:size], 7, validation_ids=("base-1",))
        assert tuple(item.round_id for item in validation) == ("base-1",)
        assert len(training) == size - 1
    for selected in ((), ("missing",), ("base-1", "base-1")):
        with pytest.raises(ValueError, match="Fixed validation"):
            split_rounds(rounds, 7, validation_ids=selected)
    with pytest.raises(ValueError, match="separate"):
        split_rounds(rounds, 7, validation_ids=("base-1",), required_training_ids=("base-1",))


def test_last_observed_open_pair_is_committed_before_settlement(tmp_path: Path) -> None:
    """
    Retain the last open causal prediction, ignore a closed quote, and exclude repeated training motion.

    Args:
        tmp_path (Path): Isolated CPU model artifact.

    Returns:
        None: Confirms stream ordering, closed-market exclusion, duplicate prevention and abstention-aware aggregation.
    """
    rounds = tuple(analytic_round(f"base-{index}", x=30 + 20 * index) for index in range(4))
    path = tmp_path / "model.json"
    train_model(rounds, path, epochs=1)
    model, _ = load_model(path)
    complete = evolve(analytic_round("new", x=170), source="live", arrivals=(Arrival(1.0, 10, 0, 11),))
    snapshot = evolve(complete, complete=False, outcome=None, result_added=False, incomplete_reason="Falling")
    stream = io.StringIO()
    recorder = StageRecorder(model, model, stream, frozenset())
    open_state = GameState(True, True, MarketPrices(0.5, 0.5))
    recorder.observe(snapshot, 10, open_state)
    recorder.observe(snapshot, 30, open_state)
    recorder.observe(snapshot, 50, evolve(open_state, betting_open=False))
    recorder.settle(complete)
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [event["event"] for event in events] == ["prediction", "prediction", "settlement"]
    assert events[-1]["forecast"]["frame"] == 30 and events[-1]["eligible"] is True
    with pytest.raises(ValueError, match="one independent"):
        recorder.settle(complete)
    recorder.settle(evolve(complete, round_id="without-open-quote"))
    curves = progress_curves(tuple(recorder.scores))
    assert curves["drop"] == [1.0] and curves["accuracy_gain_pp"] == [0.0] and curves["brier_gain"] == [0.0]


def test_stages_train_only_after_fresh_forecasts_and_keep_all_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exercise two whole capture/score/train boundaries with explicit fitting provenance and no transport or orders.

    Args:
        tmp_path (Path): Isolated initial cohort, candidates, export and retained study evidence.
        monkeypatch (pytest.MonkeyPatch): Deterministic public capture boundary.

    Returns:
        None: Four fresh records are scored once, candidates retain fixed validation, and the exported JSON remains loadable.
    """
    base = tuple(analytic_round(f"base-{index}", x=30 + 20 * index) for index in range(4))
    dataset = tmp_path / "development"
    dataset.mkdir()
    for item in base:
        save_trajectory(item, dataset / f"round-{item.round_id}.json")
    baseline = tmp_path / "baseline.json"
    train_model(base, baseline, epochs=1, validation_ids=("base-1",))
    captured = 0

    def capture(
        config: PlayerConfig,
        output: Path,
        *,
        rounds: int,
        seconds: float,
        on_market: Callable[[Trajectory, int, GameState], None],
        on_round: Callable[[Trajectory], None],
    ) -> int:
        """
        Emit independently complete synthetic live projections through the real callback order.

        Args:
            config (PlayerConfig): Synthetic observer destination, never contacted.
            output (Path): Collector-owned raw round directory.
            rounds (int): Requested bounded complete examples.
            seconds (float): Caller-selected positive connection bound.
            on_market (Callable[[Trajectory, int, GameState], None]): Forecast commitment before settlement.
            on_round (Callable[[Trajectory], None]): Label admission after raw record publication.

        Returns:
            int: Number of complete examples saved.
        """
        nonlocal captured
        assert config.base_url == "https://example.test" and seconds > 0
        output.mkdir()
        for _ in range(rounds):
            captured += 1
            item = evolve(analytic_round(f"fresh-{captured}", x=160 + 20 * captured), source="live", arrivals=(Arrival(1, 10, 0, 11),))
            snapshot = evolve(item, complete=False, outcome=None, result_added=False, incomplete_reason="Falling")
            on_market(snapshot, 10, GameState(True, True, MarketPrices(0.5, 0.5)))
            save_trajectory(item, output / f"round-{item.round_id}.json")
            on_round(item)
        return rounds

    monkeypatch.setattr(staged, "capture_rounds", capture)
    output, exported = tmp_path / "study", tmp_path / "default.json"
    report = run_staged_study(
        PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001"),
        (dataset,),
        baseline,
        output,
        exported,
        target=4,
        stage_size=2,
        epochs=1,
    )
    assert report["complete_drops"] == 4 and report["orders_placed"] == 0
    scores = json.loads((output / "data/progress.json").read_text())["scores"]
    assert [score["drop_number"] for score in scores] == [1, 2, 3, 4]
    candidates = sorted((output / "data/checkpoints").glob("candidate-*.json"))
    assert len(candidates) == 2
    for index, candidate in enumerate(candidates, start=1):
        metadata = json.loads(candidate.read_text())
        assert metadata["test_rounds"] == ["base-1"] and metadata["fixed_validation_partition"] is True
        assert {f"fresh-{number}" for number in range(1, 2 * index + 1)} <= set(metadata["training_rounds"])
    assert load_model(exported)[0].training_fingerprint_contract == "canonical-numeric-motion-v1"
    assert (output / "accuracy.png").is_file() and (output / "brier.png").is_file()
    original = (output / "data/progress.json").read_bytes()
    replayed = tmp_path / "replayed"
    receipt = render_staged_report(output / "data/progress.json", replayed)
    assert receipt["input_sha256"] == hashlib.sha256(original).hexdigest()
    assert (output / "data/progress.json").read_bytes() == original
    assert (replayed / "data/staged-plot-index.json").is_file()
    assert {path.name for path in replayed.glob("*.png")} == {
        "stage-001-accuracy.png",
        "stage-001-brier.png",
        "stage-002-accuracy.png",
        "stage-002-brier.png",
        "accuracy.png",
        "brier.png",
    }
    assert (replayed / "accuracy.png").read_bytes() == (replayed / "stage-002-accuracy.png").read_bytes()
    invalid = json.loads(original)
    invalid["stages"][0]["complete_drops"] = 0
    malformed = tmp_path / "malformed.json"
    malformed.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="increasing boundaries"):
        render_staged_report(malformed, tmp_path / "must-not-exist")
    assert not (tmp_path / "must-not-exist").exists()


def test_packaged_default_is_the_explicit_portable_model() -> None:
    """
    Load the shipped JSON through both default and explicit resource paths without executable serialization.

    Returns:
        None: Default weights, exclusions and predictions equal the exact packaged artifact.
    """
    default, ids = load_model()
    with as_file(files("bouncemarket").joinpath("assets/default-model.json")) as path:
        explicit, explicit_ids = load_model(path)
    example = analytic_round()
    assert ids == explicit_ids
    assert predict_probability(default, example, 10) == predict_probability(explicit, example, 10)
