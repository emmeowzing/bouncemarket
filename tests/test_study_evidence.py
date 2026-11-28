"""
Verify distribution statistics, matched model studies, and pre-settlement live prediction evidence.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from attrs import evolve
from bouncemarket.cli.app import main
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.datasets import combine_datasets
from bouncemarket.learning.evaluation import evaluate_model
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.training import train_model
from bouncemarket.studies.distributions.metrics import summarize_round
from bouncemarket.studies.distributions.rendering import compare_runs
from bouncemarket.studies.live.recording import LiveRecorder
from bouncemarket.studies.models.comparison import render_feature_study
from bouncemarket.studies.models.metrics import depth_scores, probability_trace
from bouncemarket.trajectories.records import Arrival
from bouncemarket.trajectories.serialization import save_trajectory

from tests.support import analytic_round


def test_distribution_means_and_selected_sample_sizes(tmp_path: Path) -> None:
    """
    Compare known analytic speed and landing distributions at independent sample sizes.

    Args:
        tmp_path (Path): Isolated comparison output.

    Returns:
        None: Analytic extrema, per-size counts, means, and all figure receipts are asserted.
    """
    rounds = tuple(analytic_round(f"synthetic-{index}", x=30 + index * 30) for index in range(3))
    first = summarize_round(rounds[0])
    assert first.bounces == 0
    assert first.minimum_speed == pytest.approx(10)
    assert first.maximum_speed == pytest.approx(np.hypot(10, 200))
    assert first.maximum_acceleration == pytest.approx(200)
    report = compare_runs((("First run", rounds), ("Second run", rounds[::-1])), tmp_path / "comparison", sample_sizes=(1, 3))
    saved = json.loads((tmp_path / "comparison/distributions.json").read_text(encoding="utf-8"))
    assert len(saved["comparisons"]) == 2
    assert [run["sample_size"] for run in saved["comparisons"][0]["runs"]] == [1, 1]
    assert saved["comparisons"][1]["runs"][0]["means"]["landing_fraction"] == pytest.approx((40 + 70 + 100) / 3 / 200)
    assert len(saved["artifacts"]) == 2
    assert report["artifacts"] == saved["artifacts"]
    with pytest.raises(ValueError, match="available"):
        compare_runs((("First run", rounds),), tmp_path / "too-large", sample_sizes=(4,))


def test_mixed_sources_deduplicate_motion_and_block_renamed_training_leak(tmp_path: Path) -> None:
    """
    Keep a replayed copy of a live round from becoming independent test evidence.

    Args:
        tmp_path (Path): Isolated source datasets and safe model artifact.

    Returns:
        None: Mixed-source loading preserves unique motion and excludes renamed training copies.
    """
    live = tmp_path / "live"
    history = tmp_path / "history"
    live.mkdir()
    history.mkdir()
    rounds = tuple(analytic_round(f"synthetic-{index}", x=25 + index * 20) for index in range(8))
    for index, trajectory in enumerate(rounds):
        save_trajectory(trajectory, live / f"round-{index}.json")
    duplicate = evolve(rounds[0], round_id="historical-alias", source="historical")
    save_trajectory(duplicate, history / "round-copy.json")
    assert combine_datasets((live, history)) == rounds
    model_path = tmp_path / "model.json"
    train_model(rounds, model_path, epochs=2, specification=FeatureSpec("acceleration", 9))
    model, training_ids = load_model(model_path)
    trained = next(trajectory for trajectory in rounds if trajectory.round_id in training_ids)
    renamed = evolve(trained, round_id="renamed-copy", source="historical")
    with pytest.raises(ValueError, match="excluded"):
        evaluate_model(model, (renamed,), training_ids)


def test_nn_trace_and_matched_feature_comparison(tmp_path: Path) -> None:
    """
    Produce probability and depth evidence with controlled partitions across derivative choices.

    Args:
        tmp_path (Path): Isolated model and study output.

    Returns:
        None: Probability bounds, independent depth counts, display precision, and partition identity are checked.
    """
    rounds = tuple(analytic_round(f"synthetic-{index}", x=25 + index * 20) for index in range(8))
    model_path = tmp_path / "model.json"
    train_model(rounds, model_path, epochs=2)
    model, training_ids = load_model(model_path)
    points = probability_trace(model, rounds[0], every=7)
    assert points[-1].frame == 60
    assert all(0 <= point.probability_right <= 1 for point in points)
    assert all(score.rounds == 8 for score in depth_scores(model, rounds))
    study = tmp_path / "nn"
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for index, trajectory in enumerate(rounds):
        save_trajectory(trajectory, dataset / f"round-{index}.json")
    assert (
        main(
            [
                "model-study",
                "--dataset",
                str(dataset),
                "--model",
                str(model_path),
                "--output",
                str(study),
                "--examples",
                "1",
                "--every",
                "7",
            ]
        )
        == 0
    )
    saved = json.loads((study / "model-study.json").read_text(encoding="utf-8"))
    assert set(saved["groups"]) == {"synthetic / training", "synthetic / unseen"}
    for path in study.glob("confidence-*.csv"):
        assert all(len(line.split(",")[-1].split(".")[-1]) == 2 for line in path.read_text().splitlines()[1:])
    features = tmp_path / "features"
    assert main(["feature-study", "--dataset", str(dataset), "--output", str(features), "--windows", "3", "9", "--epochs", "2"]) == 0
    comparisons = json.loads((features / "feature-study.json").read_text(encoding="utf-8"))
    assert len(comparisons["comparisons"]) == 5
    memberships = [json.loads(path.read_text())["training_rounds"] for path in features.glob("model-*.json")]
    assert all(membership == memberships[0] for membership in memberships)
    inputs = [comparison["training_input_sha256"] for comparison in comparisons["comparisons"]]
    evaluations = [comparison["evaluation_input_sha256"] for comparison in comparisons["comparisons"]]
    assert len(set(inputs)) == len(set(evaluations)) == 1


def test_methods_reuse_one_external_capture(tmp_path: Path) -> None:
    """
    Evaluate every feature method against identical external drops and reject development overlap.

    Args:
        tmp_path (Path): Isolated controlled-comparison artifacts.

    Returns:
        None: All methods share test records, labels, prefix cutoffs, and input fingerprints.
    """
    development = tuple(analytic_round(f"development-{index}", x=25 + index * 20) for index in range(8))
    captured = tuple(evolve(analytic_round(f"captured-{index}", x=35 + index * 40), source="live") for index in range(3))
    output = tmp_path / "external"
    render_feature_study(development, output, windows=(3,), epochs=1, evaluation_rounds=captured)
    saved = json.loads((output / "feature-study.json").read_text())
    assert saved["evaluation_mode"] == "external held-out data"
    assert len({item["evaluation_input_sha256"] for item in saved["comparisons"]}) == 1
    schedules = []
    for comparison in saved["comparisons"]:
        evaluation = comparison["evaluation"]
        assert evaluation["round_ids"] == [item.round_id for item in captured]
        assert evaluation["source_counts"]["live"] == 3
        schedules.append([[point["frame"] for point in item["prefixes"]] for item in evaluation["play_by_play"]])
    assert all(schedule == schedules[0] for schedule in schedules)
    with pytest.raises(ValueError, match="disjoint"):
        render_feature_study(
            development, tmp_path / "overlap", windows=(3,), epochs=1, evaluation_rounds=(evolve(development[0], round_id="hidden-copy"),)
        )


def test_live_predictions_precede_result_and_survive_partial_rounds(tmp_path: Path) -> None:
    """
    Commit current-prefix forecasts before admitting their published settlement.

    Args:
        tmp_path (Path): Isolated model and online study directories.

    Returns:
        None: Prediction/result order, partial exclusion, and actual online depth counts are asserted.
    """
    rounds = tuple(analytic_round(f"synthetic-{index}", x=25 + index * 20) for index in range(8))
    model_path = tmp_path / "model.json"
    train_model(rounds, model_path, epochs=2)
    model, training_ids = load_model(model_path)
    held_out = next(trajectory for trajectory in rounds if trajectory.round_id not in training_ids)
    live = evolve(held_out, round_id="live-example", source="live")
    snapshot = evolve(
        live,
        complete=False,
        outcome=None,
        result_added=False,
        incomplete_reason="In progress",
        arrivals=(Arrival(0.1, 10, 0, len(live.samples)),),
    )
    stream = io.StringIO()
    recorder = LiveRecorder(model, training_ids, stream, stride=1)
    recorder.observe(snapshot, 10)
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [row["event"] for row in rows] == ["prediction"]
    assert "outcome" not in rows[0]
    recorder.settle(live)
    partial = evolve(snapshot, round_id="live-interrupted")
    recorder.observe(partial, 10)
    output = tmp_path / "online"
    output.mkdir()
    report = recorder.report(output)
    assert report["committed_predictions"] == 2
    assert report["scored_predictions"] == 1
    assert report["unseen_rounds"] == 1
    assert [row["event"] for row in map(json.loads, stream.getvalue().splitlines())] == ["prediction", "settlement", "prediction"]
