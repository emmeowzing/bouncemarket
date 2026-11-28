"""
Exercise stored-data research commands and plotting with independent analytic fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from bouncemarket.cli.app import main
from bouncemarket.trajectories.serialization import save_trajectory

from tests.support import analytic_round


def test_stored_research_workflow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Run fit, train, test, predict, and play-by-play commands through the real dispatcher.

    Args:
        tmp_path (Path): Isolated dataset and report root.
        capsys (pytest.CaptureFixture[str]): Captured machine-readable output.

    Returns:
        None: Each research entrypoint operates on retained complete examples without live requests.
    """
    dataset = tmp_path / "data"
    dataset.mkdir()
    paths = []
    for index in range(8):
        path = dataset / f"round-{index}.json"
        save_trajectory(analytic_round(f"synthetic-{index}", x=25 + index * 20, vx=0), path)
        paths.append(path)
    fit = tmp_path / "fit.json"
    model = tmp_path / "model.json"
    assert main(["fit", "--dataset", str(dataset), "--output", str(fit)]) == 0
    assert main(["train", "--dataset", str(dataset), "--output", str(model), "--epochs", "2"]) == 0
    capsys.readouterr()
    assert main(["evaluate", "--dataset", str(dataset), "--model", str(model)]) == 0
    assert json.loads(capsys.readouterr().out)["training_overlap"] is False
    prediction = tmp_path / "prediction.json"
    assert (
        main(
            [
                "predict",
                "--input",
                str(paths[0]),
                "--frame",
                "10",
                "--parameters",
                str(fit),
                "--model",
                str(model),
                "--horizon",
                "100",
                "--ensemble",
                "2",
                "--output",
                str(prediction),
            ]
        )
        == 0
    )
    assert json.loads(prediction.read_text(encoding="utf-8"))["observed_until_frame"] == 10
    assert main(["replay", "--input", str(paths[0]), "--model", str(model), "--every", "20"]) == 0
    replay = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [record["frame"] for record in replay] == [0, 20, 40, 60]
    assert "probability_right" not in replay[0]
    assert "probability_right" in replay[-1]


def test_optional_per_round_plots(tmp_path: Path) -> None:
    """
    Retain every frame's ephemerides and five optional scientific study artifacts.

    Args:
        tmp_path (Path): Isolated round and study output directory.

    Returns:
        None: Plot presence, source receipts, full ephemerides, and missing timing evidence are checked mechanically.
    """
    source = tmp_path / "round.json"
    output = tmp_path / "study"
    save_trajectory(analytic_round(), source)
    assert main(["analyze", "--input", str(source), "--output", str(output)]) == 0
    report = json.loads((output / "study.json").read_text(encoding="utf-8"))
    assert set(report["artifacts"]) == {
        "trajectory.png",
        "velocity.png",
        "acceleration.png",
        "timing.png",
        "residuals.png",
        "candidate-spin.csv",
    }
    assert all(len(digest) == 64 for digest in report["artifacts"].values())
    assert len((output / "ephemerides.csv").read_text(encoding="utf-8").splitlines()) == 62
    assert report["timing"]["observations"] == 0
    assert report["noise"]["exceeds_three_sigma"] is False
    assert report["spin"]["measured"] is False and report["spin"]["units"] == "radians/second"
    assert report["spin"]["start_frame"] == 2
    assert main(["analyze", "--input", str(source), "--output", str(output)]) == 2


@pytest.mark.parametrize(
    "arguments",
    [["replay", "--input", "missing.json"], ["capture", "--base-url", "https://game.example", "--output", "captures", "--rounds", "-1"]],
)
def test_research_failures_are_reported(arguments: list[str]) -> None:
    """
    Keep missing inputs and invalid capture targets visible as command failures.

    Args:
        arguments (list[str]): Invalid research command input.

    Returns:
        None: The CLI returns an explicit nonzero input status.
    """
    assert main(arguments) == 2
