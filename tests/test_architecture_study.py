"""
Verify requested shapes, portable large models and matched whole-drop architecture experiments.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from attrs import evolve
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.network import NetworkSpec
from bouncemarket.learning.training import fit_model
from bouncemarket.studies.architectures import architectures, parameter_count, read_report, render_report, run_study

from tests.support import analytic_round


def test_requested_architectures_preserve_pin_population_and_capacity_controls(tmp_path: Path) -> None:
    """
    Compile the actual twelve public pin rows and round-trip a model above the former scalar and byte limits.

    Args:
        tmp_path (Path): Synthetic large-model destination.

    Returns:
        None: Cascade capacity matches exactly and the 12-layer widening model remains a finite portable artifact.
    """
    cascade = architectures("cascade")
    assert cascade[1].hidden_layers == (32, 16, 8, 2)
    assert parameter_count(cascade[1].hidden_layers) == parameter_count(cascade[3].hidden_layers) == 781
    pins = architectures("pin-rows")
    assert pins[1].hidden_layers == tuple(range(32, 209, 16))
    assert parameter_count(pins[1].hidden_layers) == 187569
    assert pins[3].hidden_layers == (130,) * 12
    rounds = tuple(analytic_round(f"large-{index}", x=x) for index, x in enumerate((20, 30, 140, 150)))
    path = tmp_path / "pins.json"
    fit_model(
        rounds, path, epochs=1, specification=FeatureSpec("position", 3), network=NetworkSpec(pins[1].hidden_layers, "tanh", "adam", 0.02)
    )
    assert path.stat().st_size > 1024 * 1024
    model, identities = load_model(path, device="cpu")
    assert model.network.hidden_layers == pins[1].hidden_layers
    assert sum(parameter.numel() for parameter in model.parameters()) == 187569
    assert identities == tuple(item.round_id for item in rounds)
    with pytest.raises(ValueError, match="Select"):
        architectures("unknown")


def test_architecture_report_retains_one_fixed_cohort_and_renders_saved_forecasts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Fit controlled synthetic shapes and reject cross-run evidence drift without repeating training during rendering.

    Args:
        tmp_path (Path): New synthetic study and saved-data rendering roots.
        capsys (pytest.CaptureFixture[str]): Machine-readable shape and saved-result command output.

    Returns:
        None: Whole-drop support, typed report round-trip and exclusive rendering receipts preserve the experiment.
    """
    rounds = tuple(analytic_round(f"shape-{index}", x=x) for index, x in enumerate((20, 30, 140, 150, 40, 160)))
    output = tmp_path / "study"
    report = run_study(
        rounds[:4],
        rounds[4:],
        output,
        family="cascade",
        seeds=(7,),
        epochs=2,
        source_revision="a" * 40,
        recorded_at="2026-11-30T00:00:00+00:00",
        clock=lambda: 1.0,
    )
    path = output / "data/architecture-report.json"
    assert read_report(path) == report
    assert len(report.runs) == 4
    assert all({item.round_id for item in run.predictions} == set(report.validation_ids) for run in report.runs)
    artifact = render_report(report, tmp_path / "rendered")
    assert len(artifact) == 1 and (tmp_path / "rendered/data/architecture-plot-receipt.json").is_file()
    from bouncemarket.cli.app import main
    from bouncemarket.cli.parser import build_parser

    assert main(["architecture-study", "shapes", "--family", "cascade"]) == 0
    assert json.loads(capsys.readouterr().out)[1]["parameters"] == 781
    assert main(["architecture-study", "--output", str(output), "results", "--method-prefix", "cascade", "--limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["matching_runs"] == 1
    parsed = build_parser().parse_args(["--device", "cpu", "architecture-study", "--output", str(output), "results"])
    assert parsed.device == "cpu" and parsed.output == output
    with pytest.raises(SystemExit):
        build_parser().parse_args(["architecture-study"])
    with pytest.raises(ValueError, match="matched finite"):
        evolve(report, runs=report.runs[:-1])
    with pytest.raises(ValueError, match="matched finite"):
        evolve(report, runs=(evolve(report.runs[0], predictions=()), *report.runs[1:]))
    payload = json.loads(path.read_text())
    payload["unexpected"] = True
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Invalid architecture"):
        read_report(path)
