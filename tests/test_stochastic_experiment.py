"""
Exercise the complete retained-study contract using independently authored toy mechanics and tiny fixed fits.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import cattrs
import pytest
from bouncemarket.cli import main
from bouncemarket.studies.stochastic.experiment import archive_origin, build_plan, run_experiment
from bouncemarket.studies.stochastic.plots import render_study
from bouncemarket.studies.stochastic.provenance import study_sources
from bouncemarket.studies.stochastic.records import ReplaySettings
from bouncemarket.studies.stochastic.storage import read_study
from bouncemarket_collector.generation import GenerationSettings, generate_drop

from tests.replay_support import replay_source


def test_complete_fixed_study_preserves_cohorts_freeze_and_saved_evidence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Run every declared track before validating artifacts, bounded queries and saved-only rendering.

    Args:
        tmp_path (Path): Exclusive source, output and mechanical cache ownership.
        capsys (pytest.CaptureFixture[str]): Bounded machine-readable saved-evidence queries.

    Returns:
        None: Every model freezes, all partitions remain disjoint, raw digests verify and changed evidence is rejected.
    """
    source = tmp_path / "source"
    definition = replay_source(source)
    generation = GenerationSettings()
    candidates = tuple(generate_drop(source, generation, index, definition) for index in range(12))
    rounds = tuple(item for item in candidates if item.complete)[:8]
    assert len(rounds) == 8
    settings = ReplaySettings(
        checkpoints=(0.3, 0.9), snapshot_drops=2, replays=4, contact_pairs=1, seeds=(7,), epochs=1, workers=1, bootstrap_samples=100
    )
    plan = build_plan(
        rounds,
        generation=generation,
        definition=definition,
        settings=settings,
        source_revision="a" * 40,
        recorded_at="2026-11-30T00:00:00+00:00",
        source_hashes=study_sources(),
        archive_sha256={},
        dataset_reference="datasets/synthetic-test",
    )
    assert not set(plan.training_ids) & set(plan.test_ids)
    assert not set(plan.validation_ids) & set(plan.test_ids)
    output = tmp_path / "study"
    report = run_experiment(rounds, plan, output, source=source, cache_root=tmp_path / "cache", device="cpu", clock=perf_counter)
    assert len(report.models) == 3 and all(item.training_device == "cpu" for item in report.models)
    assert len(report.ceilings) == 2 and len(report.contacts) == 6
    assert len(report.paired_gains) == 4
    retained_plan, retained_report = read_study(output)
    assert retained_plan == plan and retained_report == report
    assert all(item.accuracy.parent_drops == len(plan.test_ids) for item in report.partition_scores if item.partition == "test")
    assert all(item.accuracy.parent_drops == 2 for item in report.expected_scores)
    artifacts = render_study(output, tmp_path / "figures")
    assert len(artifacts) == 6
    assert all(hashlib.sha256((tmp_path / "figures" / name).read_bytes()).hexdigest() == digest for name, digest in artifacts.items())
    assert json.loads((tmp_path / "figures/plot-receipt.json").read_bytes())["inference_or_simulation_during_render"] is False
    prefix = ["replay-study", "--output", str(output)]
    assert main([*prefix, "results", "--section", "paired_gains", "--limit", "1"]) == 0
    assert len(json.loads(capsys.readouterr().out)["rows"]) == 1
    assert main([*prefix, "snapshots", "--depth", "0.3", "--limit", "1"]) == 0
    assert len(json.loads(capsys.readouterr().out)["snapshots"]) == 1
    for method, parameters in (("velocity", 845), ("temporal", 1009)):
        assert main([*prefix, "parameters", "--method", method, "--limit", "1"]) == 0
        assert json.loads(capsys.readouterr().out)["total_scalars"] == parameters
    assert main([*prefix, "results", "--limit", "0"]) == 2
    assert (
        main(["replay-study", "--cache-root", str(tmp_path / "cache"), "status", "--cache-scope", report.cache_scope, "--limit", "1"]) == 0
    )
    assert len(json.loads(capsys.readouterr().out)["parents"]) == 1
    from bouncemarket.studies.stochastic.promotion import promote_position, select_position
    from bouncemarket.studies.stochastic.records import Forecast
    from bouncemarket.studies.stochastic.storage import read_record

    forecasts = read_record(output / "data/validation-forecasts.json", tuple[Forecast, ...])
    with pytest.raises(ValueError, match="complete validation"):
        select_position(plan, report.models, forecasts[1:])
    with pytest.raises(ValueError, match="complete validation"):
        select_position(plan, report.models, read_record(output / "data/test-forecasts.json", tuple[Forecast, ...]))
    selected = select_position(plan, report.models, forecasts)[0]
    default = tmp_path / "default.json"
    old = (output / selected.model.path).read_bytes()
    default.write_bytes(old)
    linked = tmp_path / "linked-default.json"
    linked.symlink_to(default)
    with pytest.raises(ValueError, match="regular existing"):
        promote_position(output, linked, rounds, expected_sha256=hashlib.sha256(old).hexdigest(), recorded_at="2026-11-30")
    assert not (output / "data/prior-default.json").exists()
    receipt = promote_position(
        output, default, rounds, expected_sha256=hashlib.sha256(old).hexdigest(), recorded_at="2026-11-30T00:00:00+00:00"
    )
    assert receipt.selected_sha256 == selected.model.sha256
    assert (output / "data/prior-default.json").read_bytes() == old
    assert json.loads(default.read_bytes())["weights"] == json.loads(old)["weights"]
    assert tuple(json.loads(default.read_bytes())["test_rounds"]) == plan.validation_ids
    from bouncemarket.studies.stochastic.default_plots import render_default

    default_artifacts = render_default(output, tmp_path / "default-plots")
    assert len(default_artifacts) == 3
    assert all(
        hashlib.sha256((tmp_path / "default-plots" / name).read_bytes()).hexdigest() == digest for name, digest in default_artifacts.items()
    )
    assert not json.loads((tmp_path / "default-plots/data/default-plot-receipt.json").read_bytes())["inference_or_fitting"]
    with pytest.raises(ValueError, match="changed before promotion"):
        promote_position(output, default, rounds, expected_sha256=hashlib.sha256(old).hexdigest(), recorded_at="2026-11-30")
    frozen = output / report.models[0].path
    frozen.write_bytes(frozen.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest changed"):
        read_study(output)


def test_archive_origin_consumes_exact_pinned_noisy_generation(tmp_path: Path) -> None:
    """
    Admit consumed metadata while retaining hashes of complete receipts and rejecting changed source laws.

    Args:
        tmp_path (Path): Owned synthetic metadata directory.

    Returns:
        None: Unknown metadata is not interpreted, and noise-free or network-backed origins fail explicitly.
    """
    definition = replay_source(tmp_path / "source")
    receipt = {
        "source": "synthetic",
        "upstream": cattrs.unstructure(definition),
        "settings": cattrs.unstructure(GenerationSettings()),
        "network_during_generation": False,
        "unconsumed": "synthetic",
    }
    (tmp_path / "generation.json").write_text(json.dumps(receipt))
    (tmp_path / "manifest.json").write_text("{}")
    settings, digests = archive_origin(tmp_path, definition)
    assert settings.nudge > 0 and set(digests) == {"generation.json", "manifest.json"}
    receipt["network_during_generation"] = True
    (tmp_path / "generation.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="exact pinned"):
        archive_origin(tmp_path, definition)
