"""
Preserve study evidence, references and renderer inputs while removing redundant navigation.
"""

from __future__ import annotations

import json
from pathlib import Path

import cattrs
import pytest
from bouncemarket.learning.benchmark import NeuralBenchmark, NeuralTiming
from bouncemarket.physics.calibration.records import Calibration
from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.visualization import organization
from bouncemarket.visualization.organization import consolidate_studies, refresh_study_indexes
from bouncemarket.visualization.summaries import render_study_summaries


def test_consolidation_preserves_evidence_and_remaps_cross_study_references(tmp_path: Path) -> None:
    """
    Consolidate a complete synthetic variant and shared metadata without losing byte evidence or linked report ownership.

    Args:
        tmp_path (Path): Existing isolated study collection.

    Returns:
        None: Figures/CSVs remain exact, report keys and values resolve, external strings stay intact and a second pass is empty.
    """
    variant = tmp_path / "nn-position"
    (variant / "data").mkdir(parents=True)
    (variant / "README.md").write_text("# Old index\n<!-- Generated study index. -->\n")
    (variant / "accuracy.png").write_bytes(b"preserved raster evidence")
    (variant / "data/confidence.csv").write_bytes(b"time,value\n0,0.5\n")
    report = {
        "plot": "../accuracy.png",
        "csv": "confidence.csv",
        "external": "https://example.test/accuracy.png",
        "artifacts": {"../accuracy.png": "fixed-original-digest"},
    }
    (variant / "data/model-study.json").write_text(json.dumps(report))
    shared = tmp_path / "run-summary/data"
    shared.mkdir(parents=True)
    (shared.parent / "README.md").write_text("<!-- Generated study index. -->\n")
    (shared / "board.json").write_bytes(b'{"width": 100}\n')
    live = tmp_path / "live-comparison/data"
    live.mkdir(parents=True)
    (live / "comparison.json").write_text(json.dumps({"metadata": "../../run-summary/data/board.json"}))
    moved = consolidate_studies(tmp_path)
    assert len(moved) == 4
    assert not variant.exists() and not shared.parent.exists()
    assert (tmp_path / "features/position-accuracy.png").read_bytes() == b"preserved raster evidence"
    assert (tmp_path / "features/data/position-confidence.csv").read_bytes() == b"time,value\n0,0.5\n"
    updated = json.loads((tmp_path / "features/data/position-model-study.json").read_text())
    assert updated == {
        **report,
        "plot": "../position-accuracy.png",
        "csv": "position-confidence.csv",
        "artifacts": {"../position-accuracy.png": "fixed-original-digest"},
    }
    assert json.loads((live / "comparison.json").read_text()) == {"metadata": "board.json"}
    assert consolidate_studies(tmp_path) == {}


@pytest.mark.parametrize("unsafe", ["authored", "conflict", "symlink", "destination-link"])
def test_consolidation_rejects_unsafe_inputs_without_moving_evidence(tmp_path: Path, unsafe: str) -> None:
    """
    Fail before mutation when ownership or destination bytes cannot be preserved.

    Args:
        tmp_path (Path): Isolated source and optional conflicting destination.
        unsafe (str): Authored guide, conflicting bytes or symbolic source.

    Returns:
        None: Every rejected case leaves the original figure untouched.
    """
    source = tmp_path / "nn-position"
    source.mkdir()
    figure = source / "accuracy.png"
    figure.write_bytes(b"original")
    if unsafe == "authored":
        (source / "README.md").write_text("# Preserve my actual findings\n")
    elif unsafe == "conflict":
        (tmp_path / "features").mkdir()
        (tmp_path / "features/position-accuracy.png").write_bytes(b"different")
    elif unsafe == "symlink":
        (source / "linked.png").symlink_to(figure)
    else:
        outside = tmp_path / "outside"
        outside.mkdir()
        (tmp_path / "features").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        consolidate_studies(tmp_path)
    assert figure.read_bytes() == b"original"
    if unsafe == "destination-link":
        assert not tuple((tmp_path / "outside").iterdir())


def test_summary_plots_reuse_exact_physical_and_neural_measurements(tmp_path: Path) -> None:
    """
    Produce real plots and source receipts from independently supplied saved measurements without new benchmark calls.

    Args:
        tmp_path (Path): Isolated input evidence and separate rendering destination.

    Returns:
        None: Both numerical-only studies gain figures, retain source bytes and expose concise figure navigation.
    """
    root = tmp_path / "retained"
    physics = root / "physics/data"
    runtime = root / "neural-runtime/data"
    physics.mkdir(parents=True)
    runtime.mkdir(parents=True)
    calibration = Calibration(PhysicsParameters(), 4, 4, 1, 0.1, 3, 2, (), ("training",))
    fit = {"calibration": cattrs.unstructure(calibration), "held_out_rounds": [{"round_id": "held-out", "position_rmse_pixels": 0.05}]}
    physical_bytes = (json.dumps(fit) + "\n").encode()
    (physics / "physics-fit.json").write_bytes(physical_bytes)
    timing = NeuralTiming("classifier", "cpu", "resident", 1, 129, 0.1, 0.01, 0.02, 0.03, 0)
    benchmark = NeuralBenchmark("2026-01-01T00:00:00Z", {}, {}, {}, 20, 2, (timing,), "Synthetic fixture")
    runtime_bytes = (json.dumps(cattrs.unstructure(benchmark)) + "\n").encode()
    (runtime / "neural-benchmark.json").write_bytes(runtime_bytes)
    output = tmp_path / "rendered"
    result = render_study_summaries(root, output)
    artifacts = result["artifacts"]
    assert result["recomputed"] is False and isinstance(artifacts, dict) and len(artifacts) == 2
    assert (output / "physics/data/physics-fit.json").read_bytes() == physical_bytes
    assert (output / "neural-runtime/data/neural-benchmark.json").read_bytes() == runtime_bytes
    assert refresh_study_indexes(output) == 2
    guide = (output / "physics/README.md").read_text()
    assert "[physics-summary.png]" in guide and "This study retains numerical evidence only" not in guide


@pytest.mark.parametrize("linked", [False, True])
def test_large_snapshot_is_preserved_or_refuses_a_required_rewrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: bool) -> None:
    """
    Preserve unrelated dense numerical records while refusing a known moved reference that exceeds the rewrite budget.

    Args:
        tmp_path (Path): Isolated feature evidence and a separately owned large snapshot.
        monkeypatch (pytest.MonkeyPatch): Small parser budget exercising the real bounded streaming branch.
        linked (bool): Whether the large record requires a reference rewrite.

    Returns:
        None: Unrelated bytes remain exact, and a refused rewrite performs no moves.
    """
    monkeypatch.setattr(organization, "_MAX_REWRITE_BYTES", 128)
    variant = tmp_path / "nn-position"
    variant.mkdir()
    (variant / "accuracy.png").write_bytes(b"image")
    snapshot = tmp_path / "snapshot.json"
    data = json.dumps({"data": "x" * 1024, "path": "nn-position/accuracy.png" if linked else "unrelated.png"}).encode()
    snapshot.write_bytes(data)
    if linked:
        with pytest.raises(ValueError, match="rewrite allowance"):
            consolidate_studies(tmp_path)
        assert (variant / "accuracy.png").read_bytes() == b"image"
    else:
        consolidate_studies(tmp_path)
        assert not variant.exists()
    assert snapshot.read_bytes() == data


def test_every_retained_study_has_a_plot_and_data() -> None:
    """
    Keep the published collection free of numerical-only placeholder studies.

    Returns:
        None: Each immediate study directory owns a real figure file and retained data.
    """
    root = Path(__file__).resolve().parents[1] / "studies"
    studies = tuple(path for path in root.iterdir() if path.is_dir())
    assert studies
    for study in studies:
        assert not study.is_symlink()
        assert any(path.is_file() and path.suffix in {".png", ".gif"} for path in study.iterdir()), study.name
        assert (study / "data").is_dir() and any(path.is_file() for path in (study / "data").rglob("*")), study.name
