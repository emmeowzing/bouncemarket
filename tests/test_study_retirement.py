"""
Protect retained measurements and recovery bytes while retiring legacy diagnostics.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from bouncemarket.cli import main
from bouncemarket.visualization.retirement import retire_legacy_physics


@pytest.mark.parametrize("failure", [None, "digest", "unowned", "lift", "outside", "unknown"])
def test_retirement_validates_all_inputs_before_replacement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str | None) -> None:
    """
    Delete only verified diagnostics and preserve exact originals and unrelated numerical evidence.

    Args:
        tmp_path (Path): Isolated study and ignored recovery boundary.
        monkeypatch (pytest.MonkeyPatch): Select the temporary working directory for recovery storage.
        failure (str | None): Invalid ownership or schema variant; None exercises successful idempotent retirement.

    Returns:
        None: Invalid preparations leave all source bytes unchanged; successful retirement retains recoverable originals.
    """
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "studies"
    root.mkdir()
    csv = root / "candidate-spin.csv"
    csv.write_bytes(b"seconds,candidate_spin\n0,0\n")
    digest = hashlib.sha256(csv.read_bytes()).hexdigest()
    report: dict[str, object] = {
        "round_id": "synthetic",
        "spin": {"measured": False, "series": csv.name},
        "parameters": {"gravity": 400, "linear_drag": 0, "pin_restitution": 0.8, "magnus": 0},
        "material_grid": [{"pin_restitution": 0.8, "friction": 0.2, "fit_rmse_pixels": 2, "maximum_simulated_spin": 3}],
        "artifacts": {csv.name: digest, "velocity.png": "a" * 64},
        "scores": {"accuracy": 0.85, "weights": [1.25, -2.0]},
        "unidentified": ["friction versus unobserved spin", "Magnus lift versus unobserved spin"],
        "decisions": [{"frame": 5, "observed_spin": None, "probability": 0.7}],
    }
    if failure == "digest":
        report["artifacts"] = {csv.name: "0" * 64}
    elif failure == "unowned":
        (root / "extra-candidate-spin.csv").write_bytes(b"preserve")
    elif failure == "lift":
        report["parameters"] = {"gravity": 400, "linear_drag": 0, "pin_restitution": 0.8, "magnus": 1}
    elif failure == "outside":
        outside = tmp_path / "outside-candidate-spin.csv"
        outside.write_bytes(csv.read_bytes())
        report["artifacts"] = {"../outside-candidate-spin.csv": digest}
    elif failure == "unknown":
        report["spin"] = {"measured": True}
    path = root / "study.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    original, csv_bytes = path.read_bytes(), csv.read_bytes()
    if failure is not None:
        with pytest.raises(ValueError):
            retire_legacy_physics(root)
        assert path.read_bytes() == original and csv.read_bytes() == csv_bytes
        return

    assert main(["organize-studies", "--input", str(root), "--retire-legacy-physics"]) == 0
    after = json.loads(path.read_bytes())
    assert after["scores"] == report["scores"]
    assert after["material_grid"] == [{"pin_restitution": 0.8, "friction": 0.2, "fit_rmse_pixels": 2}]
    assert after["decisions"] == [{"frame": 5, "probability": 0.7}]
    assert after["artifacts"] == {"velocity.png": "a" * 64}
    assert "spin" not in after and "magnus" not in after["parameters"]
    assert not csv.exists()
    (recovery,) = (tmp_path / ".cache/studies").iterdir()
    assert (recovery / path.name).read_bytes() == original
    assert (recovery / csv.name).read_bytes() == csv_bytes
    assert (recovery / path.name).stat().st_mode & 0o777 == 0o600
    assert retire_legacy_physics(root) == {"reports": 0, "removed_csvs": 0, "removed_files": 0, "retired_studies": [], "recovery": None}


def test_old_fit_migrates_to_explicit_unfitted_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Retire a nonzero extra-force fit without presenting reduced parameters as the same fitted model.

    Args:
        tmp_path (Path): Isolated study and recovery directories.
        monkeypatch (pytest.MonkeyPatch): Select the temporary recovery boundary.

    Returns:
        None: New model semantics and no-fit evidence are explicit, while measurements and original bytes survive.
    """
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "studies"
    root.mkdir()
    original = {
        "calibration": {
            "parameters": {"gravity": 403.8, "linear_drag": 0.2, "horizontal_acceleration": -0.9},
            "flight_windows": 200,
            "design_rank": 4,
            "acceleration_rmse": 0.1,
        },
        "round_id": "synthetic",
        "input_sha256": "a" * 64,
        "artifacts": {},
    }
    path = root / "study.json"
    path.write_text(json.dumps(original))
    before = path.read_bytes()
    retire_legacy_physics(root)
    changed = json.loads(path.read_bytes())
    assert changed["calibration"]["parameters"] == {"gravity": 400, "restitution": 0.85, "nudge": 0.003}
    assert changed["calibration"]["training_rounds"] == []
    assert changed["calibration"]["flight_windows"] == 0 and changed["calibration"]["acceleration_rmse"] is None
    assert changed["input_sha256"] == original["input_sha256"]
    assert changed["physics_migration"]["previous_report_sha256"] == hashlib.sha256(before).hexdigest()
