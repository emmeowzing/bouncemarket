"""
Keep modeled spin signed, time-aligned and separate from unavailable observed rotation.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import cattrs
import numpy as np
import pytest
from bouncemarket.cli import main
from bouncemarket.physics.calibration.fitting import calibrate
from bouncemarket.physics.calibration.records import Calibration
from bouncemarket.physics.records import BallState, Trace
from bouncemarket.studies.contact import ContactMaterialTrial, render_contact_grid
from bouncemarket.trajectories.kinematics import ephemerides
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.trajectories.serialization import save_trajectory
from bouncemarket.visualization.saved import render_motion_studies
from bouncemarket.visualization.trajectories import render_study
from bouncemarket.visualization.trajectories.charts import velocity_chart
from bouncemarket.visualization.trajectories.records import TrajectoryPlotData
from matplotlib.figure import Figure

from tests.support import analytic_round


def test_spin_panel_preserves_sign_restart_clock_and_missing_measurement() -> None:
    """
    Display actual candidate angular state without fabricating an observed zero-spin series.

    Returns:
        None: Signed values, nondefault trace cadence, restart offset, common limits and explicit missingness are asserted.
    """
    trajectory = analytic_round()
    prediction = Trace((BallState(20, 10, 0, 0, spin=-3), BallState(20, 11, 0, 0, spin=2)), (), 30, False, 8)
    palette = {"primary": "orange", "secondary": "gold", "tertiary": "green", "foreground": "black", "grid": "gray"}
    data = TrajectoryPlotData(
        trajectory, calibrate((trajectory,)), ephemerides(trajectory), (), np.empty((0, 3)), prediction, palette, 0.1, 12
    )
    figure = velocity_chart(data)
    linear, angular = figure.axes
    np.testing.assert_allclose(
        np.asarray(angular.lines[0].get_xdata(), dtype=np.float64), np.asarray([0.2, 0.2 + 1 / 30], dtype=np.float64)
    )
    np.testing.assert_array_equal(angular.lines[0].get_ydata(), [-3, 2])
    assert "radians/second" in angular.get_ylabel() and linear.get_xlim() == angular.get_xlim()
    assert "Measured spin is unavailable" in figure.texts[-1].get_text()
    assert "initial spin: -3" in figure.texts[-1].get_text()
    labels = tuple(str(line.get_label()) for line in angular.lines)
    assert [label for label in labels if not label.startswith("_")] == ["Candidate model spin"]
    figure.clear()


def test_motion_only_refresh_reuses_calibration_and_preserves_source_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Refresh the existing study in place through its CLI without fitting or changing observations and scores.

    Args:
        tmp_path (Path): Isolated raw cohort and receipt-owned motion study.
        monkeypatch (pytest.MonkeyPatch): Trap any new calibration fit after creating the original evidence.

    Returns:
        None: Source/data integrity, saved coefficient reuse, CSV units and changed-artifact refusal are verified.
    """
    trajectory = analytic_round()
    dataset, source = tmp_path / "raw", tmp_path / "studies"
    dataset.mkdir()
    raw = dataset / "round-test.json"
    save_trajectory(trajectory, raw)
    study = source / "example"
    before = render_study(trajectory, study)
    contact = source / "contact"
    contact.mkdir()
    contact_artifacts = {}
    for name, original in (("first-contact.png", "trajectory.png"), ("contact-sensitivity.png", "acceleration.png")):
        shutil.copyfile(study / original, contact / name)
        contact_artifacts[name] = hashlib.sha256((contact / name).read_bytes()).hexdigest()
    materials = cattrs.unstructure((ContactMaterialTrial(0.85, 0.2, 0.04, 1.0, 2.0, 3.0),))
    (contact / "contact-study.json").write_text(
        json.dumps(
            {
                "round_id": trajectory.round_id,
                "first_velocity_change_frame": 10,
                "material_grid": materials,
                "artifacts": contact_artifacts,
            }
        )
    )
    source_bytes = raw.read_bytes()
    ephemerides_bytes = (study / "ephemerides.csv").read_bytes()
    scores = source / "scores.json"
    scores.write_text('{"brier":0.2}\n')

    def forbidden(rounds: tuple[Trajectory, ...]) -> Calibration:
        """
        Reject an accidental fit during presentation replay.

        Args:
            rounds (tuple[Trajectory, ...]): Unused caller-owned retained cohort.

        Returns:
            Calibration: Never returned.

        Raises:
            AssertionError: Always, identifying an unauthorized new fit.
        """
        raise AssertionError("Motion-only replay must use saved calibration")

    monkeypatch.setattr("bouncemarket.visualization.trajectories.rendering.calibrate", forbidden)
    for chart in ("trajectory_chart", "acceleration_chart", "timing_chart", "residual_chart"):
        monkeypatch.setattr(f"bouncemarket.visualization.trajectories.rendering.{chart}", None)
    monkeypatch.setattr("bouncemarket.studies.contact.trace_ball", None)
    assert main(["render-studies", "--input", str(source), "--motion-only", "--dataset", str(dataset), "--output", str(source)]) == 0
    after = json.loads((study / "study.json").read_text())
    assert before["calibration"] == after["calibration"]
    assert before["input_sha256"] == after["presentation_replay"]["original_input_sha256"]
    assert raw.read_bytes() == source_bytes and (study / "ephemerides.csv").read_bytes() == ephemerides_bytes
    assert scores.read_bytes() == b'{"brier":0.2}\n'
    assert after["spin"]["measured"] is False and after["spin"]["series"] == "data/candidate-spin.csv"
    spin = np.loadtxt(study / after["spin"]["series"], delimiter=",", skiprows=1)
    assert spin[0, 0] == pytest.approx(2 / trajectory.fps) and spin[0, 1] == 0
    assert after["presentation_replay"]["retrained"] is False
    assert len(after["presentation_replay"]["reused_figures"]) == 4
    contact_report = json.loads((contact / "contact-study.json").read_text())
    assert contact_report["material_grid"] == materials and contact_report["spin"]["measured"] is False
    assert contact_report["presentation_replay"]["simulations_recomputed"] is False
    (study / "velocity.png").write_bytes(b"changed owned figure")
    with pytest.raises(ValueError, match="figure changed"):
        render_motion_studies(source, (dataset,), tmp_path / "blocked")
    changed = json.loads(raw.read_text())
    changed["samples"][10]["x"] += 1
    raw.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="input binding changed"):
        render_motion_studies(source, (dataset,), tmp_path / "changed-source")


def test_contact_spin_grid_uses_saved_values_and_preserves_repeated_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep spin magnitudes and repeated material hypotheses visible without simulating new paths.

    Args:
        tmp_path (Path): Unused exclusive figure destination for the captured renderer boundary.
        monkeypatch (pytest.MonkeyPatch): Inspect plotted arrays through Matplotlib artists instead of reading an image.

    Returns:
        None: Known stored spin values, grid ordering, units and invalid-grid rejection are asserted.
    """
    captured = []

    def retain(figure: Figure, path: Path) -> str:
        """
        Inspect only plot data and labels before the figure is released.

        Args:
            figure (Figure): Owned material/spin panels and their color bars.
            path (Path): Unused new PNG destination.

        Returns:
            str: Synthetic artifact digest for this scoped renderer fixture.
        """
        captured.append(figure)
        return "a" * 64

    monkeypatch.setattr("bouncemarket.studies.contact.save_figure", retain)
    materials = tuple(
        ContactMaterialTrial(bounce, friction, friction**2, 1.0, None, spin)
        for friction in (0.0, 0.2)
        for bounce, spin in ((0.85, 2.0), (0.85, 3.0))
    )
    render_contact_grid(materials, tmp_path / "grid.png")
    figure = captured[0]
    np.testing.assert_array_equal(figure.axes[1].images[0].get_array(), [[2, 3], [2, 3]])
    assert [label.get_text() for label in figure.axes[1].get_xticklabels()] == ["0.85", "0.85"]
    assert any("radians/second" in axis.get_ylabel() for axis in figure.axes)
    figure.clear()
    with pytest.raises(ValueError, match="complete retained"):
        render_contact_grid((), tmp_path / "empty.png")
