"""
Keep observed linear motion and fixed contact comparisons bound to their original evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from bouncemarket.cli import main
from bouncemarket.physics.calibration.fitting import calibrate
from bouncemarket.physics.calibration.records import Calibration
from bouncemarket.physics.records import Trace
from bouncemarket.trajectories.kinematics import ephemerides
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.trajectories.serialization import save_trajectory
from bouncemarket.visualization.saved import render_motion_studies
from bouncemarket.visualization.trajectories import render_study
from bouncemarket.visualization.trajectories.charts import velocity_chart
from bouncemarket.visualization.trajectories.records import TrajectoryPlotData

from tests.support import analytic_round


def test_velocity_panel_contains_observed_linear_motion_only() -> None:
    """
    Display the recorded velocity components and speed on their original launch clock.

    Returns:
        None: One axis, measured values, units and the full observed time domain are asserted.
    """
    trajectory = analytic_round()
    prediction = Trace((), (), 30, False, 8)
    palette = {"primary": "orange", "secondary": "gold", "tertiary": "green", "foreground": "black", "grid": "gray"}
    data = TrajectoryPlotData(
        trajectory, calibrate((trajectory,)), ephemerides(trajectory), (), np.empty((0, 3)), prediction, palette, 0.1, 12
    )
    figure = velocity_chart(data)
    (axis,) = figure.axes
    motion = ephemerides(trajectory)
    np.testing.assert_array_equal(axis.lines[0].get_xdata(), motion[:, 0])
    np.testing.assert_array_equal(axis.lines[0].get_ydata(), motion[:, 3])
    np.testing.assert_array_equal(axis.lines[1].get_ydata(), motion[:, 4])
    assert "pixels/second" in axis.get_ylabel()
    assert axis.get_xlim() == (motion[0, 0], motion[-1, 0])
    figure.clear()


def test_motion_only_refresh_reuses_calibration_and_preserves_source_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Refresh the existing study in place through its CLI without fitting or changing observations and scores.

    Args:
        tmp_path (Path): Isolated raw cohort and receipt-owned motion study.
        monkeypatch (pytest.MonkeyPatch): Trap any new calibration fit after creating the original evidence.

    Returns:
        None: Source integrity, saved coefficient reuse, retained trials and changed-artifact refusal are verified.
    """
    trajectory = analytic_round()
    dataset, source = tmp_path / "raw", tmp_path / "studies"
    dataset.mkdir()
    raw = dataset / "round-test.json"
    save_trajectory(trajectory, raw)
    study = source / "example"
    before = render_study(trajectory, study)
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

    monkeypatch.setattr("bouncemarket.physics.calibration.fitting.calibrate", forbidden)
    for chart in ("trajectory_chart", "acceleration_chart", "timing_chart", "residual_chart"):
        monkeypatch.setattr(f"bouncemarket.visualization.trajectories.rendering.{chart}", None)
    assert main(["render-studies", "--input", str(source), "--motion-only", "--dataset", str(dataset), "--output", str(source)]) == 0
    after = json.loads((study / "study.json").read_text())
    assert before["calibration"] == after["calibration"]
    assert before["input_sha256"] == after["presentation_replay"]["original_input_sha256"]
    assert raw.read_bytes() == source_bytes and (study / "ephemerides.csv").read_bytes() == ephemerides_bytes
    assert scores.read_bytes() == b'{"brier":0.2}\n'
    assert "spin" not in after and not tuple(source.rglob("*candidate-spin.csv"))
    assert after["presentation_replay"]["retrained"] is False
    assert len(after["presentation_replay"]["reused_figures"]) == 4
    (study / "velocity.png").write_bytes(b"changed owned figure")
    with pytest.raises(ValueError, match="figure changed"):
        render_motion_studies(source, (dataset,), tmp_path / "blocked")
    changed = json.loads(raw.read_text())
    changed["samples"][10]["x"] += 1
    raw.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="input binding changed|frozen contact path changed"):
        render_motion_studies(source, (dataset,), tmp_path / "changed-source")
