"""
Exercise tiny standalone and contact-only roles with explicitly admitted synthetic whole-drop controls.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from bouncemarket.cli import main
from bouncemarket.physics.server.contact import ContactCorrection, ContactWeights
from bouncemarket.physics.server.mesh_records import MeshConfig
from bouncemarket.studies.minimal.operations import run_minimal_study
from bouncemarket.studies.minimal.records import MinimalSettings
from bouncemarket.studies.minimal.rendering import render_minimal_report
from bouncemarket.studies.minimal.storage import read_minimal_report
from bouncemarket.studies.necessity.operations import run_study
from bouncemarket.studies.necessity.records import NecessitySettings

from tests.support import canonical_round

if TYPE_CHECKING:
    from collections.abc import Callable


def _clock() -> Callable[[], float]:
    """
    Supply deterministic cooperative forecast-budget ticks without sleep-dependent scheduling.

    Returns:
        Callable[[], float]: Monotonic synthetic clock advancing one tenth of a millisecond per read.
    """
    value = 0.0

    def tick() -> float:
        """
        Advance one explicit synthetic timing tick.

        Returns:
            float: Updated monotonic test time.
        """
        nonlocal value
        value += 0.0001
        return value

    return tick


def test_minimal_roles_freeze_before_testing_and_replay_without_fitting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Run both tiny roles on a separate synthetic control, retain whole-drop membership, and render from saved evidence.

    Args:
        tmp_path (Path): Isolated synthetic source, model exports and retained report directories.
        monkeypatch (pytest.MonkeyPatch): Scoped trap for accidental fitting during saved-report replay.

    Returns:
        None: Five/seven/nine standalone scalars, a separate minimal contact role, source gates and exact replay are checked.
    """
    rounds = tuple(canonical_round(f"synthetic-minimal-{index:02d}", start=160 + index * 0.8) for index in range(32))
    prior_root = tmp_path / "prior"
    run_study(
        rounds,
        prior_root,
        NecessitySettings(
            times=(0.5,),
            primary_seconds=0.5,
            epochs=1,
            forecast_seconds=0.001,
            bootstrap_samples=100,
            mesh=MeshConfig(initial_cells=1, new_points_per_update=4, max_points=8, max_cells=4, horizon=120),
        ),
        source_revision="1" * 40,
        clock=_clock(),
        timestamp=lambda: "2026-11-28T00:00:00+00:00",
        allow_synthetic=True,
    )
    source = prior_root / "data/necessity-report.json"
    with pytest.raises(ValueError, match="synthetic"):
        run_minimal_study(source, tmp_path / "rejected", MinimalSettings(), source_revision="2" * 40, timestamp=lambda: "fixture")
    settings = MinimalSettings(times=(0.5,), primary_seconds=0.5, epochs=1, bootstrap_samples=100, allow_synthetic=True)
    output = tmp_path / "minimal"
    report = run_minimal_study(source, output, settings, source_revision="2" * 40, timestamp=lambda: "2026-11-28T00:00:01+00:00")
    assert [item.learned_parameters for item in report.classifiers] == [5, 7, 9]
    assert "Synthetic control" in report.conclusion
    outer_drops = sum(item.partition == "test" for item in report.prior_specification.sources)
    assert len(report.observations) == 4 * outer_drops
    assert report.contact_fit.methods[2].learned_parameters in {0, 5}
    assert all(item.correction is None or item.correction.kind != "pin-wall" for item in report.contact_fit.methods)
    assert all(
        item.rounding_lower is None or item.rounding_lower <= item.normal_velocity_mse <= item.rounding_upper
        for item in report.contact_losses
        if item.rounding_upper is not None
    )
    artifacts = render_minimal_report(report, output)
    assert {"standalone-capacity.png", "standalone-time.png", "contact-only.png", "standalone-case-001.png"} <= artifacts.keys()
    assert read_minimal_report(output / "data/minimal-report.json") == report

    def forbidden(*args: object, **kwargs: object) -> object:
        """
        Reject any fitting operation during explicit saved-data replay.

        Args:
            *args (object): Unused attempted fit arguments.
            **kwargs (object): Unused attempted fit options.

        Returns:
            object: Never returns normally.

        Raises:
            AssertionError: If saved-report rendering attempts a new fit.
        """
        raise AssertionError("Saved minimal-neural rendering must not fit")

    monkeypatch.setattr("bouncemarket.studies.minimal.operations.fit_model", forbidden)
    assert main(["minimal-study", "--report", str(output / "data/minimal-report.json"), "--output", str(tmp_path / "replay")]) == 0
    assert (tmp_path / "replay/contact-only.png").is_file()
    with pytest.raises(ValueError, match="empty"):
        run_minimal_study(source, output, settings, source_revision="2" * 40, timestamp=lambda: "fixture")
    with pytest.raises(ValueError):
        MinimalSettings(epochs=0)


@pytest.mark.parametrize("units", (1, 2, 3, 4))
def test_contact_capacity_counts_actual_shared_scalars(units: int) -> None:
    """
    Preserve old four-unit behavior while admitting the separately requested five-parameter minimal law.

    Args:
        units (int): Supported shared hidden width.

    Returns:
        None: Actual parameter counts remain independent of pins and rollout length, with zero-output identity intact.
    """
    weights = ContactWeights(((0.1, 0.2),) * units, (0.1,) * units, (0.0,) * units, 0.0)
    correction = ContactCorrection("shared", (weights,))
    assert correction.parameter_count == 4 * units + 1
    assert correction.coefficient(100, -20, "pin", 0.85) == 0.85
    assert correction.identity
