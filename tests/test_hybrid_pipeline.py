"""
Exercise the real offline hybrid pipeline and saved-evidence recovery using isolated synthetic protocol fixtures.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from attrs import evolve
from bouncemarket.cli import main
from bouncemarket.physics.server.hypotheses import HypothesisSettings
from bouncemarket.physics.server.mesh_records import MeshConfig
from bouncemarket.studies.hybrid import operations
from bouncemarket.studies.hybrid.completion import finish_hybrid_study
from bouncemarket.studies.hybrid.records import HybridSettings
from bouncemarket.studies.hybrid.replay import replay_hybrids
from bouncemarket.studies.hybrid.storage import read_hybrid_report
from bouncemarket.studies.necessity.operations import run_study
from bouncemarket.studies.necessity.records import NecessitySettings

from tests.support import canonical_round

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.studies.hybrid.records import HybridMethod, HybridObservation
    from bouncemarket.studies.live.predictors import ForecastMethod
    from bouncemarket.trajectories.records import Trajectory


def test_saved_hybrid_completion_preserves_fits_forecasts_and_typed_diagnostics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reproduce a late illustrative-phase failure, then complete and render retained evidence without repeating original work.

    Args:
        tmp_path (Path): Isolated protocol fixtures and owned study outputs, never real research records.
        monkeypatch (pytest.MonkeyPatch): Scoped late-failure injection and subsequent fit/inference traps.

    Returns:
        None: Real fitting, selection, recovery, numeric report round-trip and every saved-data figure are exercised.
    """
    # Historical is the wire protocol under test here; all positions are explicitly generated test fixtures.
    rounds = tuple(
        evolve(canonical_round(f"protocol-hybrid-{index:02d}", start=160 + index * 0.8), source="historical") for index in range(32)
    )
    ticks = itertools.count()

    def clock() -> float:
        """
        Advance a deterministic cooperative forecast clock.

        Returns:
            float: Synthetic monotonic seconds, without sleep-dependent scheduling.
        """
        return next(ticks) * 0.0001

    prior_root, output = tmp_path / "prior", tmp_path / "hybrid"
    run_study(
        rounds,
        prior_root,
        NecessitySettings(
            times=(0.5,),
            primary_seconds=0.5,
            epochs=1,
            forecast_seconds=0.001,
            bootstrap_samples=100,
            mesh=MeshConfig(initial_cells=1, new_points_per_update=4, max_points=8, max_cells=4, horizon=60),
        ),
        source_revision="1" * 40,
        clock=clock,
        timestamp=lambda: "2026-11-28T00:00:00+00:00",
    )
    source = prior_root / "data/necessity-report.json"
    settings = HybridSettings(
        depths=(1, 2),
        width=4,
        seeds=(7,),
        epochs=2,
        times=(0.5,),
        primary_seconds=0.5,
        calibration_drops=2,
        bootstrap_samples=100,
        hypotheses=HypothesisSettings(candidates=4, horizon=60),
        forecast_seconds=0.001,
        total_seconds=600,
        fit_hypotheses=2,
    )

    def fail_only_illustration(
        rounds: tuple[Trajectory, ...],
        methods: tuple[HybridMethod, ...],
        settings: HybridSettings,
        *,
        phase: str,
        direct: ForecastMethod,
        source_revision: str,
        clock: Callable[[], float],
        on_observation: Callable[[HybridObservation], None],
        deadline: float | None = None,
    ) -> tuple[HybridObservation, ...]:
        """
        Preserve real primary/sensitivity replay and inject failure only after all original forecasts have been written.

        Args:
            rounds (tuple[Trajectory, ...]): Owned synthetic protocol drops.
            methods (tuple[HybridMethod, ...]): Actual frozen models.
            settings (HybridSettings): Explicit bounded test choices.
            phase (str): Requested original replay phase.
            direct (ForecastMethod): Real packaged control.
            source_revision (str): Original synthetic source identity.
            clock (Callable[[], float]): Explicit deterministic budget clock.
            on_observation (Callable[[HybridObservation], None]): Actual retained forecast sink.
            deadline (float | None): Overall deterministic work deadline.

        Returns:
            tuple[HybridObservation, ...]: Actual original forecasts for all pre-illustration phases.

        Raises:
            RuntimeError: Only at the predeclared late illustration boundary.
        """
        if phase == "illustration":
            raise RuntimeError("Synthetic late illustration failure")
        return replay_hybrids(
            rounds,
            methods,
            settings,
            phase=phase,
            direct=direct,
            source_revision=source_revision,
            clock=clock,
            on_observation=on_observation,
            deadline=deadline,
        )

    monkeypatch.setattr(operations, "replay_hybrids", fail_only_illustration)
    with pytest.raises(RuntimeError, match="late illustration"):
        operations.run_hybrid_study(
            source, output, settings, source_revision="2" * 40, timestamp=lambda: "2026-11-28T00:00:01+00:00", clock=clock
        )
    saved_forecasts = (output / "data/forecasts.jsonl").read_bytes()
    saved_weights = (output / "data/frozen-methods.json").read_bytes()

    def forbidden(*args: object, **kwargs: object) -> object:
        """
        Reject repeated fitting or original numerical replay during completion and read-only presentation.

        Args:
            *args (object): Attempted operation arguments.
            **kwargs (object): Attempted operation options.

        Returns:
            object: Never returns normally.

        Raises:
            AssertionError: If a preserved phase runs again.
        """
        raise AssertionError("Saved completion must preserve original fits and forecasts")

    monkeypatch.setattr(operations, "fit_hybrid_methods", forbidden)
    monkeypatch.setattr(operations, "fit_controls", forbidden)
    monkeypatch.setattr(operations, "replay_hybrids", forbidden)
    report = finish_hybrid_study(source, output, source_revision="3" * 40, timestamp=lambda: "2026-11-28T00:00:02+00:00", clock=clock)
    assert (output / "data/forecasts.jsonl").read_bytes() == saved_forecasts
    assert (output / "data/frozen-methods.json").read_bytes() == saved_weights
    assert report.source_revision == "2" * 40 and report.continuations[0].source_revision == "3" * 40
    assert not report.default_promoted
    report_path = output / "data/hybrid-report.json"
    assert read_hybrid_report(report_path) == report
    assert type(report.measurement_summary["training_windows"]) is int
    assert any(type(value) is float for value in report.measurement_summary.values())
    malformed = json.loads(report_path.read_text())
    malformed["measurement_summary"]["training_windows"] = True
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(malformed))
    with pytest.raises(ValueError, match="Malformed"):
        read_hybrid_report(invalid)
    monkeypatch.setattr("bouncemarket.studies.hybrid.completion.replay_hybrids", forbidden)
    assert main(["hybrid-study", "--output", str(output), "status"]) == 0
    assert main(["hybrid-study", "--output", str(output), "results", "--method-prefix", "selected"]) == 0
    destination = tmp_path / "replay"
    assert main(["hybrid-study", "--output", str(output), "render", "--destination", str(destination)]) == 0
    assert len(tuple(destination.glob("*.png"))) == 11
    assert (destination / "data/hybrid-plot-index.json").is_file()
