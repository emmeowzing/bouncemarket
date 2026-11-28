"""
Check causal launch-mass readouts, unknown-path retention and matched fallback scoring.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import cattrs
import pytest
from attrs import evolve
from bouncemarket.game.board import Board
from bouncemarket.physics.server.mesh import AdaptiveStartMesh
from bouncemarket.physics.server.mesh_records import MeshConfig, MeshForecast, MeshReadout
from bouncemarket.physics.server.solver import simulate_server
from bouncemarket.studies.boundary.diagnostics import launch_maps
from bouncemarket.studies.boundary.operations import replay
from bouncemarket.studies.boundary.records import BoundaryObservation, BoundaryReport, BoundarySettings
from bouncemarket.studies.boundary.rendering import render_report
from bouncemarket.studies.boundary.scoring import conclusion, paired_gains, score_observations
from bouncemarket.studies.boundary.storage import read_report
from bouncemarket.studies.live.boundary import boundary_method, boundary_strategies
from bouncemarket.studies.necessity.records import SourceBinding
from bouncemarket.studies.necessity.storage import write_record
from bouncemarket.trajectories.records import Sample, Trajectory


def _prefix() -> Trajectory:
    """
    Place a rounded initial bin across a symmetric divider using the pinned solver.

    Returns:
        Trajectory: Contiguous synthetic public positions, without a settlement label.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    trace = simulate_server(board, 100.01)
    samples = tuple(Sample(index, round(state.x, 1), round(state.y, 1)) for index, state in enumerate(trace.states))
    return Trajectory("synthetic-boundary", "synthetic", board, samples, start_observed=True, incomplete_reason="Prefix only")


def test_quadrature_retains_unknown_mass_and_disagrees_with_single_path() -> None:
    """
    Preserve unfinished prior mass before any work, then recover both sides without averaging paths.

    Returns:
        None: Zero-work uncertainty, complete probe weights, single-path control and causal future independence are asserted.
    """
    trajectory = _prefix()
    config = MeshConfig(initial_cells=1, new_points_per_update=4, max_points=4, max_cells=1)
    mesh = AdaptiveStartMesh(trajectory.board, config=config)
    mesh.update(trajectory, 2, budget_seconds=0, clock=lambda: 0.0)
    pending = mesh.readout()
    assert pending.single_right is None and pending.mass_right == 0.5 and pending.unresolved_mass == 1
    assert sum(probe.prior_mass for probe in pending.probes) == pytest.approx(1)
    assert all(probe.status == "partial" for probe in pending.probes)
    mesh.update(trajectory, 2, budget_seconds=1, clock=lambda: 0.0)
    completed = mesh.readout()
    assert completed.single_right == 0 and completed.mass_right == pytest.approx(1 / 3)
    assert completed.unresolved_mass == 0 and completed.compatible_prior_mass == pytest.approx(1)
    changed = evolve(
        trajectory, samples=tuple(sample if sample.frame <= 2 else evolve(sample, x=190) for sample in trajectory.samples), outcome="right"
    )
    other = AdaptiveStartMesh(trajectory.board, config=config)
    other.update(changed, 2)
    assert other.readout() == completed


def test_default_refinement_preserves_original_heuristic_and_frozen_factorial() -> None:
    """
    Keep archived default behavior while exposing four explicit unfitted matrix controls.

    Returns:
        None: Default/explicit hybrid parity, categorical bindings and per-round cache release are checked.
    """
    trajectory = _prefix()
    assert AdaptiveStartMesh(trajectory.board).update(trajectory, 2) == AdaptiveStartMesh(
        trajectory.board, config=MeshConfig(refinement="hybrid")
    ).update(trajectory, 2)
    strategies = boundary_strategies()
    assert {strategy.key for strategy in strategies} == {"uniform-single", "uniform-mass", "boundary-single", "boundary-mass"}
    for strategy in strategies:
        method = boundary_method(strategy)
        assert method.key == strategy.key and not method.training_ids and len(method.source_sha256) == 64
        assert strategy.budget_seconds == 0.1 and method.release_round is not None
        method.release_round(trajectory.round_id)
        method.release_round(trajectory.round_id)
    with pytest.raises(ValueError):
        BoundarySettings(primary_budget=0.3)


def _report() -> BoundaryReport:
    """
    Build a complete small factorial with a late forecast and a missing single-path landing.

    Returns:
        BoundaryReport: Synthetic saved evidence exercising common-cohort and neutral-fallback contracts.
    """
    settings = BoundarySettings(times=(1.0,), budgets=(0.1,), map_drops=1)
    observations = []
    for round_id in ("synthetic-a", "synthetic-b"):
        for policy in ("uniform", "boundary"):
            readout = MeshReadout(None if policy == "uniform" else 1.0, 0.8 if policy == "boundary" else 0.5, 0.0, 1.0, ())
            mesh = AdaptiveStartMesh(_prefix().board)
            forecast = mesh.update(_prefix(), 2)
            observations.append(
                BoundaryObservation(
                    round_id,
                    1.0,
                    0.1,
                    policy,
                    True,
                    round_id != "synthetic-b",
                    0.101 if round_id == "synthetic-a" else 0.2,
                    forecast,
                    readout,
                    "right",
                )
            )
    retained = tuple(observations)
    metrics, gains = score_observations(retained, settings), paired_gains(retained, settings)
    sources = tuple(
        SourceBinding(round_id, "synthetic", "test", hashlib.sha256(round_id.encode()).hexdigest(), "b" * 64)
        for round_id in ("synthetic-a", "synthetic-b")
    )
    return BoundaryReport(
        settings,
        "2026-01-01T00:00:00+00:00",
        "a" * 40,
        {},
        {"python": "synthetic"},
        "c" * 64,
        sources,
        retained,
        metrics,
        gains,
        (),
        (),
        conclusion(gains, settings),
    )


def test_late_and_missing_forecasts_stay_in_common_brier_denominator() -> None:
    """
    Penalize missing information through the declared neutral policy rather than dropping difficult cases.

    Returns:
        None: All-arm denominator, neutral baseline and paired expected Brier gain are asserted.
    """
    report = _report()
    rows = {item.method: item for item in report.metrics}
    assert all(item.eligible == 2 and item.available == 1 for item in report.metrics if item.method != "uniform-single")
    assert rows["uniform-single"].available == 0 and rows["uniform-single"].brier == 0.25
    assert rows["boundary-mass"].brier == pytest.approx((0.04 + 0.25) / 2)
    assert report.gains[0].drops == 2 and report.gains[0].gain == pytest.approx(0.105)


def test_replay_strips_future_and_requires_budget_to_finish_before_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Admit common completion-before-close cutoffs and exclude all future labels from numerical inputs.

    Args:
        monkeypatch (pytest.MonkeyPatch): Inspection boundary around the actual causal mesh implementation.

    Returns:
        None: Exact causal input, shared eligibility and incomplete total-budget failure are asserted.
    """
    trajectory = evolve(_prefix(), complete=True, result_added=True, outcome="right", incomplete_reason="")
    settings = BoundarySettings(times=(0.1, 0.5), budgets=(0.001,), primary_seconds=0.1, primary_budget=0.001)
    original = AdaptiveStartMesh.update
    inspected = []
    tick = 0.0

    def clock() -> float:
        """
        Advance a deterministic cooperative clock without sleeping.

        Returns:
            float: Monotonic test ticks.
        """
        nonlocal tick
        tick += 0.0001
        return tick

    def update(
        mesh: AdaptiveStartMesh,
        prefix: Trajectory,
        frame: int,
        *,
        budget_seconds: float | None = None,
        clock: Callable[[], float] | None = None,
    ) -> MeshForecast:
        """
        Check the admitted prefix before delegating to the unchanged numerical update.

        Args:
            mesh (AdaptiveStartMesh): Owned policy posterior.
            prefix (Trajectory): Causal input selected by replay.
            frame (int): Announced cutoff.
            budget_seconds (float | None): Explicit equal compute allowance.
            clock (Callable[[], float] | None): Injected monotonic source.

        Returns:
            MeshForecast: Actual conservative numerical forecast.
        """
        assert prefix.outcome is None and not prefix.result_added and not prefix.complete and not prefix.arrivals
        assert len(prefix.samples) == frame + 1 and prefix.samples[-1].frame == frame
        inspected.append(frame)
        return original(mesh, prefix, frame, budget_seconds=budget_seconds, clock=clock)

    monkeypatch.setattr(AdaptiveStartMesh, "update", update)
    retained: list[BoundaryObservation] = []
    observations = replay((trajectory,), settings, clock=clock, deadline=100, retain=retained.append)
    assert tuple(retained) == observations and inspected == [6, 6]
    assert all(item.eligible == (item.seconds == 0.1) for item in observations)
    with pytest.raises(ValueError, match="budget expired"):
        replay((trajectory,), settings, clock=clock, deadline=0, retain=retained.append)


def test_nested_launch_maps_keep_original_mass_and_actual_separation() -> None:
    """
    Resolve a known left/right divider boundary while preserving the original prior across zooms.

    Returns:
        None: Nested bounds, shrinking original mass, prefix agreement and independent actual-distance evidence are asserted.
    """
    settings = BoundarySettings(map_seconds=0.1, map_points=9, map_levels=3, map_drops=1)
    maps, sensitivity = launch_maps((_prefix(),), settings, clock=lambda: 0.0, deadline=1)
    assert len(maps) == 3 and len(sensitivity) == 1
    for item in maps:
        assert all(sample.matching for sample in item.samples)
        assert {sample.outcome for sample in item.samples} == {"left", "right"}
        assert sum(sample.prior_mass for sample in item.samples) == pytest.approx((item.upper - item.lower) / item.original_count)
    assert maps[0].lower <= maps[1].lower <= maps[2].lower < maps[2].upper <= maps[1].upper <= maps[0].upper
    assert sum(sample.prior_mass for sample in maps[2].samples) < sum(sample.prior_mass for sample in maps[0].samples)
    pair = sensitivity[0]
    assert pair.separation[0] == pair.right_start - pair.left_start and max(pair.separation) > pair.separation[0]


def test_saved_render_roundtrip_is_canonical_and_rejects_changed_scores(tmp_path: Path) -> None:
    """
    Validate durable saved-data replay and byte-stable typed table output without recomputing forecasts.

    Args:
        tmp_path (Path): Isolated report and two independent presentation destinations.

    Returns:
        None: Typed roundtrip, score tampering rejection and canonical LF table bytes are checked.
    """
    report = _report()
    source = tmp_path / "report.json"
    write_record(report, source)
    restored = read_report(source)
    assert restored == report
    render_report(report, tmp_path / "first")
    render_report(restored, tmp_path / "second")
    assert (tmp_path / "first/metrics.csv").read_bytes() == (tmp_path / "second/metrics.csv").read_bytes()
    assert b"\r" not in (tmp_path / "first/metrics.csv").read_bytes()
    assert (tmp_path / "first/README.md").read_bytes() == (tmp_path / "second/README.md").read_bytes()
    assert b"Neutral P(right)=0.5 scores 0.25" in (tmp_path / "first/README.md").read_bytes()
    changed = cattrs.unstructure(report)
    changed["metrics"][0]["brier"] = 0.0
    import json

    altered = tmp_path / "altered.json"
    altered.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="scoring"):
        read_report(altered)
