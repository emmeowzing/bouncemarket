"""
Keep launch-force selection, symmetric reversal counts and public quote decisions tied to evidence.
"""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest
from attrs import evolve
from bouncemarket.game.board import Board
from bouncemarket.game.models import GameState, MarketPrices
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.network import PathClassifier
from bouncemarket.learning.training import train_model
from bouncemarket.physics.calibration.fitting import calibrate
from bouncemarket.physics.calibration.launch import launch_evidence
from bouncemarket.physics.engine import trace_ball
from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.physics.records import BallState
from bouncemarket.studies.contact import render_contact_study
from bouncemarket.studies.corners import corner_visits, render_corner_study
from bouncemarket.studies.live.market import MarketRecorder
from bouncemarket.trajectories.records import Arrival, Sample, Trajectory
from bouncemarket.trajectories.serialization import save_trajectory
from bouncemarket.visualization.organization import copy_study_inputs

from tests.support import analytic_round


def test_launch_evidence_constrains_only_observed_stationary_launches() -> None:
    """
    Select zero lateral forcing from frame-zero collision-free evidence without hiding measurable drift.

    Returns:
        None: Stationary launch selection and analytic accelerated motion remain distinct.
    """
    stationary = analytic_round(vx=0)
    evidence = launch_evidence(stationary)
    assert evidence.stationary_launch and evidence.horizontal_span_pixels == 0
    fit = calibrate((stationary,))
    assert fit.parameters.gravity == pytest.approx(200)
    accelerated = evolve(
        stationary,
        samples=tuple(evolve(sample, x=sample.x + 5 * (sample.frame / 60) ** 2) for sample in stationary.samples),
    )
    assert launch_evidence(accelerated).fitted_horizontal_acceleration == pytest.approx(10)
    assert not launch_evidence(accelerated).stationary_launch
    altered_fit = calibrate((accelerated,))
    assert altered_fit.acceleration_rmse is not None and fit.acceleration_rmse is not None
    assert altered_fit.acceleration_rmse > fit.acceleration_rmse
    assert not launch_evidence(
        evolve(stationary, start_observed=False, complete=False, incomplete_reason="Launch missing")
    ).stationary_launch
    short = evolve(stationary, samples=stationary.samples[:2], complete=False, result_added=False, incomplete_reason="Short prefix")
    assert launch_evidence(short).frames == 2
    assert not launch_evidence(short).stationary_launch


def test_corner_visits_mirror_geometry_and_keep_independent_counts() -> None:
    """
    Count one visit per side and round even when the ball repeatedly enters a region.

    Returns:
        None: Left-to-right and mirrored right-to-left reversals have identical thresholds and counts.
    """
    left = evolve(analytic_round(vx=0), outcome="right")
    right = evolve(left, round_id="synthetic-mirror", outcome="left", samples=tuple(evolve(item, x=200 - item.x) for item in left.samples))
    visits = corner_visits((left, right))
    assert len(visits) == 2
    assert {item.approach_side for item in visits} == {"left", "right"}
    assert all(item.reversed for item in visits)
    assert visits[0].first_frame == visits[1].first_frame
    for invalid in (0.5, 1.1, float("nan")):
        with pytest.raises(ValueError):
            corner_visits((left,), side_fraction=invalid)


def test_quotes_use_executable_cost_and_exclude_buffered_future() -> None:
    """
    Commit a conditional pick from actual one-share cost and abstain after market closure.

    Returns:
        None: Same-prefix probabilities survive future perturbations; settlement follows forecasts.
    """
    trajectory = evolve(analytic_round(), arrivals=(Arrival(1, 10, 0, 61),))
    changed = evolve(trajectory, samples=tuple(item if item.frame <= 10 else evolve(item, x=190) for item in trajectory.samples))
    state = GameState(True, True, MarketPrices(0.99, 0.01), MarketPrices(0.01, 0.99))
    stream = StringIO()
    recorder = MarketRecorder(PathClassifier(7), stream)
    recorder.observe(trajectory, 10, state)
    recorder.observe(changed, 10, state)
    recorder.observe(trajectory, 10, evolve(state, betting_open=False))
    recorder.observe(trajectory, 10, evolve(state, costs=None))
    recorder.settle(trajectory)
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert events[0]["quote"] == events[1]["quote"]
    assert events[0]["quote"]["pick"] == "left"
    assert events[2]["quote"]["pick"] is None and events[3]["quote"]["pick"] is None
    assert events[-1]["event"] == "settlement"
    with pytest.raises(ValueError):
        recorder.settle(evolve(trajectory, complete=False, incomplete_reason="Pending"))


def test_corner_report_retains_thresholds_fixed_model_and_committed_quotes(tmp_path: Path) -> None:
    """
    Preserve mirrored counts, retrospective scope and pre-settlement quote chronology in the rendered study.

    Args:
        tmp_path (Path): Isolated fixed model, synthetic quote log and report directory.

    Returns:
        None: Actual report contents and refusal of post-settlement forecasts are checked.
    """
    rounds = tuple(analytic_round(f"synthetic-corner-{index}", x=30 + index * 40, vx=0) for index in range(4))
    rounds = (evolve(rounds[0], outcome="right", arrivals=(Arrival(1, 10, 0, 61),)), *rounds[1:])
    model_path = tmp_path / "model.json"
    train_model(rounds, model_path, epochs=1)
    model, _ = load_model(model_path)
    quotes = tmp_path / "quotes.jsonl"
    with quotes.open("w", encoding="utf-8") as stream:
        recorder = MarketRecorder(model, stream)
        state = GameState(True, True, MarketPrices(0.5, 0.5), MarketPrices(0.01, 0.99))
        recorder.observe(rounds[0], 10, state)
        recorder.observe(rounds[0], 20, evolve(state, costs=MarketPrices(0.99, 0.01)))
        recorder.settle(rounds[0])
    output = tmp_path / "corners"
    report = render_corner_study(rounds, model_path, output, quotes_path=quotes)
    assert report["independent_rounds"] == 4
    assert report["complete_live_quote_rounds"] == 1
    sensitivity = report["threshold_sensitivity"]
    assert isinstance(sensitivity, list) and len(sensitivity) == 18
    decisions = report["live_quote_decisions"]
    assert isinstance(decisions, list) and decisions[0]["decision_revisions_while_open"] == 1
    assert (output / "corner-sensitivity.png").exists()
    assert (output / "data/corner-study.json").exists()
    with pytest.raises(ValueError, match="unused"):
        render_corner_study(rounds, model_path, output)
    with quotes.open("a", encoding="utf-8") as stream:
        MarketRecorder(model, stream).observe(rounds[0], 10, state)
    with pytest.raises(ValueError, match="after settlement"):
        render_corner_study(rounds, model_path, tmp_path / "invalid", quotes_path=quotes)


def test_contact_material_grid_restarts_before_impact(tmp_path: Path) -> None:
    """
    Separate contact sensitivity from accumulated launch-model error.

    Args:
        tmp_path (Path): Isolated synthetic diagnostic outputs.

    Returns:
        None: Material hypotheses share one measured precontact state and retain following-window errors.
    """
    board = Board(200, 160, 2, 3, 140, ((80, 60),), 0, 5)
    parameters = PhysicsParameters(gravity=200, restitution=0.8)
    trace = trace_ball(board, BallState(78, 0, 0, 0), parameters, frames=100)
    trajectory = Trajectory(
        "synthetic-contact-study",
        "synthetic",
        board,
        tuple(Sample(frame, state.x, state.y) for frame, state in enumerate(trace.states)),
        start_observed=True,
        incomplete_reason="Contact experiment",
    )
    report = render_contact_study(trajectory, parameters, tmp_path / "contact")
    contact = report["first_velocity_change_frame"]
    assert isinstance(contact, int)
    assert report["comparison_restart_frame"] == contact - 6
    materials = report["bounce_trials"]
    assert isinstance(materials, list) and len(materials) == 5
    assert all(item["following_window_rmse_pixels"] is not None for item in materials)
    with pytest.raises(ValueError, match="new first-contact"):
        render_contact_study(trajectory, parameters, tmp_path / "contact")
    with pytest.raises(ValueError, match="velocity change"):
        render_contact_study(analytic_round(), parameters, tmp_path / "no-contact")


def test_collected_inputs_belong_inside_each_named_study(tmp_path: Path) -> None:
    """
    Keep acquisition dates below the data boundary and preserve exact round bytes on retry.

    Args:
        tmp_path (Path): Isolated acquisition and organized study directories.

    Returns:
        None: All three cohorts, idempotent copies and conflicting evidence protection are asserted.
    """
    sources = tuple(tmp_path / name for name in ("development", "history", "live"))
    for directory in sources:
        directory.mkdir()
        save_trajectory(analytic_round(), directory / "round-test.json")
    output = tmp_path / "studies"
    copy_study_inputs(output, sources, "2026-11-28")
    copy_study_inputs(output, sources, "2026-11-28")
    for name in ("development", "historical", "live-comparison"):
        assert (output / name / "data/2026-11-28/round-test.json").read_bytes() == (sources[0] / "round-test.json").read_bytes()
    (output / "historical/data/2026-11-28/round-test.json").write_text("{}")
    with pytest.raises(ValueError, match="different bytes"):
        copy_study_inputs(output, sources, "2026-11-28")
