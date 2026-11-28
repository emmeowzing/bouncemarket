"""
Compare candidate dynamics and uncertainty against independent analytic contracts.
"""

from __future__ import annotations

import numpy as np
import pytest
from attrs import evolve
from bouncemarket.game.board import Board
from bouncemarket.physics.calibration.diagnostics import flight_residuals, timing_summary
from bouncemarket.physics.calibration.fitting import calibrate
from bouncemarket.physics.calibration.impacts import infer_impacts
from bouncemarket.physics.engine import trace_ball
from bouncemarket.physics.ensemble import forecast_ensemble
from bouncemarket.physics.observations import prefix_state
from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.physics.records import BallState
from bouncemarket.trajectories.records import Arrival, Sample, Trajectory

from tests.support import analytic_round


def test_gravity_against_analytic_solution() -> None:
    """
    Verify acceleration units against free-fall equations independently of the solver.

    Returns:
        None: One-second position and velocity match analytic bounds at the configured integration resolution.
    """
    board = Board(1000, 1000, 5, 3, 900, (), 0, 5)
    trace = trace_ball(board, BallState(200, 0, 20, 0), PhysicsParameters(gravity=100), frames=60)
    assert trace.states[-1].x == pytest.approx(220, abs=0.01)
    assert trace.states[-1].y == pytest.approx(50, abs=0.12)
    assert trace.states[-1].vy == pytest.approx(100, abs=1e-7)
    assert trace.states[0].ax is None
    assert trace.states[0].ay is None
    assert all(state.ax == pytest.approx(0, abs=1e-7) and state.ay == pytest.approx(100, abs=1e-7) for state in trace.states[1:])
    assert not trace.landed


@pytest.mark.parametrize(("linear", "quadratic", "expected"), [(0.5, 0.0, 100 * np.exp(-0.5)), (0.0, 0.01, 50.0)])
def test_atmospheric_drag(linear: float, quadratic: float, expected: float) -> None:
    """
    Match independent linear and quadratic drag speed laws.

    Args:
        linear (float): Linear inverse-second coefficient.
        quadratic (float): Quadratic inverse-pixel coefficient.
        expected (float): Analytic speed after one second.

    Returns:
        None: Modeled atmospheric losses match the closed-form speed within numerical tolerance.
    """
    board = Board(10000, 10000, 5, 3, 9000, (), 0, 5)
    trace = trace_ball(
        board,
        BallState(1000, 1000, 100, 0),
        PhysicsParameters(gravity=0, linear_drag=linear, quadratic_drag=quadratic),
        frames=60,
    )
    assert trace.states[-1].vx == pytest.approx(expected, abs=0.15)


def test_elastic_pin_contact_and_inference() -> None:
    """
    Identify a known pin and preserve its normal restitution in a head-on impact.

    Returns:
        None: Simulation and geometry-supported observed inference identify the same pin.
    """
    board = Board(200, 160, 2, 3, 140, ((80, 60),), 0, 5)
    trace = trace_ball(board, BallState(40, 60, 80, 0), PhysicsParameters(gravity=0, pin_restitution=0.8), frames=45)
    assert any(contact.collider == "pin:0" for contact in trace.collisions)
    assert min(state.vx for state in trace.states) == pytest.approx(-64, abs=0.5)
    trajectory = Trajectory(
        "synthetic-impact",
        "synthetic",
        board,
        tuple(Sample(frame, state.x, state.y) for frame, state in enumerate(trace.states)),
        incomplete_reason="Horizontal contact experiment has no market settlement",
    )
    impacts = infer_impacts(trajectory)
    assert any(impact.collider == "pin:0" for impact in impacts)


def test_force_fit_and_noise_residuals() -> None:
    """
    Recover known gravity and flag excess held-out measurement residuals conditionally.

    Returns:
        None: A noise-free oracle fit and independently noisy path produce distinct residual evidence.
    """
    clean = analytic_round()
    fit = calibrate((clean,))
    assert fit.parameters.gravity == pytest.approx(200, abs=0.1)
    assert fit.parameters.linear_drag < 0.01
    assert fit.parameters.quadratic_drag < 0.001
    residuals = flight_residuals(clean, fit.parameters)
    assert float(np.sqrt(np.mean(residuals[:, 1:] ** 2))) < 0.001
    noisy = analytic_round("synthetic-noisy", noise=0.5)
    errors = flight_residuals(noisy, fit.parameters)
    assert float(np.sqrt(np.mean(errors[:, 1:] ** 2))) > 0.3
    assert "measurement noise versus process noise" in fit.unidentified


def test_prefix_forecast_excludes_future_truth() -> None:
    """
    Preserve initial-state and probability envelopes when future truth is replaced.

    Returns:
        None: Prefix-only forecasts cannot read later captured or buffered positions.
    """
    original = analytic_round()
    changed = evolve(
        original,
        samples=tuple(sample if sample.frame <= 10 else Sample(sample.frame, sample.x + 40, sample.y) for sample in original.samples),
    )
    assert prefix_state(original, 10) == prefix_state(changed, 10)
    assert prefix_state(original, 10).ay == pytest.approx(200)
    first = forecast_ensemble(original, 10, PhysicsParameters(gravity=200), members=3, frames=100)
    second = forecast_ensemble(changed, 10, PhysicsParameters(gravity=200), members=3, frames=100)
    assert first == second
    assert first["landed"] == 3
    assert first["probability_right_lower"] == first["probability_right_upper"] == 0


def test_timing_keeps_absolute_delay_unknown() -> None:
    """
    Distinguish relative jitter and buffering from an unobserved one-way clock offset.

    Returns:
        None: Timing metrics preserve their identifiability limits.
    """
    original = analytic_round()
    trajectory = evolve(original, arrivals=(Arrival(10.0, 0, 0, 31), Arrival(10.2, 6, 7, 30)))
    summary = timing_summary(trajectory)
    assert summary["absolute_delay_identifiable"] is False
    assert summary["observations"] == 2
    jitter = summary["relative_jitter_p95_seconds"]
    assert isinstance(jitter, float)
    assert jitter == pytest.approx(0.095)
    assert timing_summary(original)["observations"] == 0


def test_synthetic_process_noise_is_seeded() -> None:
    """
    Reproduce deliberately injected process noise from explicit replay inputs.

    Returns:
        None: Equal seeds reproduce full traces and different seeds change motion.
    """
    board = analytic_round().board
    arguments = (board, BallState(40, 0, 10, 0), PhysicsParameters(gravity=200))
    first = trace_ball(*arguments, frames=20, acceleration_noise=100, seed=5)
    assert first == trace_ball(*arguments, frames=20, acceleration_noise=100, seed=5)
    assert first.states != trace_ball(*arguments, frames=20, acceleration_noise=100, seed=6).states


def test_unsupported_numerical_domain() -> None:
    """
    Reject unstable travel budgets and invalid physical inputs explicitly.

    Returns:
        None: Unsupported states fail before a misleading trajectory is returned.
    """
    with pytest.raises(ValueError):
        PhysicsParameters(gravity=-1)
    with pytest.raises(ValueError):
        trace_ball(analytic_round().board, BallState(40, 0, float("nan"), 0), PhysicsParameters())
    with pytest.raises(ValueError, match="integration budget"):
        trace_ball(analytic_round().board, BallState(40, 0, 100000, 0), PhysicsParameters())
