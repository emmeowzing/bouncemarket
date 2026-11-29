"""
Check fixed-step arithmetic, conservative intervals, and causal launch-posterior ownership.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext

import pytest
from attrs import evolve
from bouncemarket.game.board import Board
from bouncemarket.physics.server.bounds import Bounds
from bouncemarket.physics.server.enclosure import enclose_start
from bouncemarket.physics.server.mesh import AdaptiveStartMesh
from bouncemarket.physics.server.mesh_records import MeshConfig
from bouncemarket.physics.server.prior import LaunchPrior
from bouncemarket.physics.server.records import ServerParameters
from bouncemarket.physics.server.solver import canonical_start, simulate_server
from bouncemarket.trajectories.records import Sample, Trajectory
from hypothesis import given, settings
from hypothesis import strategies as st


def _snapshot() -> Trajectory:
    """
    Construct a contiguous prefix fixture from a collision-free fixed-step launch.

    Returns:
        Trajectory: Public rounded motion retaining no observed settlement.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    trace = simulate_server(board, 40.01)
    samples = tuple(Sample(index, round(state.x, 1), round(state.y, 1)) for index, state in enumerate(trace.states))
    return Trajectory("synthetic-server", "synthetic", board, samples, start_observed=True, incomplete_reason="Prefix only")


def test_fixed_step_launch_and_terminal_boundary() -> None:
    """
    Compare the first frame with the independent discrete constant-gravity solution.

    Returns:
        None: Resting launch, semi-implicit arithmetic, horizon and terminal-frame exclusion are checked.
    """
    board = _snapshot().board
    trace = simulate_server(board, 40.01)
    first = trace.states[1]
    assert first.x == 40.01
    assert first.vx == 0
    assert first.vy == pytest.approx(4 * 400 / 240)
    assert first.y == pytest.approx(400 / 240**2 * sum(range(1, 5)))
    assert trace.landed and trace.outcome == "left" and trace.floor_x == 40.01
    assert trace.states[-1].y < board.height - board.ball_r
    assert trace.contacts == ()
    assert not simulate_server(board, 40.01, frames=1).landed
    assert canonical_start(1.2345678901234567) == 1.23456789012346
    for invalid in (float("nan"), -1, board.width + 1):
        with pytest.raises(ValueError):
            simulate_server(board, invalid)


def test_native_synthetic_sampling_preserves_the_published_solver() -> None:
    """
    Retain native 240 Hz states without changing any integration step or published 60 Hz observation.

    Returns:
        None: Nested sampling, identical endpoint, contacts and close time are verified.
    """
    board = _snapshot().board
    web = simulate_server(board, 40.01)
    native = simulate_server(board, 40.01, sample_hz=240)
    assert native.states[::4] == web.states
    assert native.floor_x == web.floor_x
    assert native.contacts == web.contacts
    assert native.close_frame is not None and web.close_frame is not None
    assert native.close_frame / 240 == web.close_frame / 60


@given(st.floats(-1000, 1000, allow_nan=False), st.floats(-1000, 1000, allow_nan=False))
@settings(max_examples=40)
def test_interval_arithmetic_contains_high_precision_values(left: float, right: float) -> None:
    """
    Compare outward arithmetic with independent high-precision scalar evaluation.

    Args:
        left (float): Finite generated first operand.
        right (float): Finite generated second operand.

    Returns:
        None: Addition, subtraction, multiplication, division and square enclose the exact scalar results.
    """
    first, second = Bounds.point(left), Bounds.point(right)
    with localcontext() as context:
        context.prec = 100
        a, b = Decimal.from_float(left), Decimal.from_float(right)
        cases = [(first + second, a + b), (first - second, a - b), (first * second, a * b), (first.square(), a * a)]
        if abs(right) > 1e-100:
            cases.append((first / second, a / b))
        for interval, expected in cases:
            assert Decimal.from_float(interval.lower) <= expected <= Decimal.from_float(interval.upper)
    assert (-first).lower == -left
    assert first.absolute().lower == abs(left)
    assert Bounds.point(abs(left)).sqrt().lower <= math.sqrt(abs(left)) <= Bounds.point(abs(left)).sqrt().upper
    with pytest.raises(ArithmeticError):
        first / Bounds(-1, 1)


def test_prior_boundaries_and_enclosure_preserve_possible_starts() -> None:
    """
    Keep every generator output in the observed launch bin and contain sampled forward paths.

    Returns:
        None: Exact launch-bin boundaries and continuous interval propagation are checked independently of probe agreement.
    """
    prior = LaunchPrior(200)
    lower, upper = prior.condition(40.0)
    assert round(prior.start(lower), 1) == round(prior.start(upper - 1), 1) == 40.0
    assert round(prior.start(lower - 1), 1) < 40.0 < round(prior.start(upper), 1)
    board = _snapshot().board
    enclosure = enclose_start(board, 40.001, 40.019, ServerParameters())
    for start in (40.001, 40.01, 40.019):
        trace = simulate_server(board, start)
        for (x, y), state in zip(enclosure.positions, trace.states, strict=False):
            assert x.lower <= state.x <= x.upper
            assert y.lower <= state.y <= y.upper
    with pytest.raises(ValueError):
        prior.condition(10)


def test_mesh_excludes_future_and_owns_one_monotonic_round() -> None:
    """
    Preserve conservative mass when probes agree and prohibit future or cross-round posterior reuse.

    Returns:
        None: Future independence, bounded work, idempotent cutoff queries, and monotonic ownership are asserted.
    """
    original = _snapshot()
    changed = evolve(original, samples=tuple(sample if sample.frame <= 2 else evolve(sample, x=190) for sample in original.samples))
    mesh = AdaptiveStartMesh(original.board)
    first = mesh.update(original, 2)
    assert first == AdaptiveStartMesh(original.board).update(changed, 2)
    assert mesh.update(original, 2) is first
    assert first.new_starts <= MeshConfig().new_points_per_update
    assert first.probability_right_lower is not None and first.probability_right_upper is not None
    assert first.probability_right_lower <= first.probability_right_upper
    assert first.sampled_right_fraction == 0
    assert first.probability_right_upper > 0
    assert first.unresolved_mass > 0
    assert first.remaining_support_size <= first.prior_support_size
    with pytest.raises(ValueError, match="older"):
        mesh.update(original, 1)
    with pytest.raises(ValueError, match="unchanged"):
        mesh.update(evolve(original, round_id="synthetic-another"), 3)
    with pytest.raises(ValueError):
        MeshConfig(new_points_per_update=1)
