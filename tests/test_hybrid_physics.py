"""
Check measurement-aware state constraints, portable deep contact laws and exact-capacity architectures against independent oracles.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from bouncemarket.game.layout import canonical_board
from bouncemarket.physics.calibration.contact_alignment import feasible_axis_states
from bouncemarket.physics.server.bounds import Bounds
from bouncemarket.physics.server.contact import ContactCorrection, ContactWeights, DenseContactLayer
from bouncemarket.physics.server.records import ServerState
from bouncemarket.physics.server.solver import ServerRollout, simulate_server
from bouncemarket.studies.hybrid.architectures import contact_parameter_count, matched_contact_architecture
from bouncemarket.trajectories.serialization import record_converter
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import linprog


@settings(max_examples=30, deadline=None)
@given(st.integers(1, 3), st.integers(5, 65))
def test_matched_capacity_compiler_matches_exhaustive_small_architectures(depth: int, budget: int) -> None:
    """
    Compare exact-capacity shape discovery with exhaustive small-network enumeration.

    Args:
        depth (int): Hidden-layer count in the independent exhaustive domain.
        budget (int): Requested total weights and biases.

    Returns:
        None: Every attainable budget is found deterministically and unsupported budgets receive a diagnostic.
    """
    possible = []
    for widths in product(range(1, 5), repeat=depth):
        dimensions = (2, *widths, 1)
        count = sum(left * right + right for left, right in zip(dimensions[:-1], dimensions[1:], strict=True))
        if count == budget:
            possible.append(widths)
    if possible:
        actual = matched_contact_architecture(depth, budget, maximum_width=4)
        assert actual in possible and contact_parameter_count(actual) == budget
        assert matched_contact_architecture(depth, budget, maximum_width=4) == actual
    else:
        with pytest.raises(ValueError, match="No exact"):
            matched_contact_architecture(depth, budget, maximum_width=4)


def test_all_requested_depths_have_exactly_matched_capacity() -> None:
    """
    Keep depth separate from total learned scalars across the entire requested one-through-ten-layer comparison.

    Returns:
        None: All ten shapes have 125 parameters and stay within the declared width bound.
    """
    for depth in range(1, 11):
        widths = matched_contact_architecture(depth, 125)
        assert len(widths) == depth and max(widths) <= 32 and contact_parameter_count(widths) == 125
    assert contact_parameter_count((1,)) == 5
    assert contact_parameter_count((4,)) == 17
    assert contact_parameter_count((32,)) == 129


@pytest.mark.parametrize("gravity", (0.0, 400.0, -170.0))
@pytest.mark.parametrize("velocity", (-123.0, 0.0, 261.0))
def test_correlated_position_velocity_region_matches_linear_program(gravity: float, velocity: float) -> None:
    """
    Compare clipped observation polygons with an independent linear-program optimization of every coordinate extreme.

    Args:
        gravity (float): Constant acceleration on the tested physical axis.
        velocity (float): Exact latest native velocity used to synthesize observations.

    Returns:
        None: Semi-implicit half-step alignment and correlated rounding constraints agree with the independent oracle.
    """
    times = np.asarray((-2 / 60, -1 / 60, 0.0))
    positions = 193.127 + velocity * times + 0.5 * gravity * times * (times + 1 / 240)
    measured = np.round(positions, 1)
    vertices = feasible_axis_states((float(measured[0]), float(measured[1]), float(measured[2])), acceleration=gravity)
    assert vertices
    matrix = np.column_stack((np.ones(3), times))
    center = measured - 0.5 * gravity * times * (times + 1 / 240)
    for objective in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        oracle = linprog(objective, A_ub=np.vstack((matrix, -matrix)), b_ub=np.r_[center + 0.05, -center + 0.05], bounds=[(None, None)] * 2)
        assert oracle.success and isinstance(oracle.fun, (float, np.floating))
        actual = min(objective[0] * item.position + objective[1] * item.velocity for item in vertices)
        assert actual == pytest.approx(float(oracle.fun), abs=1e-7)
    assert feasible_axis_states((0.0, 100.0, 0.0)) == ()


def test_deep_contact_values_and_enclosures_match_independent_dense_arithmetic() -> None:
    """
    Preserve portable nonlinear evaluation, interval propagation and strict shape ownership beyond one hidden layer.

    Returns:
        None: Deep outputs match NumPy, sampled perturbations remain enclosed, and serialized layers round-trip exactly.
    """
    layer = DenseContactLayer(((0.2, -0.1), (0.3, 0.2), (-0.2, 0.4)), (0.1, -0.1, 0.2))
    weights = ContactWeights(((0.2, -0.1), (0.3, 0.4)), (0.1, 0.2), (0.4, -0.3, 0.2), 0.01, (layer,))
    law = ContactCorrection("shared", (weights,))
    assert weights.hidden_layers == (2, 3) and weights.parameter_count == law.parameter_count == 19
    interval = law.enclosure(Bounds(90, 110), Bounds(-60, -40), "pin", 0.85)
    for incoming, tangent in np.random.default_rng(19).uniform((90, -60), (110, -40), (50, 2)):
        first = np.maximum(np.asarray(weights.hidden) @ np.asarray((incoming / 200, abs(tangent) / 200)) + weights.bias, 0)
        second = np.maximum(np.asarray(layer.weights) @ first + layer.bias, 0)
        expected = float(np.clip(0.85 + 0.15 * np.clip(second @ weights.output + weights.output_bias, -1, 1), 0, 1))
        actual = law.coefficient(float(incoming), float(tangent), "pin", 0.85)
        assert actual == pytest.approx(expected, abs=1e-14) and interval.lower <= actual <= interval.upper
    converter = record_converter()
    assert converter.structure(converter.unstructure(law), ContactCorrection) == law
    with pytest.raises(ValueError, match="preceding"):
        ContactWeights(((0.2, 0.1),), (0.1,), weights.output, 0.0, (layer,))


def test_observed_state_continuation_preserves_native_trace_and_ownership() -> None:
    """
    Continue exact observed states without resetting velocity, applying resting-launch rounding or mutating their source.

    Returns:
        None: Six native continuations reproduce full-trace slices exactly and malformed physical states are rejected.
    """
    board = canonical_board()
    for launch in (180.1234567, 201.7654321):
        original = simulate_server(board, launch, frames=1000, sample_hz=240)
        for offset in (17, 100, 400):
            state = original.states[offset]
            continuation = ServerRollout.from_state(board, state, frames=100, sample_hz=240)
            continuation.advance(100)
            assert continuation.trace().states == original.states[offset : offset + 100]
            assert original.states[offset] == state
    with pytest.raises(ValueError):
        ServerRollout.from_state(board, ServerState(180.0, 100.0, 10001.0, 0.0))
