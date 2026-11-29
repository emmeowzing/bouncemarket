"""
Verify published arithmetic, shared bounded contact laws and resumable probability-mass ownership.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cattrs
import pytest
from attrs import define, evolve
from attrs.exceptions import FrozenAttributeError
from bouncemarket.game.board import Board
from bouncemarket.game.layout import canonical_board
from bouncemarket.physics.server.bounds import Bounds
from bouncemarket.physics.server.contact import ContactCorrection, ContactWeights
from bouncemarket.physics.server.enclosure import EnclosureRollout, enclose_start
from bouncemarket.physics.server.mesh import AdaptiveStartMesh
from bouncemarket.physics.server.mesh_records import MeshConfig
from bouncemarket.physics.server.records import ServerParameters
from bouncemarket.physics.server.solver import ServerRollout, simulate_server
from bouncemarket.trajectories.records import Sample, Trajectory
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.fixtures.published_solver_reference import simulate_server as reference_simulate_server


def _weights(*, zero: bool = False) -> ContactWeights:
    """
    Supply a fixed small local-speed network with an optional exact zero residual.

    Args:
        zero (bool): Whether every output parameter is zero.

    Returns:
        ContactWeights: Four heterogeneous ReLU units and one bounded scalar residual.
    """
    return ContactWeights(
        ((0.2, -0.1), (-0.1, 0.3), (0.4, 0.2), (-0.3, -0.1)),
        (0.1, 0.2, -0.1, 0.4),
        (0.0, 0.0, 0.0, 0.0) if zero else (0.2, -0.1, 0.3, -0.2),
        0.0 if zero else -0.1,
    )


def test_zero_weight_control_preserves_previous_complete_trace_bytes() -> None:
    """
    Compare every retained state, contact and terminal byte with the pinned previous solver on the executing runtime.

    Returns:
        None: Exact source-compatible arithmetic is preserved across four canonical-board contact paths.
    """
    fixtures = Path(__file__).parent / "fixtures"
    controls = json.loads((fixtures / "published-solver-control.json").read_bytes())
    assert hashlib.sha256((fixtures / "published_solver_reference.py").read_bytes()).hexdigest() == controls["reference_sha256"]
    for record in controls["records"]:
        trace = simulate_server(canonical_board(), record["start_x"], frames=1800)
        data = json.dumps(cattrs.unstructure(trace), sort_keys=True, allow_nan=False).encode()
        reference = reference_simulate_server(canonical_board(), record["start_x"], frames=1800)
        expected = json.dumps(cattrs.unstructure(reference), sort_keys=True, allow_nan=False).encode()
        assert data == expected
        assert len(trace.contacts) == record["contacts"]
        assert trace.outcome == record["outcome"]
        corrected = simulate_server(
            canonical_board(), record["start_x"], frames=1800, correction=ContactCorrection("shared", (_weights(zero=True),))
        )
        assert corrected == trace
        assert json.dumps(cattrs.unstructure(corrected), sort_keys=True, allow_nan=False).encode() == expected


def test_native_and_interval_rollouts_resume_and_landing_is_absorbing() -> None:
    """
    Split the same trajectories into small quanta without changing a completed path or enclosure.

    Returns:
        None: Chunked execution agrees exactly and an already landed path never moves again.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    path = ServerRollout(board, 40.01, frames=100)
    while not path.finished:
        path.advance(7)
    terminal = path.trace()
    assert terminal == simulate_server(board, 40.01, frames=100)
    assert terminal.landed
    path.advance(100)
    assert path.trace() == terminal
    with pytest.raises(FrozenAttributeError):
        path.board = evolve(board, height=200)
    enclosure = EnclosureRollout(board, 40.001, 40.019, ServerParameters(), frames=100)
    while not enclosure.finished:
        enclosure.advance(3)
    result = enclosure.result()
    assert result == enclose_start(board, 40.001, 40.019, ServerParameters(), frames=100)
    enclosure.advance(100)
    assert enclosure.result() == result
    with pytest.raises(ValueError):
        path.advance(0)
    with pytest.raises(ValueError):
        enclosure.advance(40001)


@given(st.floats(0, 800, allow_nan=False), st.floats(-800, 800, allow_nan=False))
@settings(max_examples=30)
def test_shared_contact_intervals_contain_scalar_inference(incoming: float, tangent: float) -> None:
    """
    Enclose scalar local-speed inference across activation boundaries and both coarse materials.

    Args:
        incoming (float): Generated incoming normal speed.
        tangent (float): Generated signed tangential speed.

    Returns:
        None: Passivity, tangent-sign symmetry, shared weights and interval containment are established for generated cases.
    """
    model = ContactCorrection("shared", (_weights(),))
    normal = Bounds(max(0.0, incoming - 2), incoming + 2)
    along = Bounds(tangent - 3, tangent + 3)
    enclosure = model.enclosure(normal, along, "pin", 0.85)
    point = model.coefficient(incoming, tangent, "pin", 0.85)
    assert 0 <= enclosure.lower <= point <= enclosure.upper <= 1
    assert model.coefficient(incoming, -tangent, "wall", 0.85) == point
    assert model.parameter_count == 17
    scalar = ContactCorrection("constant", offset=-0.04)
    assert scalar.parameter_count == 1
    assert scalar.enclosure(normal, along, "wall", 0.85).lower == scalar.coefficient(incoming, tangent, "pin", 0.85)


@define
class _Clock:
    """
    Advance a synthetic monotonic clock on query instead of sleeping in concurrency tests.

    Attributes:
        value (float): Current synthetic elapsed time.
    """

    value: float = 0.0

    def __call__(self) -> float:
        """
        Consume one deterministic scheduling tick.

        Returns:
            float: Strictly increasing monotonic time.
        """
        self.value += 0.0001
        return self.value


def test_timed_mesh_emits_unresolved_mass_and_carries_partial_paths() -> None:
    """
    Exhaust a forecast budget before any path finishes, then resume the same launch support.

    Returns:
        None: Fixed-budget emissions, causal prefixes, retained support and future independence are checked without sleeps.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    trace = simulate_server(board, 40.01)
    samples = tuple(Sample(index, round(state.x, 1), round(state.y, 1)) for index, state in enumerate(trace.states))
    trajectory = Trajectory("timed-control", "synthetic", board, samples, start_observed=True, incomplete_reason="Prefix fixture")
    config = MeshConfig(initial_cells=1, new_points_per_update=4, max_points=4, max_cells=1, horizon=100)
    clock = _Clock()
    mesh = AdaptiveStartMesh(board, config=config)
    pending = mesh.update(trajectory, 2, budget_seconds=0, clock=clock)
    assert pending.unresolved_mass == 1 and pending.simulated_starts == 0
    assert pending.probability_right_lower == 0 and pending.probability_right_upper == 1
    root = pending.prior_support_size
    for _ in range(8):
        current = mesh.update(trajectory, 2, budget_seconds=0.01, clock=clock)
        assert current.prior_support_size == root
        assert current.new_starts <= config.new_points_per_update
    assert current.simulated_starts == 3
    assert current.consistent_starts == 3
    assert {path.floor_x for path in mesh.particle_paths()} == {39.975, 40.0, 40.025}
    changed = evolve(trajectory, samples=tuple(sample if sample.frame <= 2 else evolve(sample, x=190) for sample in samples))
    first = AdaptiveStartMesh(board, config=config).update(trajectory, 2, budget_seconds=0.01, clock=_Clock())
    second = AdaptiveStartMesh(board, config=config).update(changed, 2, budget_seconds=0.01, clock=_Clock())
    assert first == second
    with pytest.raises(ValueError, match="both"):
        mesh.update(trajectory, 2, budget_seconds=0.01)


def test_corrected_interval_rollout_contains_matching_point_paths() -> None:
    """
    Propagate the residual through interval contacts instead of certifying outcomes from agreeing probes.

    Returns:
        None: Every retained sampled state is contained before the first ambiguous corrected branch.
    """
    board = Board(200, 102, 2, 4, 90, ((40.0, 45.0),), 0, 5)
    correction = ContactCorrection("shared", (_weights(),))
    envelope = enclose_start(board, 44.001, 44.002, ServerParameters(), frames=100, correction=correction)
    for start in (44.001, 44.0015, 44.002):
        trace = simulate_server(board, start, frames=100, correction=correction)
        for (x, y), state in zip(envelope.positions, trace.states, strict=False):
            assert x.lower <= state.x <= x.upper
            assert y.lower <= state.y <= y.upper
    with pytest.raises(ValueError):
        ContactWeights((), (), (), 0.0)
    with pytest.raises(ValueError):
        ContactCorrection("shared")
