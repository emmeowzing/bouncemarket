"""
Check independent causal launch/state quadratures, conserved unknown mass and reserved adaptive work.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import cattrs
import pytest
from attrs import evolve
from bouncemarket.game.board import Board
from bouncemarket.physics.server import mesh as mesh_module
from bouncemarket.physics.server.endpoints import EndpointForecast, current_state_endpoints, sample_launch_paths
from bouncemarket.physics.server.mesh import AdaptiveStartMesh
from bouncemarket.physics.server.mesh_records import MeshConfig, MeshParticlePath
from bouncemarket.physics.server.solver import simulate_server
from bouncemarket.trajectories.records import Sample, Trajectory
from bouncemarket.visualization.mesh_history import launch_history_forecasts

from tests.support import canonical_round

if TYPE_CHECKING:
    import numpy as np
    from bouncemarket.physics.server.mesh import _Assessment, _Cell
    from numpy.typing import NDArray


def test_endpoint_state_sampling_excludes_future_and_conserves_unfinished_mass() -> None:
    """
    Recover left-side native free flight without using later truth and retain short-horizon uncertainty.

    Returns:
        None: Endpoint mass, causal equivalence, native-side agreement and strict saved-record validation hold.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    trace = simulate_server(board, 50.123)
    motion = Trajectory(
        "synthetic-endpoint",
        "synthetic",
        board,
        tuple(Sample(index, round(state.x, 1), round(state.y, 1)) for index, state in enumerate(trace.states)),
        incomplete_reason="Explicit synthetic endpoint protocol fixture",
    )
    forecast = current_state_endpoints(motion, 10, samples=8)
    changed = evolve(motion, samples=tuple(item if item.frame <= 10 else evolve(item, x=190) for item in motion.samples))
    assert forecast == current_state_endpoints(changed, 10, samples=8)
    assert forecast.state_method == "free-flight" and forecast.probability_right == 0
    assert len(forecast.landings) == forecast.samples == 8
    assert math.fsum(item.weight for item in forecast.landings) + forecast.unresolved_mass == pytest.approx(1)
    assert trace.floor_x is not None
    # Three rounded positions permit horizontal speed up to one rounding step over two frame intervals.
    displacement_bound = 0.05 + 0.1 / (2 / 60) * math.sqrt(2 * board.height / 400)
    assert all(abs(item.x - trace.floor_x) <= displacement_bound for item in forecast.landings)
    unfinished = current_state_endpoints(motion, 10, samples=8, horizon=1)
    assert unfinished.unresolved_mass == 1 and unfinished.probability_right == 0.5 and not unfinished.landings
    assert cattrs.structure(cattrs.unstructure(forecast), EndpointForecast) == forecast
    for changes in ({"unresolved_mass": 0.5}, {"probability_right": 1.0}, {"frame": True}, {"samples": 3}):
        with pytest.raises(ValueError, match="conserved"):
            evolve(forecast, **changes)
    with pytest.raises(ValueError, match="three consecutive"):
        current_state_endpoints(motion, 1)
    with pytest.raises(ValueError, match="bounded"):
        current_state_endpoints(motion, 10, samples=3)


def test_near_contact_state_is_labeled_separately_from_free_flight() -> None:
    """
    Expose recent native impact timing as finite sensitivity rather than an invented free-flight enclosure.

    Returns:
        None: An observed collision produces explicitly contact-sensitive endpoint evidence.
    """
    motion = canonical_round(start=180.123)
    trace = simulate_server(motion.board, 180.123)
    frame = math.ceil(trace.contacts[0].step / 4)
    forecast = current_state_endpoints(motion, frame, samples=4, horizon=1)
    assert forecast.state_method == "contact-sensitive"
    assert forecast.unresolved_mass == 1


def test_finer_launch_strata_preserve_initial_conditioning_and_native_paths() -> None:
    """
    Increase launch resolution independently of adaptive cache ownership and ignore subsequent measured truth.

    Returns:
        None: Both quadratures retain unit weight, finer resolution adds distinct native starts and future edits change neither.
    """
    motion = canonical_round(start=180.123)
    coarse = sample_launch_paths(motion, samples=16, horizon=30)
    fine = sample_launch_paths(motion, samples=64, horizon=30)
    changed = evolve(motion, samples=tuple(item if item.frame <= 2 else evolve(item, x=190) for item in motion.samples))
    assert len(coarse) == 16 and len(fine) == 64
    assert len({item.start_x for item in fine}) == 64
    assert fine == sample_launch_paths(changed, samples=64, horizon=30)
    assert math.fsum(item.weight for item in fine) == pytest.approx(1)
    for path in (coarse[0], fine[-1]):
        native = simulate_server(motion.board, path.start_x, frames=30)
        assert path.positions == tuple((round(item.x, 1), round(item.y, 1)) for item in native.states)
    for samples, horizon in ((15, 30), (4097, 30), (16, True)):
        with pytest.raises(ValueError, match="bounded"):
            sample_launch_paths(motion, samples=samples, horizon=horizon)


def test_per_update_allowance_reserves_native_starts_for_later_observations() -> None:
    """
    Stop early cache exhaustion while preserving later monotonic refinement and the original conservative support.

    Returns:
        None: Zero later allowance performs no new point work and a later positive allowance can refine within both caps.
    """
    motion = canonical_round(start=180.123)
    config = MeshConfig(initial_cells=1, new_points_per_update=32, max_points=64, max_cells=32, horizon=120)
    mesh = AdaptiveStartMesh(motion.board, config=config)
    with pytest.raises(ValueError, match="initialize"):
        mesh.update(motion, 2, new_points_limit=2)
    first = mesh.update(motion, 2, new_points_limit=3)
    held = mesh.update(motion, 3, new_points_limit=0)
    later = mesh.update(motion, 4, new_points_limit=32)
    assert first.simulated_starts == held.simulated_starts == 3
    assert held.new_starts == 0 and 0 < later.new_starts <= 32
    assert later.simulated_starts <= config.max_points
    assert later.remaining_support_size <= first.remaining_support_size


@pytest.mark.parametrize("refinement", ("hybrid", "uniform", "boundary"))
@pytest.mark.parametrize("unfinished_prelude", (False, True))
def test_cached_cell_assessments_equal_full_reassessment_in_every_refinement_mode(
    refinement: Literal["hybrid", "uniform", "boundary"], unfinished_prelude: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Compare incremental child assessment with the original full refresh, including a timed-to-eager transition.

    Args:
        refinement (Literal["hybrid", "uniform", "boundary"]): Actual native cell selection policy.
        unfinished_prelude (bool): Whether to enter the eager update with unfinished timed work.
        monkeypatch (pytest.MonkeyPatch): Scoped assessment counter and conservative full-refresh reference gate.

    Returns:
        None: Forecasts, cell order, rejected mass and paths remain exact while completed cells avoid redundant assessment.
    """
    motion = canonical_round(start=180.123)
    config = MeshConfig(initial_cells=1, new_points_per_update=32, max_points=128, max_cells=32, horizon=120, refinement=refinement)
    original_assess = mesh_module._assess
    calls = [0]

    def assess(cell: _Cell, observed: NDArray[np.float64]) -> _Assessment:
        """
        Count actual logical assessments without changing any physical or observation inputs.

        Args:
            cell (_Cell): Original or newly split prior cell.
            observed (NDArray[np.float64]): Unchanged visible prefix.

        Returns:
            _Assessment: Exact original assessment result.
        """
        calls[0] += 1
        return original_assess(cell, observed)

    monkeypatch.setattr(mesh_module, "_assess", assess)
    optimized = AdaptiveStartMesh(motion.board, config=config)
    reference = AdaptiveStartMesh(motion.board, config=config)
    if unfinished_prelude:
        assert optimized.update(motion, 2, budget_seconds=0, clock=lambda: 0) == reference.update(
            motion, 2, budget_seconds=0, clock=lambda: 0
        )
    calls[0] = 0
    actual = tuple(optimized.update(motion, frame) for frame in (2, 3, 10, 30, 50))
    optimized_count = calls[0]
    calls[0] = 0

    # This gate only selects the full-refresh branch in eager mode; native integration and assessment remain unmodified.
    with monkeypatch.context() as baseline:
        baseline.setattr(mesh_module._Cell, "finished", property(lambda cell: False))
        expected = tuple(reference.update(motion, frame) for frame in (2, 3, 10, 30, 50))
    assert actual == expected
    assert optimized.cells() == reference.cells()
    assert optimized.particle_paths() == reference.particle_paths()
    assert optimized_count < calls[0]


def test_finer_launch_history_reweights_all_initial_paths_causally_and_retains_unknown_mass() -> None:
    """
    Compare the full finer grid with an independent weighted-prefix oracle, including empty and singleton support.

    Returns:
        None: Original weights remain unchanged, future edits cannot change earlier forecasts and unfinished mass is conserved.
    """
    motion = canonical_round(start=180.123)
    positions = tuple((item.x, item.y) for item in motion.samples[:61])
    mismatched = (*positions[:4], (positions[4][0] + 1, positions[4][1]), *positions[5:])
    paths = (
        MeshParticlePath(180.1, 0.2, positions, motion.board.width / 4),
        MeshParticlePath(180.2, 0.3, mismatched, motion.board.width * 3 / 4),
        MeshParticlePath(180.3, 0.5, positions[:40], None),
    )
    forecasts = launch_history_forecasts(paths, motion, (2, 4, 50))
    assert [item.matching for item in forecasts] == [3, 2, 1]
    assert forecasts[0].probability_right == pytest.approx(0.55)
    assert forecasts[1].probability_right == pytest.approx(5 / 14)
    assert forecasts[2].probability_right == 0
    assert [item.unresolved_mass for item in forecasts] == pytest.approx([0.5, 5 / 7, 0])
    assert all(math.fsum(point.weight for point in item.landings) + item.unresolved_mass == pytest.approx(1) for item in forecasts)
    changed = evolve(motion, samples=tuple(item if item.frame <= 10 else evolve(item, x=item.x + 5) for item in motion.samples))
    assert launch_history_forecasts(paths, changed, (2, 4)) == forecasts[:2]
    assert launch_history_forecasts(paths, changed, (50,))[0].matching == 0
    empty = launch_history_forecasts((), motion, (2,))[0]
    assert empty.matching == empty.samples == 0 and empty.probability_right is None and empty.unresolved_mass == 1
    assert tuple(item.weight for item in paths) == (0.2, 0.3, 0.5)
    assert paths[0].positions == positions
    with pytest.raises(ValueError, match="causal"):
        launch_history_forecasts(paths, motion, (4, 2))
    with pytest.raises(ValueError, match="normalized"):
        launch_history_forecasts((evolve(paths[0], weight=-1),), motion, (2,))
