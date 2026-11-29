"""
Exercise native contact reconstruction and causal finite-hypothesis refinement with independent numerical checks.
"""

from __future__ import annotations

import math

import pytest
from attrs import evolve
from bouncemarket.game.board import Board
from bouncemarket.physics.calibration.contact_windows import _affine_clearance, _trial, window_hypotheses
from bouncemarket.physics.server.hypotheses import HypothesisSettings, SequentialHypotheses
from bouncemarket.physics.server.records import ServerParameters, ServerState
from bouncemarket.physics.server.solver import ServerRollout
from bouncemarket.trajectories.records import Sample, Trajectory


def _wall_window(restitution: float, vx: float, *, digits: int = 1) -> Trajectory:
    """
    Construct rounded isolated-wall observations with an analytically known native restitution.

    Args:
        restitution (float): Known physical wall coefficient.
        vx (float): Incoming horizontal speed.
        digits (int): Decimal coordinate precision for measurement-sensitivity controls.

    Returns:
        Trajectory: Incomplete synthetic position-only window, without settlement information.
    """
    board = Board(200, 400, 2, 1, 350, (), 0, 5)
    cursor = ServerRollout.from_state(board, ServerState(12.123, 100.123, vx, 80.321), ServerParameters(restitution=restitution), frames=30)
    cursor.advance(120)
    samples = tuple(Sample(index, round(state.x, digits), round(state.y, digits)) for index, state in enumerate(cursor.states))
    return Trajectory("native-wall", "synthetic", board, samples, incomplete_reason="Position-only isolated wall fixture")


@pytest.mark.parametrize("restitution", (0.72, 0.85, 0.97))
@pytest.mark.parametrize("vx", (-111.0, -137.0, -173.0))
def test_contact_reconstruction_recovers_native_wall_coefficient(restitution: float, vx: float) -> None:
    """
    Recover passive restitution from rounded positions while retaining distinct initial-state alternatives.

    Args:
        restitution (float): Independently known scalar coefficient.
        vx (float): Incoming speed varying the native collision phase.

    Returns:
        None: Native timing and gravity alignment recover the known coefficient within finite rounding sensitivity.
    """
    trajectory = _wall_window(restitution, vx)
    frame = math.ceil((12.123 - 2) / -vx * 60) - 1
    window = window_hypotheses(trajectory, frame, "wall:left")
    assert window.attempted >= 9 and window.hypotheses
    best = window.hypotheses[0]
    assert best.position_mse < window.quantization**2
    assert min(abs(item.restitution - restitution) for item in window.hypotheses) < 0.02
    assert best.incoming == pytest.approx(-vx, abs=6.01)
    assert all(item.state.vx < 0 and item.contact_step <= 8 for item in window.hypotheses)
    for item in window.hypotheses:
        if item.lower is not None and item.upper is not None:
            middle = (item.lower + item.upper) / 2
            assert all(
                abs(a + b * middle - target) <= 0.05000001 for a, b, target in zip(item.intercept, item.slope, window.target, strict=True)
            )

    # Finer independent measurements must identify the known coefficient more closely, rather than inheriting the old secant bias.
    precise = window_hypotheses(_wall_window(restitution, vx, digits=4), frame, "wall:left", quantization=0.0001)
    assert precise.hypotheses
    assert min(abs(item.restitution - restitution) for item in precise.hypotheses) < 0.0001


def test_contact_reconstruction_preserves_mismatch_and_repeated_contact_failures() -> None:
    """
    Retain inconsistent post-positions as mismatch evidence rather than inventing a passive measurement target.

    Returns:
        None: Impossible observations and wrong geometric identities cannot become supported reconstructions.
    """
    trajectory = _wall_window(0.85, -137)
    samples = tuple(evolve(sample, x=sample.x + 5) if sample.frame >= 6 else sample for sample in trajectory.samples)
    mismatch = window_hypotheses(evolve(trajectory, samples=samples), 4, "wall:left")
    assert not mismatch.hypotheses or all(item.lower is None for item in mismatch.hypotheses)
    assert not window_hypotheses(trajectory, 4, "pin:0").hypotheses


def test_affine_guard_detects_an_intermediate_coefficient_collision() -> None:
    """
    Detect a narrow collision branch missed by three restitution probes.

    Returns:
        None: Continuous affine position-segment clearance rejects a branch whose endpoint and midpoint trials look isolated.
    """
    step = 12
    pin_x = 0.5 + 0.775 * 600 * (step - 1) / 240
    pin_y = 50.1 + 400 * step / 240 + 0.5 * 400 * (step / 240) * ((step + 1) / 240)
    board = Board(200, 400, 0.5, 0.1, 350, ((pin_x, pin_y),), 0, 5)
    state = ServerState(1, 50, -600, 400)
    low, mid, high = (_trial(board, state, value) for value in (0.7, 0.85, 1.0))
    assert len(low.contacts) == len(mid.contacts) == len(high.contacts) == 1
    assert low.contacts[0] == mid.contacts[0] == high.contacts[0]
    assert len(_trial(board, state, 0.775).contacts) > 1
    assert not _affine_clearance(board, low, high, mid.contacts[0])


def test_hypotheses_are_causal_memoized_and_contradictions_are_absorbing() -> None:
    """
    Keep one issued result per prefix while excluding future coordinates, outcomes and repeated compute.

    Returns:
        None: Future changes do not alter forecasts, immutable prefixes are enforced and contradictory candidates are pruned.
    """
    trajectory = _wall_window(0.85, -137)
    ticks = [0.0]

    def clock() -> float:
        """
        Advance a deterministic cooperative scheduling clock.

        Returns:
            float: Monotonic synthetic seconds, independent of wall-clock scheduling.
        """
        ticks[0] += 0.0001
        return ticks[0]

    predictor = SequentialHypotheses(trajectory.board, HypothesisSettings(candidates=8, horizon=120, tolerance=0.3))
    first = predictor.update(trajectory, 3, budget_seconds=0.1, clock=clock)
    assert first.native_steps > 0 and first.anchor_frame == 2
    future = evolve(
        trajectory, samples=tuple(evolve(sample, x=sample.x + 90) if sample.frame > 3 else sample for sample in trajectory.samples)
    )
    assert predictor.update(future, 3, budget_seconds=0.1, clock=clock) is first
    contradicted = predictor.update(future, 12, budget_seconds=0.1, clock=clock)
    assert contradicted.probability_right is None and contradicted.rejected == 8
    assert predictor.update(future, 13, budget_seconds=0.1, clock=clock).compatible == 0
    changed = evolve(trajectory, samples=(evolve(trajectory.samples[0], x=30), *trajectory.samples[1:]))
    with pytest.raises(ValueError, match="rewritten"):
        predictor.update(changed, 14, budget_seconds=0.1, clock=clock)
    with pytest.raises(ValueError, match="immutable"):
        predictor.update(evolve(trajectory, round_id="another-drop"), 14, budget_seconds=0.1, clock=clock)
