"""
Verify causal stopping, market-window truncation and fixed purchase gates using synthetic inputs only.
"""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest
import torch
from attrs import evolve
from bouncemarket.game import automation, timing
from bouncemarket.game.automation import AutomaticBuyer
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.game.purchase import PurchasePolicy, choose_purchase
from bouncemarket.game.timing import TimingSettings, WithinRoundTiming, load_timing_settings, waiting_value
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.network import PathClassifier
from bouncemarket.learning.opportunities import projected_probabilities
from bouncemarket.physics.opportunities import OpenMarketPath, OpportunityProjection, ProjectionSettings, project_market_paths
from bouncemarket.physics.server.records import ServerState
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue, neural_method
from hypothesis import given
from hypothesis import strategies as st

from tests.support import analytic_round, canonical_round


def test_stopping_value_uses_first_crossing_and_charges_missed_windows() -> None:
    """
    Disprove hindsight-maximum scoring and selection that silently drops missed or unresolved members.

    Returns:
        None: A first crossing scores 0.91, closed misses score zero, and unknown tails retain their full unresolved weight.
    """
    first = waiting_value(((0.91, 0.99), (0.7, 0.91)), (True, True), 0.9)
    assert first.lower == first.upper == pytest.approx(0.91)
    assert first.mean_wait_frames == 1.5 and first.reached_members == 2
    incomplete = waiting_value(((0.95,), (0.7,), ()), (True, True, False), 0.9)
    assert incomplete.lower == pytest.approx(0.95 / 3)
    assert incomplete.upper == pytest.approx(1.95 / 3) and incomplete.reached_members == 1


@given(st.lists(st.floats(min_value=0, max_value=1, allow_nan=False, allow_infinity=False), max_size=30))
def test_resolving_an_unreached_tail_preserves_lower_and_reduces_upper(values: list[float]) -> None:
    """
    Keep stopping ranges deterministic and ordered across generated probability paths.

    Args:
        values (list[float]): Arbitrary finite prefix values, preserved by the pure calculation.

    Returns:
        None: Closure cannot improve the lower value or widen the range, and repeated evaluation is identical.
    """
    original = values.copy()
    paths = (tuple(values),)
    partial = waiting_value(paths, (False,), 0.9)
    complete = waiting_value(paths, (True,), 0.9)
    assert 0 <= partial.lower <= partial.upper <= 1
    assert partial.lower == complete.lower and complete.upper <= partial.upper
    assert waiting_value(paths, (False,), 0.9) == partial and values == original


def test_projection_excludes_future_samples_outcomes_and_receipts() -> None:
    """
    Preserve identical continuations after changing every excluded input beyond the announced cutoff.

    Returns:
        None: Explicit seeds and work budgets replay exactly without mutating either observed record.
    """
    trajectory = analytic_round()
    changed = evolve(
        trajectory,
        samples=tuple(evolve(sample, x=199.0, y=101.0) if sample.frame > 10 else sample for sample in trajectory.samples),
        complete=False,
        outcome="right",
        result_added=False,
        incomplete_reason="Excluded future evidence",
    )
    settings = ProjectionSettings(members=3, horizon_frames=60, native_steps=192, seconds=1)
    first = project_market_paths(trajectory, 10, settings, seed=19, clock=lambda: 0)
    second = project_market_paths(changed, 10, settings, seed=19, clock=lambda: 0)
    assert first == second and first.native_steps == settings.native_steps and len(first.paths) == 3
    assert trajectory.complete and trajectory.samples[11].x != changed.samples[11].x
    assert any(not path.closed for path in first.paths)
    with pytest.raises(ValueError, match="public 60 Hz"):
        project_market_paths(evolve(trajectory, fps=120), 10, settings, seed=19, clock=lambda: 0)


def test_projection_trims_the_twelve_frame_close_buffer_and_retains_zero_work_members() -> None:
    """
    Remove all modeled observations at or after close, including the unknown trailing buffer on budget exhaustion.

    Returns:
        None: Known windows exclude close and later samples; early budget expiry preserves every unresolved member.
    """
    trajectory = analytic_round()
    settings = ProjectionSettings(members=2, native_steps=4096, seconds=1)
    complete = project_market_paths(trajectory, 10, settings, seed=29, clock=lambda: 0)
    assert all(path.closed and path.close_after_frames is not None for path in complete.paths)
    for path in complete.paths:
        assert path.close_after_frames is not None
        assert len(path.states) == max(0, path.close_after_frames - 1)
        assert all(state.y < trajectory.board.last_row_y for state in path.states)
    ticks = iter((0.0, 2.0, 2.0))
    expired = project_market_paths(trajectory, 10, settings, seed=29, clock=lambda: next(ticks))
    assert expired.native_steps == 0 and len(expired.paths) == 2
    assert all(path.states == () and not path.closed for path in expired.paths)


def test_projected_nn_matches_actual_rounded_position_features() -> None:
    """
    Use the resident exact position weights and source rounding rather than a separate fitted timing model.

    Returns:
        None: Batched projected probabilities equal the current feature contract and leave every tensor unchanged.
    """
    method = neural_method(None, key="test")
    model = method.position_model
    assert model is not None
    weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    trajectory = analytic_round()
    state = ServerState(40.049, 3.051, 10, 30)
    projection = OpportunityProjection((OpenMarketPath((state,), True, 2), OpenMarketPath((), False, None)), 4, 0)
    result = projected_probabilities(model, trajectory.board, projection)
    observed = evolve(
        trajectory, samples=(evolve(trajectory.samples[0], x=40.0, y=3.1),), complete=False, incomplete_reason="Synthetic measured point"
    )
    assert result[0][0] == pytest.approx(method.predict(observed, 0).probability_right, abs=1e-7)
    assert result[1] == () and all(torch.equal(model.state_dict()[name], value) for name, value in weights.items())


@pytest.mark.parametrize("close_after", [120, 10])
def test_timing_waits_for_causal_threshold_or_uses_the_close_guard(monkeypatch: pytest.MonkeyPatch, close_after: int) -> None:
    """
    Wait only when an executable first-crossing policy improves current confidence and closure leaves time.

    Args:
        monkeypatch (pytest.MonkeyPatch): Controlled conditional physics and NN outputs, without transport or training.
        close_after (int): Distant modeled close or a close within the default quarter-second guard.

    Returns:
        None: The future peak remains diagnostic; a fresh observed threshold crossing or close margin permits buying.
    """
    model = PathClassifier(19)
    method = ForecastMethod("fixed", lambda item, frame: ForecastValue(0.8), (), (), "synthetic", "fixed", "Fixed", position_model=model)
    projected = OpportunityProjection((OpenMarketPath((), True, close_after),) * 2, 64, 0.001)
    monkeypatch.setattr(timing, "project_market_paths", lambda *args, **kwargs: projected)
    monkeypatch.setattr(timing, "projected_probabilities", lambda *args: ((0.9, 0.99), (0.9, 0.99)))
    controller = WithinRoundTiming(TimingSettings(), lambda: 0)
    policy = PurchasePolicy(min_win_probability=0.7)
    choice = choose_purchase(0.2, 0.8, 0.7, 0.3, policy, 0.1, None, prefer_probability=True)
    assert choice is not None
    first = controller.decide(analytic_round(), 10, method, choice, policy, 0.1, 0.7, 0.3, None, force_minimum=False)
    assert first.action == ("wait" if close_after == 120 else "buy")
    assert first.reason == ("better_conditional_threshold" if close_after == 120 else "close_guard")
    assert first.peak_lower == pytest.approx(0.99) and first.threshold is not None
    assert controller.projections == 1
    current = evolve(choice, probability=first.threshold)
    next_frame = controller.decide(analytic_round(), 11, method, current, policy, 0.1, 0.7, 0.3, None, force_minimum=False)
    assert next_frame.action == "buy" and next_frame.reason == "threshold_reached" and controller.projections == 1


def test_unfinished_or_missed_paths_cannot_manufacture_a_better_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep unfavorable and unfinished hypotheses in the denominator rather than selecting only successful peaks.

    Args:
        monkeypatch (pytest.MonkeyPatch): One successful path, one closed miss and one unfinished member.

    Returns:
        None: Known current confidence beats the resolved waiting value even though one projected peak is higher.
    """
    method = ForecastMethod(
        "fixed", lambda item, frame: ForecastValue(0.8), (), (), "synthetic", "fixed", "Fixed", position_model=PathClassifier(19)
    )
    projection = OpportunityProjection(
        (OpenMarketPath((), True, 120), OpenMarketPath((), True, 120), OpenMarketPath((), False, None)), 64, 0
    )
    monkeypatch.setattr(timing, "project_market_paths", lambda *args, **kwargs: projection)
    monkeypatch.setattr(timing, "projected_probabilities", lambda *args: ((0.99,), (0.6,), ()))
    controller = WithinRoundTiming(TimingSettings(), lambda: 0)
    policy = PurchasePolicy(min_win_probability=0.7)
    choice = choose_purchase(0.2, 0.8, 0.7, 0.3, policy, 0.1, None)
    assert choice is not None
    decision = controller.decide(analytic_round(), 10, method, choice, policy, 0.1, 0.7, 0.3, None, force_minimum=False)
    assert decision.action == "buy" and decision.waiting_lower == pytest.approx(0.99 / 3)
    assert decision.waiting_upper == pytest.approx(1.99 / 3) and decision.members == 3


def test_unresolved_future_cannot_trigger_an_early_forced_purchase(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve uncertainty when an unfinished ensemble has not established the best executable stopping rule.

    Args:
        monkeypatch (pytest.MonkeyPatch): Six low-confidence crossings and two unresolved members before a distant close.

    Returns:
        None: Neither the initial decision nor a cached crossing turns unknown future value into a forced purchase.
    """
    method = ForecastMethod(
        "fixed", lambda item, frame: ForecastValue(0.5096), (), (), "synthetic", "fixed", "Fixed", position_model=PathClassifier(19)
    )
    projection = OpportunityProjection((OpenMarketPath((), False, None),) * 8, 64, 0)
    monkeypatch.setattr(timing, "project_market_paths", lambda *args, **kwargs: projection)
    monkeypatch.setattr(timing, "projected_probabilities", lambda *args: ((0.52,),) * 6 + ((), ()))
    controller = WithinRoundTiming(TimingSettings(), lambda: 0)
    policy = PurchasePolicy(min_win_probability=0.88, min_points_per_round=1)
    choice = choose_purchase(0.4904, 0.5096, 0.52, 0.52, policy, 0.01, None, force_minimum=True, prefer_probability=True)
    assert choice is not None
    first = controller.decide(analytic_round(), 10, method, choice, policy, 0.01, 0.52, 0.52, None, force_minimum=True)
    assert first.action == "wait" and first.reason == "unresolved_continuation"
    assert first.waiting_lower == pytest.approx(0.39) and first.waiting_upper == pytest.approx(0.64)
    assert first.continuation_upper == 1 and not first.threshold_active
    next_choice = choose_purchase(0.4, 0.6, 0.52, 0.52, policy, 0.01, None, force_minimum=True, prefer_probability=True)
    assert next_choice is not None
    second = controller.decide(analytic_round(), 11, method, next_choice, policy, 0.01, 0.52, 0.52, None, force_minimum=True)
    assert second.action == "wait" and second.reused_projection and controller.projections == 1


def test_stopping_threshold_can_be_below_current_confidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Compare every eligible stopping threshold even when its expected overshoot improves on a higher current confidence.

    Args:
        monkeypatch (pytest.MonkeyPatch): Two complete first-step opportunities at confidence 0.99 and 0.79.

    Returns:
        None: The executable 0.79 threshold has mean confidence 0.89 and beats buying the current 0.80 share.
    """
    method = ForecastMethod(
        "fixed", lambda item, frame: ForecastValue(0.8), (), (), "synthetic", "fixed", "Fixed", position_model=PathClassifier(19)
    )
    projection = OpportunityProjection((OpenMarketPath((), True, 120),) * 2, 64, 0)
    monkeypatch.setattr(timing, "project_market_paths", lambda *args, **kwargs: projection)
    monkeypatch.setattr(timing, "projected_probabilities", lambda *args: ((0.99,), (0.79,)))
    controller = WithinRoundTiming(TimingSettings(), lambda: 0)
    policy = PurchasePolicy(min_win_probability=0.7)
    choice = choose_purchase(0.2, 0.8, 0.7, 0.3, policy, 0.01, None, prefer_probability=True)
    assert choice is not None
    decision = controller.decide(analytic_round(), 10, method, choice, policy, 0.01, 0.7, 0.3, None, force_minimum=False)
    assert decision.action == "wait" and decision.waiting_lower == pytest.approx(0.89)
    assert decision.threshold is not None and decision.threshold <= 0.79
    assert decision.continuation_upper == pytest.approx(0.89) and decision.threshold_active


def test_fresh_confidence_can_beat_cached_waiting_value_before_the_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Recompare current confidence with a cached policy's missed-window-adjusted value on every observed frame.

    Args:
        monkeypatch (pytest.MonkeyPatch): Nine threshold hits and one complete miss under the same fixed quotes.

    Returns:
        None: A fresh 0.90 opportunity beats the 0.891 waiting value before the selected 0.99 threshold is reached.
    """
    method = ForecastMethod(
        "fixed", lambda item, frame: ForecastValue(0.8), (), (), "synthetic", "fixed", "Fixed", position_model=PathClassifier(19)
    )
    projection = OpportunityProjection((OpenMarketPath((), True, 120),) * 10, 64, 0)
    monkeypatch.setattr(timing, "project_market_paths", lambda *args, **kwargs: projection)
    monkeypatch.setattr(timing, "projected_probabilities", lambda *args: ((0.99,),) * 9 + ((0.7,),))
    controller = WithinRoundTiming(TimingSettings(), lambda: 0)
    policy = PurchasePolicy(min_win_probability=0.8)
    choice = choose_purchase(0.2, 0.8, 0.7, 0.3, policy, 0.1, None)
    assert choice is not None
    first = controller.decide(analytic_round(), 10, method, choice, policy, 0.1, 0.7, 0.3, None, force_minimum=False)
    assert first.action == "wait" and first.threshold == 0.99 and first.waiting_lower == pytest.approx(0.891)
    second = controller.decide(
        analytic_round(), 11, method, evolve(choice, probability=0.9), policy, 0.1, 0.7, 0.3, None, force_minimum=False
    )
    assert second.action == "buy" and second.reason == "current_opportunity"
    assert second.reused_projection and second.projection_frame == 10 and controller.projections == 1


def test_timing_grid_includes_qualifying_sides_below_one_half(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve a cheaper qualifying side when the more likely side fails the unchanged price ceiling.

    Args:
        monkeypatch (pytest.MonkeyPatch): Future right confidence 0.6, leaving a qualifying left confidence of 0.4.

    Returns:
        None: Timing can wait for the eligible side to improve from 0.2 to 0.4 without admitting the overpriced side.
    """
    method = ForecastMethod(
        "fixed", lambda item, frame: ForecastValue(0.8), (), (), "synthetic", "fixed", "Fixed", position_model=PathClassifier(19)
    )
    projection = OpportunityProjection((OpenMarketPath((), True, 120),), 64, 0)
    monkeypatch.setattr(timing, "project_market_paths", lambda *args, **kwargs: projection)
    monkeypatch.setattr(timing, "projected_probabilities", lambda *args: ((0.6,),))
    controller = WithinRoundTiming(TimingSettings(), lambda: 0)
    policy = PurchasePolicy(max_share_price=0.5)
    choice = choose_purchase(0.2, 0.8, 0.1, 0.9, policy, 0.05, None, prefer_probability=True)
    assert choice is not None and choice.side == "left"
    decision = controller.decide(analytic_round(), 10, method, choice, policy, 0.05, 0.1, 0.9, None, force_minimum=False)
    assert decision.action == "wait" and decision.threshold is not None and 0.2 < decision.threshold <= 0.4


def test_real_resident_model_and_physics_replay_never_cross_order_or_future_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exercise the complete timed paper buyer on a source-matched synthetic drop with the packaged model.

    Args:
        monkeypatch (pytest.MonkeyPatch): Forbidden transport boundary, without replacing physics or NN inference.

    Returns:
        None: Every attempted share retains its actual causal confidence and immutable filters within the configured caps.
    """
    monkeypatch.setattr(automation, "buy_share", lambda *args, **kwargs: pytest.fail("Offline replay reached order transport"))
    trajectory = canonical_round()
    method = neural_method(None, key="test")
    stream = StringIO()
    controller = WithinRoundTiming(TimingSettings(), lambda: 0)
    policy = PurchasePolicy(shares_per_round=2, min_win_probability=0.7)
    buyer = AutomaticBuyer(
        PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001"),
        method,
        2,
        2,
        policy=policy,
        timing=controller,
        dry_run=True,
        stream=stream,
    )
    crossing = next(sample.frame for sample in trajectory.samples if round(sample.y, 1) > trajectory.board.last_row_y)
    close = max(0, crossing - 12)
    for sample in trajectory.samples:
        if sample.frame >= close:
            break
        buyer.observe(trajectory, sample.frame, GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.1, 0.1)))
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    attempts = [event for event in events if event["event"] == "hypothetical_order_attempt"]
    assert attempts and len(attempts) <= 2 and buyer.policy == policy and buyer.minimum_edge == 0.05
    for event in attempts:
        assert event["probability_right"] == method.predict(trajectory, event["frame"]).probability_right
        assert event["timing"]["current_probability"] == event["modeled_win_probability"]
    assert controller.projections > 0


def test_minimum_spending_and_caps_still_own_timed_paper_orders(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exercise a timed minimum with current confidence below the fixed floor and every transport call forbidden.

    Args:
        monkeypatch (pytest.MonkeyPatch): Deterministic waiting then close-guard decisions and forbidden live transport.

    Returns:
        None: Timing delays the forced share, price filters remain active, and the per-drop cap prevents another request.
    """
    method = ForecastMethod(
        "fixed", lambda item, frame: ForecastValue(0.6), (), (), "synthetic", "fixed", "Fixed", position_model=PathClassifier(19)
    )
    controller = WithinRoundTiming(TimingSettings(), lambda: 0)
    monkeypatch.setattr(
        WithinRoundTiming,
        "decide",
        lambda self, trajectory, frame, *args, **kwargs: timing.TimingDecision("wait" if frame == 10 else "buy", "synthetic", 0.6),
    )
    monkeypatch.setattr(automation, "buy_share", lambda *args, **kwargs: pytest.fail("A paper order reached live transport"))
    stream = StringIO()
    policy = PurchasePolicy(shares_per_round=1, max_share_price=0.7, min_win_probability=0.88, min_points_per_round=0.5)
    buyer = AutomaticBuyer(
        PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001"),
        method,
        3,
        3,
        policy=policy,
        timing=controller,
        dry_run=True,
        stream=stream,
    )
    trajectory = analytic_round()
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.8, 0.8))
    buyer.observe(trajectory, 9, state)
    assert buyer.orders == 0 and stream.getvalue() == ""
    state = evolve(state, costs=MarketPrices(0.6, 0.6))
    buyer.observe(trajectory, 10, state)
    assert buyer.orders == 0
    buyer.observe(trajectory, 11, state)
    buyer.observe(trajectory, 12, state)
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    attempts = [event for event in events if event["event"] == "hypothetical_order_attempt"]
    assert buyer.orders == len(attempts) == 1 and attempts[0]["frame"] == 11 and attempts[0]["forced_minimum"]
    assert attempts[0]["modeled_win_probability"] == 0.6 and buyer.policy == policy and buyer.minimum_edge == 0.05


def test_timing_settings_reject_legacy_groups_and_preserve_the_file(tmp_path: Path) -> None:
    """
    Require an explicit new grouped configuration rather than silently reinterpreting learned-filter settings.

    Args:
        tmp_path (Path): Owned synthetic settings files.

    Returns:
        None: Legacy input fails unchanged; valid grouped defaults structure through the named types.
    """
    path = tmp_path / "settings.json"
    legacy = b'{"objective": {}, "search": {}}\n'
    path.write_bytes(legacy)
    with pytest.raises(ValueError, match="legacy objective/search"):
        load_timing_settings(path)
    assert path.read_bytes() == legacy
    path.write_text('{"projection": {"members": 3}, "decision": {"minimum_gain": 0.01}}')
    settings = load_timing_settings(path)
    assert settings.projection.members == 3 and settings.decision.minimum_gain == 0.01
    with pytest.raises(ValueError, match="position-only"):
        projected_probabilities(PathClassifier(19, FeatureSpec("velocity")), analytic_round().board, OpportunityProjection((), 0, 0))
