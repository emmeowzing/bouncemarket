"""
Verify investor loss, shared live predicates, causal neural proposals and owned runtime cancellation.
"""

from __future__ import annotations

import io
import math
from concurrent.futures import CancelledError, Future
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

import pytest
import torch
from attrs import evolve
from bouncemarket.learning.tuning.neural import LossSurrogate, propose_controls
from bouncemarket.learning.tuning.portfolio import advance, replay
from bouncemarket.learning.tuning.records import (
    ObjectiveSettings,
    PaperState,
    ParameterBounds,
    PolicyParameters,
    QuoteRound,
    SearchSettings,
    TunerSettings,
)
from bouncemarket.learning.tuning.runtime import RuntimePolicyTuner, load_tuner_settings, parameters_digest
from bouncemarket.studies.live.market import MarketQuote
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue

from tests.support import analytic_round
from tests.support import tuning_round as _round

if TYPE_CHECKING:
    from bouncemarket.learning.tuning.records import TuningProposal


def _settings() -> TunerSettings:
    """
    Declare a small deterministic fit and explicit unstressed test arithmetic.

    Returns:
        TunerSettings: Eight-drop training/validation window and bounded optimizer.
    """
    return TunerSettings(
        ObjectiveSettings(cost_reserve=0.0, completion_delay=0.0),
        SearchSettings(window=8, warmup=8, validation=2, every=2, probes=16, epochs=12, gradient_steps=8),
    )


def test_investor_loss_matches_analytic_capital_arithmetic() -> None:
    """
    Verify growth, settled drawdown and downside against an independent one-loss calculation.

    Returns:
        None: Loss components and both return denominators match their declared units.
    """
    settings = _settings()
    path = replay(
        (_round(0, won=False, cost=0.5),), PolicyParameters(), settings.objective, shares_per_round=1, max_shares=10, max_points=10
    )
    score = path.score
    assert score.capital_roi == pytest.approx(-0.05)
    assert score.return_on_cost == -1
    assert score.maximum_drawdown == pytest.approx(0.05)
    assert score.downside_mean == pytest.approx(0.05**2)
    assert score.mean_log_growth == pytest.approx(math.log(0.95))
    assert score.loss == pytest.approx(-math.log(0.95) + 0.1 * 0.05**2 + 0.05**2)
    cash = replay(
        (_round(0),), PolicyParameters(), settings.objective, shares_per_round=1, max_shares=10, max_points=10, active=False
    ).score
    assert cash.loss == 0 and cash.capital_roi == 0 and cash.return_on_cost is None


def test_whole_bankroll_objective_does_not_game_spent_points_ratio() -> None:
    """
    Prefer greater total profitable capital growth over a tiny-outlay strategy's larger ROI percentage.

    Returns:
        None: The economic objective and spent-points ratio deliberately rank the controlled paths differently.
    """
    observations = (_round(0, cost=0.01), _round(1, cost=0.2), _round(2, cost=0.2))
    objective = _settings().objective
    tiny = replay(observations, PolicyParameters(max_share_price=0.05), objective, shares_per_round=1, max_shares=10, max_points=10).score
    growth = replay(observations, PolicyParameters(), objective, shares_per_round=1, max_shares=10, max_points=10).score
    assert tiny.return_on_cost is not None and growth.return_on_cost is not None
    assert tiny.loss is not None and growth.loss is not None
    assert tiny.return_on_cost > growth.return_on_cost
    assert tiny.capital_roi < growth.capital_roi and tiny.loss > growth.loss


def test_shadow_reserves_cooldown_fresh_frames_and_cash_before_payout() -> None:
    """
    Preserve budget reservations and completion-time cooldown without borrowing the later winning payout.

    Returns:
        None: Duplicate frames, insufficient cash and spent run reservations cannot create extra paper shares.
    """
    observation = _round(0, cost=0.3)
    observation = evolve(observation, quotes=(observation.quotes[0], observation.quotes[0], *observation.quotes[1:]))
    objective = ObjectiveSettings(initial_points=1, cost_reserve=0.1, completion_delay=0.1)
    controls = PolicyParameters(bet_interval=0.5)
    step, state = advance(observation, controls, PaperState(1, 1), objective, shares_per_round=3, max_shares=3, max_points=3)
    assert step.trades == 2 and step.spent == pytest.approx(0.8)
    assert state.reserved == 2 and state.last_finished == pytest.approx(0.9)
    second, state = advance(_round(1), controls, state, objective, shares_per_round=3, max_shares=3, max_points=3)
    assert second.trades == 1 and state.reserved == 3
    no_cash, _ = advance(
        _round(0, cost=0.6), PolicyParameters(), PaperState(1, 1), objective, shares_per_round=3, max_shares=100, max_points=100
    )
    assert no_cash.trades == 1


def test_spending_floor_rejects_a_cash_optimum_that_evades_its_target() -> None:
    """
    Reject a lower-loss zero-trade proposal when stricter price filters evade an immutable spending target.

    Returns:
        None: The candidate's one-point validation shortfall prevents adoption despite its lower investor loss.
    """
    rows = tuple(
        evolve(
            row,
            quotes=tuple(evolve(quote, left_cost=0.95, right_cost=0.95) for quote in row.quotes),
        )
        for row in (_round(index, won=False) for index in range(8))
    )
    start = PolicyParameters(min_win_probability=0.88, min_edge=0.01)
    result = propose_controls(
        rows,
        start,
        start,
        _settings(),
        None,
        generation=1,
        shares_per_round=3,
        max_shares=100,
        max_points=100,
        min_points_per_round=0.5,
        method="grid",
    )
    assert result.validation.loss is not None and result.reference.loss is not None
    assert result.validation.loss < result.reference.loss
    assert result.validation.trades == 0
    assert result.reference.minimum_spending_shortfall == 0
    assert result.validation.minimum_spending_shortfall == 1
    assert not result.accepted and result.selected == start and result.min_points_per_round == 0.5


def test_neural_training_excludes_validation_labels_and_is_reproducible() -> None:
    """
    Flip held-out labels and require unchanged sampled training scores and fitted neural weights.

    Returns:
        None: Validation can affect adoption but cannot enter the surrogate fit or its initialization.
    """
    settings, start = _settings(), PolicyParameters(min_win_probability=0.6, min_edge=0.2, max_share_price=0.7, bet_interval=1)
    rows = tuple(_round(index, won=index % 3 != 0, cost=0.2 + index * 0.02) for index in range(8))
    initial = LossSurrogate(settings.search.seed).export()
    first = propose_controls(rows, start, start, settings, initial, generation=1, shares_per_round=2, max_shares=100, max_points=100)
    flipped = (*rows[:-2], *(evolve(item, outcome_right=not item.outcome_right) for item in rows[-2:]))
    second = propose_controls(flipped, start, start, settings, initial, generation=1, shares_per_round=2, max_shares=100, max_points=100)
    assert first.training == second.training and first.weights == second.weights and first.fit_mse == second.fit_mse
    assert first == propose_controls(
        rows, start, start, settings, initial, generation=1, shares_per_round=2, max_shares=100, max_points=100
    )
    assert first.validation_ids == tuple(item.round_id for item in rows[-2:])
    assert all(point.score.rounds == 6 for point in first.training)
    bounds = ParameterBounds.from_start(start)
    assert all(
        abs(left - right) <= settings.search.trust_radius + 1e-12
        for left, right in zip(bounds.encode(first.proposed), bounds.encode(start), strict=True)
    )


def test_nn_initialization_preserves_global_random_state_and_exact_start() -> None:
    """
    Isolate secondary initialization from the outcome model's RNG and preserve valid CLI edge cases.

    Returns:
        None: Parameter encoding round-trips and network export use no process-global randomness.
    """
    state = torch.random.get_rng_state().clone()
    model = LossSurrogate(7)
    assert torch.equal(state, torch.random.get_rng_state())
    assert model.export() == LossSurrogate(99, model.export()).export()
    for start in (PolicyParameters(), PolicyParameters(1, 1e-8, 2, 100, 0.5)):
        bounds = ParameterBounds.from_start(start)
        assert bounds.decode(bounds.encode(start)) == start


def test_continued_learning_rebases_normalization_without_changing_economic_prediction() -> None:
    """
    Preserve physical economic predictions while changing the next fitting window's target units.

    Returns:
        None: Continued neural weights retain their economic meaning before new optimizer updates.
    """
    model = LossSurrogate(7)
    coordinates = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.1]], dtype=torch.float64)
    before = model.forward(coordinates).detach() * 0.02 + 0.1
    model.renormalize(0.1, 0.02, -0.05, 0.004)
    after = model.forward(coordinates).detach() * 0.004 - 0.05
    assert torch.allclose(before, after, atol=1e-12, rtol=0)


def test_cancelled_search_and_unsafe_configuration_are_explicit(tmp_path: Path) -> None:
    """
    Check cooperative cancellation and reject coercible or unknown central configuration.

    Args:
        tmp_path (Path): Isolated configuration directory.

    Returns:
        None: No cancelled or malformed search returns an accepted strategy.
    """
    settings = _settings()
    with pytest.raises(CancelledError):
        propose_controls(
            tuple(_round(index) for index in range(8)),
            PolicyParameters(),
            PolicyParameters(),
            settings,
            LossSurrogate(7).export(),
            generation=1,
            shares_per_round=1,
            max_shares=100,
            max_points=100,
            cancelled=lambda: True,
        )
    path = tmp_path / "config.json"
    path.write_text('{"search": {"warmup": "12"}}')
    with pytest.raises(ValueError, match="Invalid tuner"):
        load_tuner_settings(path)
    path.write_text('{"unexpected": 1}')
    with pytest.raises(ValueError, match="Invalid tuner"):
        load_tuner_settings(path)


def test_runtime_scores_before_learning_and_adopts_only_at_new_round(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Harvest a controlled valid fit mid-drop but defer actual parameter changes to a new drop boundary.

    Args:
        tmp_path (Path): Exclusive private runtime output.
        monkeypatch (pytest.MonkeyPatch): Scoped future substitution without a game connection.

    Returns:
        None: Initial controls, model scope, issued digests and shutdown ownership remain explicit.
    """
    settings, start = _settings(), PolicyParameters()
    proposal = propose_controls(
        tuple(_round(index) for index in range(8)),
        start,
        start,
        settings,
        LossSurrogate(7).export(),
        generation=1,
        shares_per_round=1,
        max_shares=100,
        max_points=100,
    )
    changed = evolve(start, min_win_probability=0.9)
    proposal = evolve(proposal, selected=changed, proposed=changed, accepted=True)
    method = ForecastMethod("test", lambda item, frame: ForecastValue(0.8), (), (), "synthetic", "frozen-model", "Synthetic")
    stream = io.StringIO()
    with RuntimePolicyTuner(start, settings, tmp_path / "tuning", stream, shares_per_round=1, max_shares=100, max_points=100) as tuner:
        assert tuner.begin_round("a", method) == start
        future: Future[TuningProposal] = Future()
        future.set_result(proposal)
        monkeypatch.setattr(tuner, "_future", future)
        assert tuner.begin_round("a", method) == start
        assert tuner.begin_round("b", method) == changed
        assert tuner.adoptions == 1 and parameters_digest(start) != parameters_digest(changed)
        replacement = evolve(method, source_sha256="new-model")
        assert tuner.begin_round("c", replacement) == start
    assert (tmp_path / "tuning/shutdown.json").is_file()


def test_runtime_worker_is_joined_under_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Hold an owned worker on an explicit event and prove shutdown signals cancellation and joins it.

    Args:
        tmp_path (Path): Isolated runtime output.
        monkeypatch (pytest.MonkeyPatch): Controlled pure worker replacement.

    Returns:
        None: The main thread never runs fitting and close returns only after worker exit.
    """
    entered, finished = Event(), Event()

    def controlled(
        observations: tuple[QuoteRound, ...],
        incumbent: PolicyParameters,
        start: PolicyParameters,
        settings: TunerSettings,
        initial_weights: object,
        **kwargs: object,
    ) -> TuningProposal:
        """
        Wait on the owner's stop event without timing-dependent sleeps.

        Args:
            observations (tuple[QuoteRound, ...]): Frozen request history.
            incumbent (PolicyParameters): Frozen current controls.
            start (PolicyParameters): Runtime initialization.
            settings (TunerSettings): Workload contract.
            initial_weights (object): Unused controlled initialization.
            **kwargs (object): Explicit cancellation callback and fixed budgets.

        Returns:
            TuningProposal: Never returns because this controlled worker is cancelled.

        Raises:
            CancelledError: After the runtime owner requests cancellation.
        """
        entered.set()
        assert tuner._stop.wait(5)
        finished.set()
        raise CancelledError()

    monkeypatch.setattr("bouncemarket.learning.tuning.runtime.propose_controls", controlled)
    settings, start = _settings(), PolicyParameters()
    tuner = RuntimePolicyTuner(start, settings, tmp_path / "worker", io.StringIO(), shares_per_round=1, max_shares=100, max_points=100)
    tuner.__enter__()
    method = ForecastMethod("test", lambda item, frame: ForecastValue(0.8), (), (), "synthetic", "frozen-model", "Synthetic")
    try:
        for index in range(8):
            trajectory = evolve(analytic_round(f"r{index}", x=30 + index), source="live")
            tuner.begin_round(trajectory.round_id, method)
            tuner.observe(MarketQuote(trajectory.round_id, 10, 1 / 6, index * 10.0, 0.8, 0.8, 0.2, 0.8, 0.3, True, None, "frozen-model"))
            tuner.settle(trajectory)
        assert entered.wait(5)
    finally:
        tuner.close()
    assert finished.is_set()
    assert tuner._executor is None
