"""
Check finite-hypothesis operational boundaries, independent-drop scoring and progressive study navigation.
"""

from __future__ import annotations

import hashlib
import io
import json
from importlib.resources import files
from pathlib import Path

import cattrs
import pytest
from attrs import evolve
from bouncemarket.game import automation
from bouncemarket.game.automation import AutomaticBuyer
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.physics.server.hypotheses import HypothesisSettings
from bouncemarket.studies.hybrid.completion import validate_saved_forecasts
from bouncemarket.studies.hybrid.operations import runtime_digests
from bouncemarket.studies.hybrid.predictor import HybridArtifact, HybridPredictor, read_hybrid_artifact
from bouncemarket.studies.hybrid.records import ILLUSTRATION_TIMES, HybridMethod, HybridObservation, HybridSettings
from bouncemarket.studies.hybrid.replay import replay_hybrids
from bouncemarket.studies.hybrid.scoring import calibrated_observations, calibration_scale, score_hybrid
from bouncemarket.studies.live.market import MarketRecorder
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.visualization.catalog import study_catalog, update_catalog_index

from tests.support import canonical_round


def test_runtime_binding_includes_the_non_python_default_control() -> None:
    """
    Bind the frozen JSON control alongside Python sources without violating the source-only hash helper's contract.

    Returns:
        None: Run setup accepts all dependency types and includes the exact packaged control bytes in its immutability guard.
    """
    bindings = runtime_digests()
    expected = hashlib.sha256(files("bouncemarket").joinpath("assets/default-model.json").read_bytes()).hexdigest()
    assert bindings["assets/default-model.json"] == expected
    assert "physics/calibration/contact_windows.py" in bindings


def test_dense_predeclared_illustrations_fit_the_bounded_cutoff_domain() -> None:
    """
    Admit every requested dense example cutoff while preserving a finite work-domain limit.

    Returns:
        None: The actual 96-cutoff illustration settings construct successfully and oversized cutoff arrays fail explicitly.
    """
    settings = HybridSettings(times=ILLUSTRATION_TIMES)
    assert len(settings.times) == 96 and settings.primary_seconds in settings.times
    with pytest.raises(ValueError, match="bounded"):
        HybridSettings(times=tuple(index / 10 for index in range(1, 122)))


def test_saved_completion_requires_exact_unique_main_forecast_coverage() -> None:
    """
    Reject incomplete or altered saved experiments before later completion phases can be written.

    Returns:
        None: Original coverage and calibration copies are enforced without invoking fitting or numerical replay.
    """
    settings = HybridSettings(depths=(1,), seeds=(7,), epochs=1, times=(1.0,), primary_seconds=1.0)
    methods = tuple(
        HybridMethod(key, "control", (), None, None, 0, "synthetic") for key in ("published-physics", "direct-default", "neutral-half")
    )
    partitions: dict[str, tuple[str, ...]] = {
        "training": ("train",),
        "selection": ("select",),
        "calibration": ("calibrate",),
        "test": ("test",),
    }
    phase_methods = {
        "selection": ("published-physics", "neutral-half"),
        "calibration": ("published-physics",),
        "test": ("published-physics", "direct-default", "neutral-half", "selected-calibrated"),
        **{phase: ("published-physics",) for phase in ("history-6", "history-120", "budget-25ms", "budget-200ms")},
    }
    observations = tuple(
        HybridObservation(
            phase,
            method,
            partitions[phase][0] if phase in partitions else "test",
            1.0,
            True,
            0.5,
            None,
            None,
            1.0,
            0.01,
            True,
            0,
            None,
            False,
            "Synthetic saved forecast",
        )
        for phase, names in phase_methods.items()
        for method in names
    )
    outcomes = {identity: False for identities in partitions.values() for identity in identities}
    opened = {(identity, 1.0): True for identity in outcomes}
    validate_saved_forecasts(
        observations, methods, partitions, settings, selected="published-physics", scale=0, outcomes=outcomes, modeled_open=opened
    )
    for invalid in (observations[:-1], (*observations, observations[0])):
        with pytest.raises(ValueError, match="incomplete, duplicated"):
            validate_saved_forecasts(
                invalid, methods, partitions, settings, selected="published-physics", scale=0, outcomes=outcomes, modeled_open=opened
            )
    changed = tuple(evolve(item, probability_right=0.6) if item.method == "selected-calibrated" else item for item in observations)
    with pytest.raises(ValueError, match="exact transformations"):
        validate_saved_forecasts(
            changed, methods, partitions, settings, selected="published-physics", scale=0, outcomes=outcomes, modeled_open=opened
        )


def test_live_consumers_share_one_native_forecast_and_retire_round_state(tmp_path: Path) -> None:
    """
    Retain one issued native value across quote recording and explicitly bounded order evaluation.

    Args:
        tmp_path (Path): Isolated portable artifact directory.

    Returns:
        None: Repeated consumers add no native work, unfinished support abstains and release is idempotent.
    """
    artifact = HybridArtifact(
        "hybrid-contact-v1", "published-physics", None, HypothesisSettings(candidates=4), 0.01, 1.0, (), (), "synthetic-contract", "a" * 40
    )
    path = tmp_path / "hybrid.json"
    path.write_text(json.dumps(cattrs.unstructure(artifact)))
    assert read_hybrid_artifact(path) == artifact
    ticks = [0.0]

    def clock() -> float:
        """
        Provide an explicit deterministic scheduling clock.

        Returns:
            float: Monotonic synthetic seconds.
        """
        ticks[0] += 0.001
        return ticks[0]

    predictor = HybridPredictor(artifact, clock)
    method = ForecastMethod("hybrid", predictor, (), (), "synthetic-contract", "b" * 64, "Finite test hypotheses", predictor.release)
    trajectory = canonical_round(start=180.123)
    from bouncemarket.trajectories.records import Arrival

    trajectory = evolve(trajectory, arrivals=(Arrival(0.1, 3, 0, 4),))
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.5, 0.5))
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    stream = io.StringIO()
    recorder = MarketRecorder(method, stream)
    buyer = AutomaticBuyer(config, method, max_orders=1, max_points=1, stream=stream)
    recorder.observe(trajectory, 3, state)
    first = predictor.issued[(trajectory.round_id, 3)]
    steps = sum(item.rollout.native_steps for item in predictor.filters[trajectory.round_id]._hypotheses)
    buyer.observe(trajectory, 3, state)
    assert predictor.issued[(trajectory.round_id, 3)] is first
    assert sum(item.rollout.native_steps for item in predictor.filters[trajectory.round_id]._hypotheses) == steps
    assert buyer.orders == 0
    predictor.release(trajectory.round_id)
    predictor.release(trajectory.round_id)
    assert not predictor.filters and not predictor.issued
    malformed = cattrs.unstructure(artifact)
    malformed["forecast_seconds"] = True
    path.write_text(json.dumps(malformed))
    with pytest.raises(ValueError, match="Malformed"):
        read_hybrid_artifact(path)


def test_hybrid_order_uses_conditional_range_and_never_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Require worst-case finite-support edge and preserve existing single-attempt ownership.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic forecast and order transport spies, with no network access.

    Returns:
        None: Wide, missing and late forecasts cannot spend; a supported positive edge admits exactly one attempt.
    """
    trajectory = canonical_round(start=180.123)
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    value = [ForecastValue(0.9, lower=0, upper=1)]
    method = ForecastMethod("hybrid", lambda path, frame: value[0], (), (), "synthetic", "b" * 64, "Finite test hypotheses")
    buyer = AutomaticBuyer(config, method, max_orders=2, max_points=2)
    state = GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.4, 0.6))
    calls = []
    monkeypatch.setattr(automation, "buy_share", lambda selected, side: calls.append(side))
    buyer.observe(trajectory, 3, state)
    value[0] = ForecastValue(None, "Late forecast")
    buyer.observe(trajectory, 4, state)
    assert not calls and buyer.orders == 0
    value[0] = ForecastValue(0.9, lower=0.8, upper=0.95)
    buyer.observe(trajectory, 5, state)
    buyer.observe(trajectory, 6, state)
    assert calls == ["right"] and buyer.orders == 1


def test_scoring_counts_independent_drops_and_keeps_abstention_fallback() -> None:
    """
    Compare calibration and outcome loss on explicit unique independent examples.

    Returns:
        None: Abstentions count at neutral loss, duplicate drops fail and frozen shrinkage cannot create raw support.
    """
    first = HybridObservation("calibration", "candidate", "one", 3.0, True, 0.9, 0.8, 1.0, 0.2, 0.01, True, 4, 150, False, "Finite")
    second = evolve(first, round_id="two", probability_right=None, lower=None, upper=None, outcome_right=True)
    metrics = score_hybrid((first, second))[0]
    assert metrics.eligible == 2 and metrics.available == 1 and metrics.brier == pytest.approx((0.81 + 0.25) / 2)
    assert calibration_scale((first, second), primary_seconds=3.0) == 0.0
    neutral = calibrated_observations((first, second), scale=0, method="selected-calibrated")
    assert neutral[0].probability_right == neutral[0].lower == 0.5 and neutral[0].upper == 1.0
    assert neutral[1].probability_right is None
    unresolved = calibrated_observations((evolve(first, lower=0, upper=1),), scale=0, method="selected-calibrated")[0]
    assert unresolved.probability_right == 0.5 and unresolved.lower == 0 and unresolved.upper == 1
    with pytest.raises(ValueError, match="one forecast"):
        score_hybrid((first, first))
    with pytest.raises(ValueError, match="availability"):
        evolve(first, modeled_open=False)


def test_direct_control_exclusion_does_not_remove_other_methods_selection_drops() -> None:
    """
    Apply a frozen direct control's training exclusion only when that control is actually evaluated.

    Returns:
        None: Native selection retains its owned drops while an overlapping direct-control comparison is rejected.
    """
    trajectory = canonical_round(start=180.123)
    direct = ForecastMethod(
        "direct-default",
        lambda path, frame: ForecastValue(0.5),
        (trajectory.round_id,),
        (),
        "synthetic",
        "b" * 64,
        "Training-overlap control",
    )
    physics = HybridMethod("published-physics", "physics", (), None, None, 0, "unfitted")
    settings = HybridSettings(
        depths=(1,),
        seeds=(7,),
        epochs=1,
        times=(1.0,),
        primary_seconds=1.0,
        forecast_seconds=0.001,
        hypotheses=HypothesisSettings(candidates=4, horizon=60),
    )
    ticks = [0.0]

    def clock() -> float:
        """
        Advance a deterministic bounded-work replay clock.

        Returns:
            float: Synthetic monotonic seconds.
        """
        ticks[0] += 0.0001
        return ticks[0]

    retained: list[HybridObservation] = []
    result = replay_hybrids(
        (trajectory,),
        (physics,),
        settings,
        phase="selection",
        direct=direct,
        source_revision="a" * 40,
        clock=clock,
        on_observation=retained.append,
    )
    assert len(result) == len(retained) == 1 and result[0].round_id == trajectory.round_id
    with pytest.raises(ValueError, match="own training"):
        replay_hybrids(
            (trajectory,),
            (evolve(physics, key="direct-default"),),
            settings,
            phase="test",
            direct=direct,
            source_revision="a" * 40,
            clock=clock,
            on_observation=retained.append,
        )


def test_study_catalog_progresses_from_basics_and_preserves_manual_content(tmp_path: Path) -> None:
    """
    Keep approachable reviewed navigation deterministic without moving evidence or overwriting manual prose.

    Args:
        tmp_path (Path): Isolated synthetic study root.

    Returns:
        None: Explicit conceptual order wins over filenames, unknown studies remain visible and regeneration is idempotent.
    """
    for name in ("hybrid-contact", "features", "historical", "distributions", "z-new-study"):
        (tmp_path / name).mkdir()
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Study guide\n\nManual introduction.\n\n<!-- study-catalog start -->\n\n<!-- study-catalog end -->\n\nManual ending.\n"
    )
    entries = study_catalog(tmp_path)
    assert [item.directory for item in entries] == ["historical", "distributions", "features", "hybrid-contact", "z-new-study"]
    assert update_catalog_index(tmp_path)
    first = readme.read_text()
    assert "Follow one real ball drop" in first and "Other retained studies" in first
    assert first.startswith("# Study guide\n\nManual introduction.") and first.endswith("Manual ending.\n")
    assert not update_catalog_index(tmp_path)
    assert readme.read_text() == first
    from bouncemarket.visualization.catalog import refresh_default_context

    manual = tmp_path / "historical/README.md"
    manual.write_text("# Historical evidence\n\nOriginal model and scores.\n")
    assert refresh_default_context(tmp_path) == 0
    assert refresh_default_context(tmp_path, include_manual=True) == 1
    contextualized = manual.read_text()
    assert "Original model and scores." in contextualized and "seed 19" in contextualized
    assert refresh_default_context(tmp_path) == 0
    assert manual.read_text() == contextualized
