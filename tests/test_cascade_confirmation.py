"""
Verify prospective frozen-model scoring, independent support and guarded default promotion without contacting the game.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from attrs import evolve
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.network import NetworkSpec, PathClassifier
from bouncemarket.learning.training import train_model
from bouncemarket.studies import cascade_confirmation as confirmation
from bouncemarket.studies.architectures import run_study
from bouncemarket.studies.live import staged
from bouncemarket.trajectories.records import Arrival, Trajectory
from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory

from tests.support import analytic_round


@pytest.fixture(scope="module")
def development(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """
    Fit one tiny shared synthetic cohort before any simulated confirmation outcomes.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Module-owned isolated source evidence.

    Returns:
        tuple[Path, Path]: Earlier architecture study and its exact separate-validation baseline.
    """
    root = tmp_path_factory.mktemp("cascade-development")
    rounds = tuple(analytic_round(f"old-{index}", x=x) for index, x in enumerate((20, 30, 140, 150, 40, 160)))
    for item in rounds:
        save_trajectory(item, root / f"round-{item.round_id}.json")
    rounds = tuple(load_trajectory(root / f"round-{item.round_id}.json") for item in rounds)
    baseline = root / "baseline.json"
    validation_ids = ("old-4", "old-5")
    train_model(
        rounds,
        baseline,
        epochs=1,
        validation_ids=validation_ids,
        specification=FeatureSpec("position", 3),
        network=NetworkSpec((32,), "tanh", "adam", 0.02),
    )
    _, training_ids = load_model(baseline, device="cpu")
    records = {item.round_id: item for item in rounds}
    training = tuple(records[key] for key in training_ids)
    validation = tuple(records[key] for key in validation_ids)
    study = root / "study"
    run_study(
        training,
        validation,
        study,
        family="cascade",
        seeds=(7,),
        epochs=1,
        source_revision="a" * 40,
        recorded_at="2026-11-30T00:00:00+00:00",
        clock=lambda: 1.0,
    )
    return study, baseline


def _prepare(development: tuple[Path, Path], output: Path) -> confirmation.ConfirmationPlan:
    """
    Freeze a four-drop fixed target against the shared earlier synthetic evidence.

    Args:
        development (tuple[Path, Path]): Earlier study and exact baseline.
        output (Path): New exclusively owned confirmation destination.

    Returns:
        confirmation.ConfirmationPlan: Immutable design published before simulated fresh forecasts.
    """
    return confirmation.prepare_confirmation(
        *development,
        output,
        source_revision="b" * 40,
        recorded_at="2026-11-30T01:00:00+00:00",
        target=4,
        maximum_complete=8,
        seconds=30,
    )


def _collect(
    output: Path,
    plan: confirmation.ConfirmationPlan,
    monkeypatch: pytest.MonkeyPatch,
    *,
    probabilities: tuple[float, float] = (0.2, 0.8),
    duplicate: bool = False,
    cancel: bool = False,
    missing_forecast: bool = False,
    mixed: bool = False,
) -> confirmation.ConfirmationReport:
    """
    Exercise actual recorder, report and figure ownership with deterministic public callback stand-ins.

    Args:
        output (Path): Prepared frozen-model study.
        plan (confirmation.ConfirmationPlan): Fixed target and model identities.
        monkeypatch (pytest.MonkeyPatch): Owned capture and inference substitutions.
        probabilities (tuple[float, float]): Synthetic baseline/cascade right probabilities.
        duplicate (bool): Make the second motion equal to the first under a new identity.
        cancel (bool): Interrupt after two saved scored drops.
        missing_forecast (bool): Omit every observed-open update, testing explicit abstention.
        mixed (bool): Produce a higher-accuracy candidate whose Brier-gain interval touches zero.

    Returns:
        confirmation.ConfirmationReport: Actual deterministic result from the real owner.

    """
    captured = 0

    def probability(model: PathClassifier, trajectory: Trajectory, frame: int) -> float:
        """
        Supply distinct frozen-model forecasts without depending on training convergence.

        Args:
            model (PathClassifier): Actual loaded frozen model.
            trajectory (Trajectory): Synthetic announced prefix.
            frame (int): Announced inference cutoff.

        Returns:
            float: Requested model-specific synthetic probability.
        """
        assert trajectory.outcome is None and frame in {10, 30}
        if mixed:
            index = int(trajectory.round_id.rsplit("-", 1)[1]) - 1
            values = (0.51, 0.99, 0.9, 0.9) if model.network.hidden_layers == (32, 16, 8, 2) else (0.49, 0.9, 0.9, 0.9)
            return values[index]
        return probabilities[int(model.network.hidden_layers == (32, 16, 8, 2))]

    def capture(
        config: PlayerConfig,
        destination: Path,
        *,
        rounds: int,
        seconds: float,
        reconnect: bool,
        on_market: Callable[[Trajectory, int, GameState], None],
        on_round: Callable[[Trajectory], None],
    ) -> int:
        """
        Save public synthetic motion before scoring its independently complete result.

        Args:
            config (PlayerConfig): Synthetic observer, never contacted.
            destination (Path): Raw segment directory.
            rounds (int): Requested bounded complete count.
            seconds (float): Remaining overall deadline.
            reconnect (bool): Required continuous read behavior.
            on_market (Callable[[Trajectory, int, GameState], None]): Issued forecast callback.
            on_round (Callable[[Trajectory], None]): Saved-result callback.

        Returns:
            int: Number of complete records emitted in this segment.

        Raises:
            KeyboardInterrupt: If cancellation is requested after two results.
        """
        nonlocal captured
        assert config.base_url == "https://example.test" and reconnect and seconds > 0
        destination.mkdir()
        for _ in range(rounds):
            captured += 1
            x = 171 if duplicate and captured == 2 else 170 + captured
            item = evolve(
                analytic_round(f"fresh-{captured}", x=x),
                source="live",
                arrivals=(Arrival(1, 10, 0, 11), Arrival(2, 30, 0, 31)),
            )
            snapshot = evolve(item, complete=False, outcome=None, result_added=False, incomplete_reason="Falling")
            if not missing_forecast:
                on_market(evolve(snapshot, arrivals=snapshot.arrivals[:1]), 10, GameState(True, True, MarketPrices(0.5, 0.5)))
                on_market(snapshot, 30, GameState(True, True, MarketPrices(0.5, 0.5)))
                on_market(snapshot, 50, GameState(True, False, MarketPrices(0.5, 0.5)))
            save_trajectory(item, destination / f"round-{item.round_id}.json")
            on_round(item)
            if cancel and captured == 2:
                raise KeyboardInterrupt
        return rounds

    monkeypatch.setattr(staged, "predict_probability", probability)
    monkeypatch.setattr(confirmation, "capture_rounds", capture)
    return confirmation.collect_confirmation(
        PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001"),
        output,
        plan,
        clock=lambda: 1.0,
    )


def test_confirmation_preserves_weights_and_promotes_only_the_exact_tested_baseline(
    tmp_path: Path,
    development: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Keep original tensors and validation metadata, then require a complete positive paired result before atomic replacement.

    Args:
        tmp_path (Path): Isolated confirmation and promotion destination.
        development (tuple[Path, Path]): Earlier synthetic study and baseline.
        monkeypatch (pytest.MonkeyPatch): Deterministic fresh public observations.

    Returns:
        None: Correct forecasts qualify, guarded replacement succeeds and external destination edits are preserved.
    """
    output = tmp_path / "confirmation"
    plan = _prepare(development, output)
    original = json.loads((development[0] / "data/model-cascade-7.json").read_bytes())
    candidate = json.loads((output / "data/candidate.json").read_bytes())
    assert original["weights"] == candidate["weights"]
    assert candidate["test_rounds"] == ["old-4", "old-5"] and candidate["fixed_validation_partition"] is True
    assert load_model(output / "data/candidate.json")[0].network.hidden_layers == (32, 16, 8, 2)
    report = _collect(output, plan, monkeypatch, duplicate=True)
    assert report.qualifies and report.collection_succeeded and report.observed_complete == 5
    assert len(report.pairs) == 4 and report.paired_interval == pytest.approx((0.6, 0.6))
    assert report.baseline_accuracy == 0 and report.candidate_accuracy == 1
    assert all(item.forecast is not None and item.forecast.frame == 30 for item in report.pairs)
    assert confirmation.read_confirmation(output) == report
    assert (output / "cascade-confirmation.png").is_file()
    destination = tmp_path / "default.json"
    destination.write_bytes(b"external edit")
    with pytest.raises(ValueError, match="changed outside"):
        confirmation.promote_confirmation(output, destination)
    assert destination.read_bytes() == b"external edit"
    destination.write_bytes(development[1].read_bytes())
    assert confirmation.promote_confirmation(output, destination) == plan.candidate_sha256
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == plan.candidate_sha256
    assert (output / "data/baseline.json").read_bytes() == development[1].read_bytes()


@pytest.mark.parametrize("probabilities", [(0.8, 0.2), (0.8, 0.8)])
def test_bad_or_equal_confirmation_cannot_replace_the_default(
    tmp_path: Path,
    development: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    probabilities: tuple[float, float],
) -> None:
    """
    Reject worse accuracy or nonpositive Brier gain even after a normal fixed-size collection.

    Args:
        tmp_path (Path): Isolated confirmation destination.
        development (tuple[Path, Path]): Frozen earlier evidence.
        monkeypatch (pytest.MonkeyPatch): Deterministic causal forecasts.
        probabilities (tuple[float, float]): Equal or worse candidate probabilities.

    Returns:
        None: Failed gates preserve every default byte.
    """
    output = tmp_path / "confirmation"
    report = _collect(output, _prepare(development, output), monkeypatch, probabilities=probabilities)
    assert report.collection_succeeded and not report.qualifies and report.reasons
    original = development[1].read_bytes()
    with pytest.raises(ValueError, match="did not qualify"):
        confirmation.promote_confirmation(output, development[1])
    with pytest.raises(ValueError, match="strictly higher"):
        confirmation.promote_confirmation(output, development[1], policy="observed-accuracy")
    assert development[1].read_bytes() == original


@pytest.mark.parametrize("cancel", [False, True])
def test_incomplete_confirmation_retains_evidence_and_never_qualifies(
    tmp_path: Path,
    development: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
) -> None:
    """
    Preserve partial cancellation evidence and bounded all-abstention results without promoting either.

    Args:
        tmp_path (Path): Isolated incomplete study.
        development (tuple[Path, Path]): Earlier fixed evidence.
        monkeypatch (pytest.MonkeyPatch): Deterministic cancellation or missing forecasts.
        cancel (bool): Interrupt after two records instead of exhausting the complete-drop allowance.

    Returns:
        None: Reports and plots survive both paths; cancellation remains visible to the caller.
    """
    output = tmp_path / "confirmation"
    plan = _prepare(development, output)
    if cancel:
        with pytest.raises(KeyboardInterrupt):
            _collect(output, plan, monkeypatch, cancel=True)
    else:
        _collect(output, plan, monkeypatch, missing_forecast=True)
    report = confirmation.read_confirmation(output)
    assert not report.qualifies and not report.collection_succeeded
    assert report.observed_complete == (2 if cancel else 8)
    assert len(report.pairs) == (2 if cancel else 0)
    assert (output / "cascade-confirmation.png").is_file()
    with pytest.raises(ValueError, match="normally completed"):
        confirmation.promote_confirmation(output, development[1], policy="observed-accuracy")


def test_explicit_observed_accuracy_selection_preserves_the_original_uncertainty_result(
    tmp_path: Path, development: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Allow the separately selected accuracy objective without rewriting a failed statistical gate.

    Args:
        tmp_path (Path): Isolated study and replacement destination.
        development (tuple[Path, Path]): Earlier fixed evidence.
        monkeypatch (pytest.MonkeyPatch): Deterministic causal forecasts with mixed paired gains.
        capsys (pytest.CaptureFixture[str]): Explicit policy and artifact digest returned by the maintained CLI.

    Returns:
        None: Only the explicit policy promotes the more accurate candidate; its original report remains byte-identical.
    """
    from bouncemarket.cli.app import main

    output = tmp_path / "confirmation"
    plan = _prepare(development, output)
    report = _collect(output, plan, monkeypatch, mixed=True)
    assert report.candidate_accuracy == 1 and report.baseline_accuracy == 0.75
    assert report.candidate_brier is not None and report.baseline_brier is not None
    assert report.candidate_brier < report.baseline_brier
    assert not report.qualifies and report.paired_interval is not None and report.paired_interval[0] == 0
    original = (output / "data/confirmation-report.json").read_bytes()
    destination = tmp_path / "default.json"
    destination.write_bytes(development[1].read_bytes())
    with pytest.raises(ValueError, match="did not qualify"):
        confirmation.promote_confirmation(output, destination)
    assert (
        main(["architecture-study", "--output", str(output), "promote", "--destination", str(destination), "--policy", "observed-accuracy"])
        == 0
    )
    assert json.loads(capsys.readouterr().out) == {"promoted_sha256": plan.candidate_sha256, "policy": "observed-accuracy"}
    assert (output / "data/confirmation-report.json").read_bytes() == original


@pytest.mark.parametrize("changed", ["model", "report", "journal"])
def test_confirmation_rejects_changed_model_decision_and_causal_cutoff(
    tmp_path: Path,
    development: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    changed: str,
) -> None:
    """
    Reconcile saved claims against frozen bytes and actual retained public arrival evidence.

    Args:
        tmp_path (Path): Isolated saved study.
        development (tuple[Path, Path]): Earlier fixed source.
        monkeypatch (pytest.MonkeyPatch): Deterministic fresh callbacks.
        changed (str): Evidence surface to corrupt after collection.

    Returns:
        None: Read-only verification rejects all three inconsistencies before promotion.
    """
    output = tmp_path / "confirmation"
    _collect(output, _prepare(development, output), monkeypatch)
    if changed == "model":
        path = output / "data/candidate.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif changed == "report":
        path = output / "data/confirmation-report.json"
        payload = json.loads(path.read_bytes())
        payload["baseline_brier"] = 0.0
        path.write_text(json.dumps(payload))
    else:
        path = output / "data/confirmation-events.jsonl"
        events = [json.loads(line) for line in path.read_text().splitlines()]
        events[0]["received_seconds"] = 999.0
        path.write_text("".join(json.dumps(event) + "\n" for event in events))
    with pytest.raises(ValueError, match="changed|differs|matching"):
        confirmation.read_confirmation(output)
