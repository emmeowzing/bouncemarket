"""
Verify the separate tuner study's causal replay, public input projection and retained evidence contracts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import pytest
from attrs import evolve
from bouncemarket.learning.tuning.records import ObjectiveSettings, PolicyParameters, SearchSettings, TunerSettings
from bouncemarket.studies.opportunity.operations import run_opportunity_study
from bouncemarket.studies.opportunity.records import OpportunitySettings
from bouncemarket.studies.tuner import data as data_module
from bouncemarket.studies.tuner.data import prepare_tuner_input, read_tuner_input
from bouncemarket.studies.tuner.operations import read_tuner_report, run_campaign, run_tuner_study
from bouncemarket.studies.tuner.records import TunerInput, TunerStudySettings
from bouncemarket.studies.tuner.rendering import replay_tuner_report

from tests.support import market_capture, tuning_round

if TYPE_CHECKING:
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory


def _input() -> TunerInput:
    """
    Create two explicitly synthetic independent quote-clock epochs.

    Returns:
        TunerInput: Separate bounded synthetic campaigns with one fixed outcome predictor.
    """
    return TunerInput(
        "tuner-input-v1",
        "synthetic",
        "frozen-model",
        tuple(tuning_round(index, won=index % 3 != 0) for index in range(8)),
        tuple(tuning_round(index, won=index % 4 != 0) for index in range(8, 16)),
        {"fixture": "synthetic"},
        {"fixture": "synthetic"},
    )


def _settings() -> TunerStudySettings:
    """
    Declare a small test experiment before inspecting later labels.

    Returns:
        TunerStudySettings: Bounded two-campaign, four-method study with one primary seed.
    """
    return TunerStudySettings(
        PolicyParameters(),
        TunerSettings(
            ObjectiveSettings(cost_reserve=0.0, completion_delay=0.0),
            SearchSettings(window=8, warmup=6, validation=2, every=2, probes=16, epochs=8, gradient_steps=4),
        ),
        seeds=(7,),
        max_shares=100,
        max_points=100,
        minimum_confirmation=2,
        bootstrap_samples=100,
    )


def test_walk_forward_algorithm_cannot_read_future_labels() -> None:
    """
    Flip later outcomes and require identical earlier decisions and first trained model.

    Returns:
        None: A current outcome is scored before it can affect only subsequent control choices.
    """
    rows, settings = _input().development, _settings()
    before = cattrs.unstructure(rows)
    first = run_campaign(rows, settings, phase="development", method="neural", seed=7, timer=lambda: 0.0)
    changed = (*rows[:6], *(evolve(item, outcome_right=not item.outcome_right) for item in rows[6:]))
    second = run_campaign(changed, settings, phase="development", method="neural", seed=7, timer=lambda: 0.0)
    assert first.path.steps[:6] == second.path.steps[:6]
    assert [step.parameters for step in first.path.steps[:7]] == [step.parameters for step in second.path.steps[:7]]
    assert first.proposals[0] == second.proposals[0]
    assert cattrs.unstructure(rows) == before
    assert all(step.parameters == settings.start for step in first.path.steps[:6])


def test_study_retains_all_arms_and_allowlisted_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Run the complete small study, redraw saved measurements and detect independent data tampering.

    Args:
        tmp_path (Path): Exclusive synthetic study roots.
        monkeypatch (pytest.MonkeyPatch): Fit prohibition during saved rendering.

    Returns:
        None: All eight declared arms and eight figures are retained without copying unknown neighboring data.
    """
    output = tmp_path / "study"
    report = run_tuner_study(
        _input(),
        output,
        _settings(),
        source_revision="b" * 40,
        timestamp=lambda: "2026-11-29T00:00:00+00:00",
        timer=lambda: 0.0,
    )
    assert len(report.arms) == 8
    assert all(arm.path.score.rounds == 8 for arm in report.arms)
    assert all(proposal.weights is None for arm in report.arms if arm.method == "grid" for proposal in arm.proposals)
    assert read_tuner_report(output) == (report, _input())
    (output / "unknown-private-file.json").write_text('{"secret": "do-not-copy"}')

    def forbidden(*args: object, **kwargs: object) -> None:
        """
        Reject an unintended refit during saved evidence rendering.

        Args:
            *args (object): Unused positional inputs.
            **kwargs (object): Unused named inputs.

        Returns:
            None: Never completes normally.

        Raises:
            AssertionError: If rendering attempts a refit.
        """
        raise AssertionError("Saved rendering must not fit")

    monkeypatch.setattr("bouncemarket.studies.tuner.operations.propose_controls", forbidden)
    target = tmp_path / "replay"
    artifacts = replay_tuner_report(output, target)
    assert len(artifacts) == 8 and not (target / "unknown-private-file.json").exists()
    assert all(hashlib.sha256((target / name).read_bytes()).hexdigest() == digest for name, digest in artifacts.items())
    (output / "data/tuner-input.json").write_text("{}")
    with pytest.raises(ValueError, match="changed after publication"):
        read_tuner_report(output)


def test_original_public_clocks_and_causal_probabilities_are_projected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Reuse the real admission path with explicit synthetic ownership fixtures and strip future truth before each fixed forecast.

    Args:
        tmp_path (Path): Original capture and retained prior-study fixtures.
        monkeypatch (pytest.MonkeyPatch): Causal forecast observation.

    Returns:
        None: Public receipt clocks survive, private fields are discarded and every inference prefix is causal.
    """
    development, confirmation, events = market_capture(tmp_path)
    source = tmp_path / "prior"
    settings = OpportunitySettings(
        calibration_rounds=4,
        selection_rounds=4,
        minimum_confirmation=4,
        times=(0.5, 1.0),
        primary_seconds=0.5,
        minimum_support=1,
        minimum_trades=1,
        bootstrap_samples=100,
    )
    run_opportunity_study(
        (development,),
        (confirmation,),
        (events,),
        source,
        settings,
        source_revision="a" * 40,
        timestamp=lambda: "2026-11-29T00:00:00+00:00",
    )
    seen = []

    def predict(model: PathClassifier, trajectory: Trajectory, frame: int) -> float:
        """
        Assert the exact current-prefix boundary instead of using later trajectory samples.

        Args:
            model (PathClassifier): Original packaged fixed NN with independent provenance.
            trajectory (Trajectory): Purged public prefix.
            frame (int): Actual announcement cutoff.

        Returns:
            float: Controlled fixed causal probability.
        """
        assert trajectory.outcome is None and not trajectory.complete and not trajectory.result_added
        assert trajectory.samples[-1].frame == frame and not trajectory.arrivals
        seen.append(frame)
        return 0.66

    monkeypatch.setattr(data_module, "predict_probability", predict)
    projected = prepare_tuner_input(source, (events,))
    assert "learning/kernels.py" in projected.forecast_source_sha256
    assert len(seen) == 48 and set(seen) == {5, 29, 35, 65}
    assert len(projected.development) == 8 and len(projected.confirmation) == 4
    assert all(quote.right_probability == 0.66 for row in projected.development for quote in row.quotes)
    assert "never-export" not in json.dumps(cattrs.unstructure(projected))
    assert projected.development[0].quotes[0].seconds == pytest.approx(5 / 60)
    events.write_text(events.read_text() + "\n")
    with pytest.raises(ValueError, match="differs from the original"):
        prepare_tuner_input(source, (events,))


def test_synthetic_input_requires_explicit_admission(tmp_path: Path) -> None:
    """
    Preserve a synthetic scientific control without presenting it as real capture evidence.

    Args:
        tmp_path (Path): Isolated synthetic JSON file.

    Returns:
        None: Ordinary real-data admission rejects the clearly labeled synthetic input.
    """
    path = tmp_path / "tapes.json"
    path.write_text(json.dumps(cattrs.unstructure(_input())))
    with pytest.raises(ValueError, match="explicit"):
        read_tuner_input(path)
    assert read_tuner_input(path, allow_synthetic=True) == _input()
