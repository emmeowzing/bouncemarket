"""
Check independent-drop ownership, causal entry, uncertainty screens and retained opportunity evidence.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import pytest
from attrs import evolve
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.uncertainty import ProbabilityBounds
from bouncemarket.studies.opportunity import operations
from bouncemarket.studies.opportunity.analysis import calibrate, evaluate_policy, policy_grid, priorities, qualify, screen
from bouncemarket.studies.opportunity.records import Entry, OpportunitySettings, PolicySpec, PublicQuote
from bouncemarket.studies.opportunity.rendering import replay_opportunity_report
from bouncemarket.trajectories.serialization import save_trajectory

from tests.support import canonical_round

if TYPE_CHECKING:
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.studies.opportunity.records import CalibrationBin, OpportunityReport, PolicyResult
    from bouncemarket.trajectories.records import Trajectory


def _settings() -> OpportunitySettings:
    """
    Declare small test cohorts before inspecting their outcomes.

    Returns:
        OpportunitySettings: Bounded two-cutoff experiment with explicit small-sample support.
    """
    return OpportunitySettings(
        calibration_rounds=4,
        selection_rounds=4,
        minimum_confirmation=4,
        times=(0.5, 1.0),
        primary_seconds=0.5,
        minimum_support=1,
        minimum_trades=1,
        bootstrap_samples=100,
    )


def _entry(identity: str, *, phase: str = "calibration", won: bool = True) -> Entry:
    """
    Construct a synthetic numerical entry independent of trajectory admission.

    Args:
        identity (str): Independent test-drop identity.
        phase (str): Explicit experiment ownership.
        won (bool): Later outcome, separate from causal predictors.

    Returns:
        Entry: Fixed 0.95 right forecast with an executable right quote of 0.2 points.
    """
    return Entry(identity, phase, 0.5, 35, 100.0, 100.0, True, "Observed open first-crossing entry", 0.95, 0.94, 0.96, 0.8, 0.2, won)


@pytest.fixture
def opportunity_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """
    Build synthetic ownership fixtures on canonical geometry without collecting or spending points.

    Args:
        tmp_path (Path): Isolated pytest directory.

    Returns:
        tuple[Path, Path, Path]: Earlier development, later evaluation and mixed public/private test stream.
    """
    development, confirmation, events = tmp_path / "development", tmp_path / "confirmation", tmp_path / "events.jsonl"
    development.mkdir()
    confirmation.mkdir()
    template = canonical_round()
    quotes = []
    for index in range(12):
        identity = f"opportunity-fixture-{index:02}"
        samples = (evolve(template.samples[0], x=template.samples[0].x + index * 0.01), *template.samples[1:])
        trajectory = evolve(template, round_id=identity, source="historical", samples=samples)
        save_trajectory(trajectory, (development if index < 8 else confirmation) / f"round-{identity}.json")
        for frame in (5, 29, 35, 65):
            quote = PublicQuote(identity, frame, 0.75, 0.25, 0.8, 0.3, True)
            quotes.append({"event": "quote_forecast", "quote": {**cattrs.unstructure(quote), "unused_private_field": "never-export"}})
    events.write_text("\n".join(json.dumps(item) for item in [*quotes, {"event": "private_account", "secret": "never-export"}]) + "\n")
    return development, confirmation, events


def _run(inputs: tuple[Path, Path, Path], output: Path) -> OpportunityReport:
    """
    Exercise the complete study with a deterministic recording clock and the unchanged packaged NN.

    Args:
        inputs (tuple[Path, Path, Path]): Synthetic evidence fixture.
        output (Path): Unused test study.

    Returns:
        OpportunityReport: Complete source-bound numerical report.
    """
    development, confirmation, events = inputs
    return operations.run_opportunity_study(
        (development,),
        (confirmation,),
        (events,),
        output,
        _settings(),
        source_revision="a" * 40,
        timestamp=lambda: "2026-11-29T00:00:00+00:00",
    )


def test_causal_first_crossing_removes_future_and_truth(
    opportunity_inputs: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Use frame 35 rather than retrospective frame 29 and remove future motion and settlement before inference.

    Args:
        opportunity_inputs (tuple[Path, Path, Path]): Synthetic independent source fixtures.
        monkeypatch (pytest.MonkeyPatch): Scoped predictor substitution.
        tmp_path (Path): Isolated output root.

    Returns:
        None: Every predictor call sees only its actual crossing prefix with no outcome or arrivals.
    """
    seen = []

    def bounds(model: PathClassifier, trajectory: Trajectory, frame: int) -> ProbabilityBounds:
        """
        Assert the causal inference boundary and supply a deterministic numerical forecast.

        Args:
            model (PathClassifier): Unchanged portable CPU NN.
            trajectory (Trajectory): Purged inference prefix.
            frame (int): Actual crossing frame.

        Returns:
            ProbabilityBounds: Separate synthetic coordinate sensitivity.
        """
        assert not trajectory.complete and trajectory.outcome is None and not trajectory.result_added
        assert not trajectory.arrivals and trajectory.samples[-1].frame == frame
        seen.append(frame)
        return ProbabilityBounds(0.95, 0.94, 0.96, 0.1)

    monkeypatch.setattr(operations, "rounding_probability_bounds", bounds)
    report = _run(opportunity_inputs, tmp_path / "study")
    assert set(seen) == {35, 65}
    assert len(seen) == 24
    assert report.entries[0].frame == 35
    assert all(entry.eligible for entry in report.entries)


def test_confirmation_labels_cannot_change_policy_or_priorities(
    opportunity_inputs: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    """
    Flip every later evaluation label and require identical frozen development artifacts.

    Args:
        opportunity_inputs (tuple[Path, Path, Path]): Synthetic independent source fixtures.
        tmp_path (Path): Isolated study roots.

    Returns:
        None: Policy bytes and targeting weights remain unchanged despite changed later outcomes.
    """
    first, second = tmp_path / "first", tmp_path / "second"
    before = _run(opportunity_inputs, first)
    for path in opportunity_inputs[1].glob("round-*.json"):
        value = json.loads(path.read_bytes())
        value["outcome"] = "left" if value["outcome"] == "right" else "right"
        path.write_text(json.dumps(value))
    after = _run(opportunity_inputs, second)
    assert before.selected == after.selected and before.priorities == after.priorities
    assert (first / "data/policy.json").read_bytes() == (second / "data/policy.json").read_bytes()
    assert operations.read_opportunity_report(first) == before


def test_policy_is_saved_before_confirmation_evaluation(
    opportunity_inputs: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    Require durable development-only policy bytes before any confirmation-policy settlement is scored.

    Args:
        opportunity_inputs (tuple[Path, Path, Path]): Synthetic source fixtures.
        monkeypatch (pytest.MonkeyPatch): Scoped policy-evaluation observation.
        tmp_path (Path): Isolated study root.

    Returns:
        None: Confirmation cannot precede the frozen policy export.
    """
    original = evaluate_policy
    output = tmp_path / "study"

    def evaluate(
        entries: tuple[Entry, ...],
        policy: PolicySpec,
        calibration: tuple[CalibrationBin, ...],
        settings: OpportunitySettings,
        width: float,
        height: float,
    ) -> PolicyResult:
        """
        Verify publication ordering before delegating unchanged policy semantics.

        Args:
            entries (tuple[Entry, ...]): One matched phase and cutoff.
            policy (PolicySpec): Fixed candidate or control.
            calibration (tuple[CalibrationBin, ...]): Development-only frequencies.
            settings (OpportunitySettings): Predeclared experiment.
            width (float): Canonical width.
            height (float): Canonical height.

        Returns:
            PolicyResult: Unchanged pure policy evaluation.
        """
        if entries[0].phase == "confirmation":
            assert (output / "data/policy.json").is_file()
        return original(entries, policy, calibration, settings, width, height)

    monkeypatch.setattr(operations, "evaluate_policy", evaluate)
    _run(opportunity_inputs, output)


def test_exact_frequency_bounds_and_empty_support() -> None:
    """
    Check all-success exact intervals, declared-family widening and unsupported abstention.

    Returns:
        None: Empty regions span zero through one and never receive an invented screening weight.
    """
    settings = _settings()
    entries = tuple(_entry(str(index)) for index in range(4))
    bins = calibrate(entries, settings, 400, 600)
    populated = next(item for item in bins if item.scope == "probability" and item.drops)
    assert populated.lower == pytest.approx(0.025**0.25)
    assert populated.upper == 1
    assert populated.simultaneous_lower < populated.lower
    assert any(item.drops == 0 and item.lower == 0 and item.upper == 1 for item in bins)
    policy = policy_grid(settings)[0]
    assert screen(entries[0], policy, bins, evolve(settings, minimum_support=4), 400, 600) is not None
    assert (
        screen(evolve(entries[0], probability_right=0.1, rounding_lower=0.09, rounding_upper=0.11), policy, bins, settings, 400, 600)
        is None
    )
    targets = priorities(entries, policy, bins, settings, 400, 600)
    assert any(item.drops == 0 and item.sensitivity is None for item in targets)
    with pytest.raises(ValueError, match="unique calibration"):
        calibrate((*entries, entries[0]), settings, 400, 600)


def test_quoted_exposure_and_reserve_are_separate_from_charges() -> None:
    """
    Limit one-share loss using reserve and current cash while charging only observed costs.

    Returns:
        None: Tight caps abstain, accepted paper shares settle once, and labels cannot change the chosen side.
    """
    settings = _settings()
    policy = PolicySpec("raw-control", "raw", "pointwise", 0.02, 0.1)
    entries = tuple(_entry(str(index), phase="confirmation", won=False) for index in range(4))
    result = evaluate_policy(entries, policy, (), settings, 400, 600)
    assert result.trades == 4
    assert result.spent_points == pytest.approx(0.8)
    assert result.net_points == pytest.approx(-0.8)
    assert all(step.side == "right" for step in result.steps)
    alternate = evaluate_policy(tuple(evolve(item, outcome_right=True) for item in entries), policy, (), settings, 400, 600)
    assert [item.side for item in alternate.steps] == [item.side for item in result.steps]
    capped = evaluate_policy(entries, evolve(policy, exposure_fraction=0.01), (), settings, 400, 600)
    assert capped.trades == 0 and capped.net_points == 0 and capped.rounds == 4
    _, _, bounded, reasons = qualify(capped, result, False, settings)
    assert bounded[0] <= 0 and reasons
    tie = evolve(entries[0], probability_right=0.5, rounding_lower=0.5, rounding_upper=0.5, left_cost=0.2)
    assert evaluate_policy((tie,), policy, (), settings, 400, 600).steps[0].side == "right"


@pytest.mark.parametrize("mode", ("closed", "missing-cost", "late"))
def test_unavailable_entries_remain_in_denominator(
    opportunity_inputs: tuple[Path, Path, Path],
    tmp_path: Path,
    mode: str,
) -> None:
    """
    Retain actual closed, missing-cost and late first crossings as explicit abstentions.

    Args:
        opportunity_inputs (tuple[Path, Path, Path]): Synthetic source fixtures.
        tmp_path (Path): Isolated study root.
        mode (str): Adversarial availability state.

    Returns:
        None: No retrospective earlier quote is substituted and no unavailable drop disappears.
    """
    events = opportunity_inputs[2]
    records = [json.loads(line) for line in events.read_text().splitlines()]
    for value in records:
        quote = value.get("quote", {})
        if quote.get("frame") == 35:
            if mode == "closed":
                quote["betting_open"] = False
            elif mode == "missing-cost":
                quote["left_cost"] = None
            else:
                quote["frame"] = 50
    events.write_text("\n".join(json.dumps(item) for item in records) + "\n")
    report = _run(opportunity_inputs, tmp_path / "study")
    assert all(not item.eligible for item in report.entries if item.seconds == 0.5)
    assert all(item.rounds == 4 and item.eligible == 0 and item.trades == 0 for item in report.confirmation if item.seconds == 0.5)


@pytest.mark.parametrize("mode", ("overlap", "synthetic", "symlink", "budget", "backwards"))
def test_admission_rejects_unsafe_or_dependent_evidence(
    opportunity_inputs: tuple[Path, Path, Path],
    tmp_path: Path,
    mode: str,
) -> None:
    """
    Reject source overlap, unsupported provenance, symbolic files, byte overflow and reversed announcements.

    Args:
        opportunity_inputs (tuple[Path, Path, Path]): Synthetic source fixtures.
        tmp_path (Path): Isolated study root.
        mode (str): Deliberate evidence-boundary violation.

    Returns:
        None: Invalid inputs never produce an accepted final report.
    """
    development, confirmation, events = opportunity_inputs
    first = next(development.glob("round-*.json"))
    if mode == "overlap":
        (confirmation / "round-duplicate.json").write_bytes(first.read_bytes())
    elif mode == "synthetic":
        value = json.loads(first.read_bytes())
        value["source"] = "synthetic"
        first.write_text(json.dumps(value))
    elif mode == "symlink":
        (development / "round-link.json").symlink_to(first)
    elif mode == "backwards":
        lines = events.read_text().splitlines()
        lines[0], lines[3] = lines[3], lines[0]
        events.write_text("\n".join(lines) + "\n")
    model, training = load_model()
    with pytest.raises(ValueError):
        operations._admit((development,), (confirmation,), (events,), _settings(), model, training, 1 if mode == "budget" else 1024**2)
    assert not (tmp_path / "data/opportunity-report.json").exists()


def test_replay_copies_only_bound_public_data_and_detects_tampering(
    opportunity_inputs: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    """
    Exercise real seven-plot export and allowlisted replay, then detect independently edited entry evidence.

    Args:
        opportunity_inputs (tuple[Path, Path, Path]): Synthetic source fixtures.
        tmp_path (Path): Isolated evidence and replay roots.

    Returns:
        None: Private fields and unknown neighbors are omitted, with exact numerical and figure receipts retained.
    """
    output = tmp_path / "study"
    report = _run(opportunity_inputs, output)
    (output / "secret-neighbor.txt").write_text("never-export")
    replay = tmp_path / "replay"
    artifacts = replay_opportunity_report(output, replay)
    assert len(artifacts) == 7 and not (replay / "secret-neighbor.txt").exists()
    assert "never-export" not in (replay / "data/public-quotes.jsonl").read_text()
    assert operations.read_opportunity_report(replay) == report
    receipt = json.loads((replay / "data/opportunity-plot-index.json").read_bytes())
    assert receipt["artifacts_sha256"] == artifacts
    assert all(hashlib.sha256((replay / name).read_bytes()).hexdigest() == digest for name, digest in artifacts.items())
    entries = output / "data/entries.json"
    entries.write_text("[]")
    with pytest.raises(ValueError, match="changed after publication"):
        operations.read_opportunity_report(output)


def test_missing_and_partial_study_status(tmp_path: Path) -> None:
    """
    Report absent and interrupted work without starting or inventing a completed study.

    Args:
        tmp_path (Path): Isolated empty study root.

    Returns:
        None: Each durable phase marker has an explicit read-only status.
    """
    assert operations.study_status(tmp_path)["state"] == "absent"
    (tmp_path / "data").mkdir()
    (tmp_path / "data/specification.json").write_text("{}")
    assert operations.study_status(tmp_path)["state"] == "admitted"
    (tmp_path / "data/policy.json").write_text("{}")
    assert operations.study_status(tmp_path)["state"] == "policy-frozen"
