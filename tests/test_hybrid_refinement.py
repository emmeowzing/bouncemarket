"""
Verify explicit finite-support recovery, conservative point regularization and independent confirmation gates.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import pytest
from attrs import evolve
from bouncemarket.game.board import Board
from bouncemarket.physics.server.hypotheses import HypothesisSettings, SequentialHypotheses
from bouncemarket.physics.server.records import ServerState
from bouncemarket.physics.server.solver import ServerRollout
from bouncemarket.studies.hybrid import refinement
from bouncemarket.studies.hybrid.predictor import HybridArtifact, HybridPredictor
from bouncemarket.studies.hybrid.records import HybridMethod, HybridObservation, HybridReport, HybridSettings, RefinementSettings
from bouncemarket.studies.hybrid.refinement import _admit, _calibrate, qualify_refinement, read_refinement_report, refine_contact_methods
from bouncemarket.studies.hybrid.scoring import score_hybrid
from bouncemarket.studies.necessity.storage import write_record
from bouncemarket.trajectories.records import Sample, Trajectory
from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory

from tests.support import canonical_round

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.studies.hybrid.records import RefinementCutoff
    from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue


def test_support_loss_recovery_declares_new_prior_and_preserves_issued_values() -> None:
    """
    Recover from exhausted finite support using a newer measured anchor without reviving earlier rejected paths.

    Returns:
        None: Recovery, causal immutability and same-frame memoization hold while the original policy remains absorbing.
    """
    board = Board(200, 400, 2, 1, 350, (), 0, 5)
    cursor = ServerRollout.from_state(board, ServerState(80, 350, 0, 100), frames=60)
    cursor.advance(240)
    trajectory = Trajectory(
        "short-native",
        "synthetic",
        board,
        tuple(Sample(index, round(state.x, 1), round(state.y, 1)) for index, state in enumerate(cursor.states)),
        incomplete_reason="Known short native free-flight fixture",
    )
    shifted = evolve(
        trajectory,
        samples=tuple(evolve(sample, x=sample.x + 20) if sample.frame >= 5 else sample for sample in trajectory.samples),
    )
    ticks = itertools.count()

    def clock() -> float:
        """
        Advance a deterministic scheduling clock without sleep or elapsed-time dependence.

        Returns:
            float: Increasing synthetic seconds.
        """
        return next(ticks) * 0.00001

    original = SequentialHypotheses(trajectory.board, HypothesisSettings(candidates=8, horizon=60))
    recovered = SequentialHypotheses(
        trajectory.board, HypothesisSettings(candidates=8, horizon=60, anchor_strategy="latest", recover_on_empty=True)
    )
    first = recovered.update(shifted, 3, budget_seconds=0.01, clock=clock)
    old_paths = tuple(recovered._hypotheses)
    original.update(shifted, 3, budget_seconds=0.01, clock=clock)
    assert original.update(shifted, 8, budget_seconds=0.01, clock=clock).compatible == 0
    replacement = recovered.update(shifted, 8, budget_seconds=0.01, clock=clock)
    assert replacement.reanchors == 1 and replacement.anchor_frame == 8 and replacement.compatible > 0
    assert first.frame == 3 and first.reanchors == 0
    assert all(item.rejected for item in old_paths)
    assert all(all(item is not previous for previous in old_paths) for item in recovered._hypotheses)
    assert recovered.update(shifted, 8, budget_seconds=0.01, clock=clock) is replacement
    with pytest.raises(ValueError, match="rewritten"):
        recovered.update(trajectory, 9, budget_seconds=0.01, clock=clock)


def test_regularization_matches_runtime_and_never_narrows_raw_support() -> None:
    """
    Keep replay calibration identical to portable inference without inventing narrower physical support.

    Returns:
        None: A single surviving sampled landing is shrunk, unresolved bounds remain wide and zero strength preserves legacy values.
    """
    row = HybridObservation("calibration", "raw", "round-a", 3, True, 1.0, 1.0, 1.0, 0, 0.01, True, 1, 2, True, "Finite fixture")
    calibrated = _calibrate((row,), scale=0.5, pseudocount=4, method="candidate")[0]
    assert calibrated.probability_right == pytest.approx(0.55)
    assert calibrated.lower == pytest.approx(0.55) and calibrated.upper == 1
    unresolved = _calibrate((evolve(row, probability_right=0.5, lower=0, upper=1),), scale=0, pseudocount=64, method="candidate")[0]
    assert unresolved.lower == 0 and unresolved.upper == 1
    assert _calibrate((row,), scale=1, pseudocount=0, method="raw") == (row,)

    # Real deterministic inference exercises the exported artifact's identical calibration arithmetic.
    board = Board(200, 400, 2, 1, 350, (), 0, 5)
    cursor = ServerRollout.from_state(board, ServerState(80, 350, 0, 100), frames=60)
    cursor.advance(240)
    trajectory = Trajectory(
        "short-native",
        "synthetic",
        board,
        tuple(Sample(index, round(state.x, 1), round(state.y, 1)) for index, state in enumerate(cursor.states)),
        incomplete_reason="Known short native free-flight fixture",
    )
    raw_artifact = HybridArtifact(
        "hybrid-contact-v1", "fixture", None, HypothesisSettings(candidates=4, horizon=60), 0.01, 1, (), (), "synthetic-contract", "a" * 40
    )
    raw_clock = itertools.count()
    adjusted_clock = itertools.count()
    raw = HybridPredictor(raw_artifact, lambda: next(raw_clock) * 0.00001)(trajectory, 3)
    adjusted = HybridPredictor(evolve(raw_artifact, calibration_scale=0.5, support_pseudocount=4), lambda: next(adjusted_clock) * 0.00001)(
        trajectory, 3
    )
    assert raw.hypotheses is not None and raw.probability_right is not None
    assert raw.probability_right == 0
    count = raw.hypotheses.compatible
    assert adjusted.probability_right == pytest.approx(0.5 + 0.5 * count / (count + 4) * (raw.probability_right - 0.5))
    assert adjusted.lower is not None and adjusted.upper is not None and raw.lower is not None and raw.upper is not None
    assert adjusted.lower <= raw.lower and adjusted.upper >= raw.upper


def _confirmation(*, missing: bool = False, late: bool = False) -> tuple[HybridObservation, ...]:
    """
    Construct independent known confirmation pairs without training or reusing outcome rows.

    Args:
        missing (bool): Remove one candidate forecast while preserving its eligible drop.
        late (bool): Exceed the declared full-call latency on every candidate.

    Returns:
        tuple[HybridObservation, ...]: Ten matched binary outcomes, with explicit missing/late evidence.
    """
    result = []
    for index in range(10):
        truth = bool(index % 2)
        for key, probability in (("direct-default", 0.6 if truth else 0.4), ("candidate", 0.9 if truth else 0.1)):
            unavailable = key == "candidate" and (missing and index == 0 or late)
            result.append(
                HybridObservation(
                    "confirmation",
                    key,
                    f"round-{index}",
                    3,
                    True,
                    None if unavailable else probability,
                    None,
                    None,
                    0,
                    0.2 if key == "candidate" and late else 0.001,
                    not (key == "candidate" and late),
                    4,
                    2,
                    truth,
                    "Independent fixture",
                )
            )
    return tuple(result)


def test_confirmation_requires_score_accuracy_coverage_and_independent_count() -> None:
    """
    Reject better-looking results when freshness/cohort, availability or timing requirements are not met.

    Returns:
        None: All qualification gates are exercised using known independent paired losses and disjoint method identities.
    """
    settings = RefinementSettings(minimum_confirmation=10, bootstrap_samples=100)
    good = qualify_refinement(_confirmation(), settings)
    assert good.qualifies and good.brier_gain == pytest.approx(0.15)
    assert good.gain_interval is not None and good.gain_interval[0] > 0
    assert not qualify_refinement(_confirmation(), evolve(settings, minimum_confirmation=11)).qualifies
    assert any("availability" in reason for reason in qualify_refinement(_confirmation(missing=True), settings).reasons)
    assert any("latency" in reason for reason in qualify_refinement(_confirmation(late=True), settings).reasons)
    reversed_rows = tuple(
        evolve(item, probability_right=1 - item.probability_right)
        if item.method == "candidate" and item.probability_right is not None
        else item
        for item in _confirmation()
    )
    assert not qualify_refinement(reversed_rows, settings).qualifies
    mismatched = (*_confirmation()[:-1], evolve(_confirmation()[-1], outcome_right=False))
    with pytest.raises(ValueError, match="matching"):
        qualify_refinement(mismatched, settings)


def _refinement_inputs(root: Path) -> tuple[Path, Path, Path]:
    """
    Retain explicitly generated protocol fixtures with independent old/new motion and observed public frame cutoffs.

    Args:
        root (Path): Isolated temporary fixture root.

    Returns:
        tuple[Path, Path, Path]: Original report, separate new captures and their public quote event file.
    """
    original = tuple(evolve(canonical_round(f"prior-{index}", start=160 + index), source="historical") for index in range(4))
    fresh = tuple(evolve(canonical_round(f"fresh-{index}", start=170 + index), source="historical") for index in range(6))
    settings = HybridSettings(
        depths=(1,),
        seeds=(7,),
        epochs=1,
        times=(0.5,),
        primary_seconds=0.5,
        calibration_drops=2,
        forecast_seconds=0.001,
        hypotheses=HypothesisSettings(candidates=4, horizon=60),
    )
    methods = tuple(
        HybridMethod(key, "synthetic-control", (), None, None, 0, "Synthetic native protocol fixture", None)
        for key in ("published-physics", "native-shallow", "raw-shallow")
    )
    report = HybridReport(
        settings,
        "a" * 40,
        {},
        {},
        "b" * 64,
        {phase: (item.round_id,) for phase, item in zip(("training", "selection", "calibration", "test"), original, strict=True)},
        "2026-11-29T00:00:00+00:00",
        "2026-11-29T00:00:00+00:00",
        "2026-11-29T00:00:00+00:00",
        methods,
        "published-physics",
        1,
        (),
        (),
        {},
        {},
        False,
        "Explicitly generated protocol fixture",
    )
    prior, data, events = root / "prior/hybrid-report.json", root / "fresh", root / "events.jsonl"
    write_record(report, prior)
    (prior.parent / "rounds").mkdir()
    for item in original:
        save_trajectory(item, prior.parent / "rounds" / f"round-{item.round_id}.json")
    data.mkdir()
    rows: list[dict[str, object]] = [{"event": "account_update", "synthetic_private_field": "excluded-protocol-sentinel"}]
    for item in fresh:
        save_trajectory(item, data / f"round-{item.round_id}.json")
        rows.extend(
            {"event": "quote_forecast", "quote": {"round_id": item.round_id, "frame": frame, "betting_open": opened}}
            for frame, opened in ((5, True), (11, True), (17, True), (23, True), (29, True), (35, False))
        )
    events.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return prior, data, events


def test_refinement_freezes_before_confirmation_and_saved_reader_rejects_missing_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Exercise real source admission, cutoff selection, bounded inference, calibration, confirmation and stored-evidence checks.

    Args:
        tmp_path (Path): Isolated synthetic public protocol evidence.
        monkeypatch (pytest.MonkeyPatch): Freeze-boundary observer without replacing the real replay computation.

    Returns:
        None: Observed admission, candidate freeze, complete saved coverage and excluded private projections are verified.
    """
    source, data, events = _refinement_inputs(tmp_path)
    settings = RefinementSettings(
        selection_rounds=2,
        calibration_rounds=2,
        minimum_confirmation=2,
        times=(0.5,),
        primary_seconds=0.5,
        forecast_seconds=0.001,
        bootstrap_samples=100,
    )
    destination = tmp_path / "refined"
    real_replay = refinement._replay
    real_predict = HybridPredictor.__call__
    confirmed: list[str] = []
    observed_frames: list[int] = []

    def observe_frame(predictor: HybridPredictor, trajectory: Trajectory, frame: int) -> ForecastValue:
        """
        Observe actual native prediction calls while preserving the real stateful computation.

        Args:
            predictor (HybridPredictor): Round-owned frozen contact predictor.
            trajectory (Trajectory): Actual announced causal prefix with later truth removed.
            frame (int): Current announced frame, including intermediate updates before the scored cutoff.

        Returns:
            ForecastValue: The unmodified real native forecast.
        """
        observed_frames.append(frame)
        return real_predict(predictor, trajectory, frame)

    def observe_freeze(
        rounds: tuple[Trajectory, ...],
        artifacts: dict[str, HybridArtifact],
        cutoffs: tuple[RefinementCutoff, ...],
        announcements: dict[str, tuple[tuple[int, bool], ...]],
        *,
        phase: str,
        direct: ForecastMethod,
        settings: RefinementSettings,
        clock: Callable[[], float],
        deadline: float,
    ) -> tuple[HybridObservation, ...]:
        """
        Assert the selected model and calibration are durable before untouched confirmation reaches the real evaluator.

        Args:
            rounds (tuple[Trajectory, ...]): Assigned independent cohort.
            artifacts (dict[str, HybridArtifact]): Already frozen contact candidates.
            cutoffs (tuple[RefinementCutoff, ...]): Recorded actual announcement frame/admission.
            announcements (dict[str, tuple[tuple[int, bool], ...]]): Full observed update sequence, including intermediate frames.
            phase (str): Requested comparison phase.
            direct (ForecastMethod): Fixed current default.
            settings (RefinementSettings): Predeclared comparison contract.
            clock (Callable[[], float]): Explicit deterministic scheduling clock.
            deadline (float): Overall allowed clock boundary.

        Returns:
            tuple[HybridObservation, ...]: Actual unmodified replay results.
        """
        if phase == "confirmation":
            assert (destination / "candidate.json").is_file()
            assert json.loads((destination / "selection.json").read_text())["confirmation_outcomes_used"] is False
            confirmed.extend(item.round_id for item in rounds)
        return real_replay(
            rounds, artifacts, cutoffs, announcements, phase=phase, direct=direct, settings=settings, clock=clock, deadline=deadline
        )

    monkeypatch.setattr(refinement, "_replay", observe_freeze)
    monkeypatch.setattr(HybridPredictor, "__call__", observe_frame)
    ticks = itertools.count()
    report = refine_contact_methods(
        source,
        (data,),
        events,
        destination,
        settings,
        source_revision="c" * 40,
        timestamp=lambda: "2026-11-29T00:00:00+00:00",
        clock=lambda: next(ticks) * 0.00001,
    )
    assert confirmed == list(report.partitions["confirmation"])
    assert set(observed_frames) == {5, 11, 17, 23, 29}
    assert all(item.frame == 29 and item.betting_open for item in report.cutoffs)
    assert read_refinement_report(destination / "refinement-report.json") == report
    assert "excluded-protocol-sentinel" not in (destination / "specification.json").read_text()
    assert all(
        len(set(report.partitions[left]).intersection(report.partitions[right])) == 0
        for left, right in (("selection", "calibration"), ("calibration", "confirmation"), ("selection", "confirmation"))
    )
    published = tmp_path / "study"
    exported = refinement.export_refinement(destination, source, (data,), (events,), published)
    assert "refinement-confirmation.png" in exported
    announcements = published / "data/refinement/market-announcements.jsonl"
    projections = [json.loads(line) for line in announcements.read_text().splitlines()]
    assert all(set(row["quote"]) == {"round_id", "frame", "betting_open"} for row in projections)
    assert len(projections) == 36
    assert all("excluded-protocol-sentinel" not in path.read_text() for path in published.rglob("*.json*"))
    for item in _admit(source, (data,), events, max_bytes=256 * 1024**2).fresh:
        assert load_trajectory(published / f"data/refinement/rounds/round-{item.round_id}.json") == item
    with pytest.raises(ValueError, match="unused"):
        refinement.export_refinement(destination, source, (data,), (events,), published)

    # The original single-stream receipt used a different label, with the same bytes and every other binding intact.
    legacy_inputs = dict(report.inputs_sha256)
    legacy_inputs["market-events"] = legacy_inputs.pop("market-events-0")
    legacy = evolve(report, inputs_sha256=legacy_inputs)
    saved_report = destination / "refinement-report.json"
    saved_report.write_text(json.dumps(cattrs.unstructure(legacy)))
    legacy_study = tmp_path / "legacy-study"
    refinement.export_refinement(destination, source, (data,), (events,), legacy_study)
    receipt = json.loads((legacy_study / "data/refinement/export-index.json").read_text())
    assert receipt["input_label_aliases"] == {"market-events": "market-events-0"}
    assert (legacy_study / "data/refinement/refinement-report.json").read_bytes() == saved_report.read_bytes()
    saved_report.write_text(json.dumps(cattrs.unstructure(report)))

    # Counterfactual confirmation labels can change the final scores, never the chosen model or calibration bytes.
    monkeypatch.setattr(refinement, "_replay", real_replay)
    for identity in report.partitions["confirmation"]:
        path = data / f"round-{identity}.json"
        item = load_trajectory(path)
        path.write_text(json.dumps(cattrs.unstructure(evolve(item, outcome="left" if item.outcome == "right" else "right"))))
    alternate_ticks = itertools.count()
    alternate = tmp_path / "counterfactual"
    refine_contact_methods(
        source,
        (data,),
        events,
        alternate,
        settings,
        source_revision="c" * 40,
        timestamp=lambda: "2026-11-29T00:00:00+00:00",
        clock=lambda: next(alternate_ticks) * 0.00001,
    )
    assert (alternate / "candidate.json").read_bytes() == (destination / "candidate.json").read_bytes()

    # Removing an inconvenient observation must fail even after an attacker recomputes descriptive metric fields.
    payload = cattrs.unstructure(report)
    truncated = report.observations[:-2]
    payload["observations"] = cattrs.unstructure(truncated)
    payload["metrics"] = cattrs.unstructure(score_hybrid(truncated))
    payload["decision"] = cattrs.unstructure(qualify_refinement(truncated, settings))
    (destination / "refinement-report.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Qualification|ownership|cohort|candidate"):
        read_refinement_report(destination / "refinement-report.json")


def test_refinement_admission_rejects_reused_motion_and_oversized_event_lines(tmp_path: Path) -> None:
    """
    Reject false fresh confirmation and oversized stream payloads before any model replay can start.

    Args:
        tmp_path (Path): Isolated generated original/new protocol evidence.

    Returns:
        None: Renamed development motion, malformed public admission, byte limits and symlink inputs are refused.
    """
    source, data, events = _refinement_inputs(tmp_path)
    with pytest.raises(ValueError, match="byte allowance"):
        _admit(source, (data,), events, max_bytes=10)
    first = data / "round-fresh-0.json"
    preserved = first.read_bytes()
    original = load_trajectory(source.parent / "rounds/round-prior-0.json")
    first.write_text(json.dumps(cattrs.unstructure(evolve(original, round_id="fresh-0"))))
    with pytest.raises(ValueError, match="reuse"):
        _admit(source, (data,), events, max_bytes=256 * 1024**2)
    first.write_bytes(preserved)
    saved_events = events.read_bytes()
    events.write_text(json.dumps({"event": "quote_forecast", "quote": {"round_id": "fresh-0", "frame": "29", "betting_open": True}}) + "\n")
    with pytest.raises(ValueError, match="nonnegative frame"):
        _admit(source, (data,), events, max_bytes=256 * 1024**2)
    events.write_bytes(b"x" * (128 * 1024 + 1))
    with pytest.raises(ValueError, match="line allowance"):
        _admit(source, (data,), events, max_bytes=256 * 1024**2)
    events.write_bytes(saved_events)
    first.unlink()
    first.symlink_to(source.parent / "rounds/round-prior-0.json")
    with pytest.raises(ValueError, match="symbolic links"):
        _admit(source, (data,), events, max_bytes=256 * 1024**2)


def test_refinement_input_change_preserves_candidate_but_refuses_final_report(tmp_path: Path) -> None:
    """
    Detect source changes after the model freeze without accepting a final confirmation receipt.

    Args:
        tmp_path (Path): Isolated generated evidence and exclusive refinement destination.

    Returns:
        None: The frozen candidate remains recoverable while changed input bytes prevent a completed report.
    """
    source, data, events = _refinement_inputs(tmp_path)
    destination = tmp_path / "changed-input"
    settings = RefinementSettings(
        selection_rounds=2,
        calibration_rounds=2,
        minimum_confirmation=2,
        times=(0.5,),
        primary_seconds=0.5,
        forecast_seconds=0.001,
        bootstrap_samples=100,
    )
    ticks = itertools.count()
    changed = False

    def clock() -> float:
        """
        Mutate the retained stream only after the candidate has frozen, at the first confirmation scheduling boundary.

        Returns:
            float: Deterministic synthetic monotonic seconds.
        """
        nonlocal changed
        if not changed and (destination / "candidate.json").is_file():
            with events.open("ab") as stream:
                stream.write(b"\n")
            changed = True
        return next(ticks) * 0.00001

    with pytest.raises(ValueError, match="changed during execution"):
        refine_contact_methods(
            source,
            (data,),
            events,
            destination,
            settings,
            source_revision="c" * 40,
            timestamp=lambda: "2026-11-29T00:00:00+00:00",
            clock=clock,
        )
    assert changed and (destination / "candidate.json").is_file()
    assert not (destination / "refinement-report.json").exists()


def test_refinement_population_grid_and_multiple_streams_preserve_coverage(tmp_path: Path) -> None:
    """
    Exercise explicit work/population choices and multiple recorded streams without replacing the original frozen contact laws.

    Args:
        tmp_path (Path): Isolated generated original/new evidence and separate event streams.

    Returns:
        None: Every declared method/population/history case is retained, both streams are bound, and saved results validate.
    """
    source, data, events = _refinement_inputs(tmp_path)
    early, later = tmp_path / "early.jsonl", tmp_path / "later.jsonl"
    rows: tuple[list[str], list[str]] = ([], [])
    for line in events.read_text().splitlines():
        event = json.loads(line)
        group = 0 if event.get("event") != "quote_forecast" or int(event["quote"]["round_id"].rsplit("-", 1)[1]) < 3 else 1
        rows[group].append(line + "\n")
    early.write_text("".join(rows[0]))
    later.write_text("".join(rows[1]))
    settings = RefinementSettings(
        selection_rounds=2,
        calibration_rounds=2,
        minimum_confirmation=2,
        times=(0.5,),
        primary_seconds=0.5,
        forecast_seconds=0.001,
        bootstrap_samples=100,
        methods=("published-physics",),
        candidate_counts=(8, 16),
        history_windows=(6, 30),
        anchor_policies=("recent-recovery",),
    )
    ticks = itertools.count()
    destination = tmp_path / "population-grid"
    report = refine_contact_methods(
        source,
        (data,),
        (early, later),
        destination,
        settings,
        source_revision="d" * 40,
        timestamp=lambda: "2026-11-29T00:00:00+00:00",
        clock=lambda: next(ticks) * 0.00001,
    )
    assert len(report.candidate_methods) == 4
    assert {key for key in report.inputs_sha256 if key.startswith("market-events-")} == {"market-events-0", "market-events-1"}
    assert read_refinement_report(destination / "refinement-report.json") == report
    with pytest.raises(ValueError, match="bounded refinement"):
        evolve(settings, methods=("published-physics", "native-shallow", "raw-shallow", "selected"), candidate_counts=(4, 8, 16, 64))
