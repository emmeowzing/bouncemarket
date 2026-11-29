"""
Test whole-drop contact fitting, conditional decisions and source-bound offline necessity evidence.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cattrs
import pytest
from attrs import evolve
from bouncemarket.cli import main
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.physics.server.contact import ContactCorrection, ContactWeights
from bouncemarket.physics.server.mesh_records import MeshConfig
from bouncemarket.studies.necessity import fitting
from bouncemarket.studies.necessity.operations import run_study
from bouncemarket.studies.necessity.records import CallObservation, ContactExample, MethodDefinition, NecessitySettings
from bouncemarket.studies.necessity.rendering import _csv, render_report
from bouncemarket.studies.necessity.replay import hypothetical_call, replay_methods
from bouncemarket.studies.necessity.scoring import paired_gains, score_observations, study_conclusion
from bouncemarket.studies.necessity.statistics import paired_interval
from bouncemarket.studies.necessity.storage import read_report, study_status

from tests.support import analytic_round, canonical_round

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.trajectories.records import Trajectory


def _clock() -> Callable[[], float]:
    """
    Construct a deterministic synthetic scheduling clock without sleep-dependent tests.

    Returns:
        Callable[[], float]: Increasing clock advancing one tenth of a millisecond per query.
    """
    value = 0.0

    def tick() -> float:
        """
        Advance one explicit synthetic scheduler tick.

        Returns:
            float: Current strictly monotonic clock value.
        """
        nonlocal value
        value += 0.0001
        return value

    return tick


def _methods() -> tuple[MethodDefinition, ...]:
    """
    Bind the three frozen ablation identities for independent scoring fixtures.

    Returns:
        tuple[MethodDefinition, ...]: Zero-weight physics, one scalar and a seventeen-weight shared model.
    """
    weights = ContactWeights(((0.0, 0.0),) * 4, (0.0,) * 4, (0.0,) * 4, 0.0)
    return (
        MethodDefinition("published-physics", "Published", None, 0, True, "Synthetic scoring fixture"),
        MethodDefinition("calibrated-contact", "Scalar", ContactCorrection("constant"), 1, True, "Synthetic scoring fixture"),
        MethodDefinition("contact-nn", "Shared", ContactCorrection("shared", (weights,)), 17, True, "Synthetic scoring fixture"),
    )


def _row(method: str, round_id: str, probability: float, *, late: bool = False, uncertain: bool = False) -> CallObservation:
    """
    Construct a valid hypothetical shared-cutoff observation with an explicit payout rule.

    Args:
        method (str): Frozen ablation identity.
        round_id (str): Independent synthetic decision case.
        probability (float): Conditional point forecast.
        late (bool): Whether the forecast missed its compute deadline and must abstain.
        uncertain (bool): Whether all mass remains unresolved with zero-to-one bounds.

    Returns:
        CallObservation: One causal-cutoff decision with no actual market quote or order.
    """
    lower, upper = (0.0, 1.0) if uncertain else (probability, probability)
    pick = hypothetical_call(lower, upper, cost=0.5, minimum_edge=0.02) if not late else None
    return CallObservation(
        method,
        round_id,
        1.0,
        60,
        True,
        1.0 if late else 0.01,
        not late,
        probability,
        lower,
        upper,
        1.0 if uncertain else 0.0,
        3,
        3,
        pick,
        float(pick == "right") - 0.5 if pick is not None else 0.0,
        "right",
        "Synthetic decision fixture",
    )


def test_decisions_use_conditional_bounds_and_abstain_on_unresolved_mass() -> None:
    """
    Reject a confident midpoint when its unresolved probability bounds still admit a loss.

    Returns:
        None: Calls require a positive worst-case edge and no unavailable bound is forced into a side.
    """
    assert hypothetical_call(0, 1, cost=0.5, minimum_edge=0.02) is None
    assert hypothetical_call(0.4, 1, cost=0.5, minimum_edge=0.02) is None
    assert hypothetical_call(0.8, 1, cost=0.5, minimum_edge=0.02) == "right"
    assert hypothetical_call(0, 0.2, cost=0.5, minimum_edge=0.02) == "left"
    assert hypothetical_call(None, None, cost=0.5, minimum_edge=0.02) is None
    for lower, upper in ((0.5, None), (0.9, 0.1), (float("nan"), 1.0)):
        with pytest.raises(ValueError):
            hypothetical_call(lower, upper, cost=0.5, minimum_edge=0.02)


def test_paired_evidence_counts_drops_and_requires_both_non_neural_controls() -> None:
    """
    Compare known independent paired losses and retain late forecasts as hypothetical abstentions.

    Returns:
        None: Positive, incomplete, unresolved and malformed comparison paths are distinguished.
    """
    settings = NecessitySettings(times=(1.0,), primary_seconds=1.0, minimum_test_drops=4, bootstrap_samples=100)
    methods = _methods()
    observations = tuple(
        _row(method.key, f"drop-{index}", probability)
        for index in range(8)
        for method, probability in zip(methods, (0.4, 0.49, 0.8), strict=True)
    )
    metrics = score_observations(observations, methods, settings)
    gains = paired_gains(observations, settings)
    assert all(item.forecast_pairs == item.decision_pairs == 8 for item in gains)
    assert all(item.brier_interval is not None and item.brier_interval[0] > 0 for item in gains)
    assert all(item.utility_interval is not None and item.utility_interval[0] > 0 for item in gains)
    assert "improved held-out" in study_conclusion(gains, metrics, methods, settings)
    late = tuple(
        _row(item.method, item.round_id, float(item.probability_right), late=item.method == "contact-nn" and item.round_id == "drop-0")
        for item in observations
        if item.probability_right is not None
    )
    late_metrics = score_observations(late, methods, settings)
    assert "full common-drop" in study_conclusion(paired_gains(late, settings), late_metrics, methods, settings)
    unresolved = tuple(_row(item.method, item.round_id, 0.5, uncertain=True) for item in observations)
    no_calls = score_observations(unresolved, methods, settings)
    assert all(item.calls == 0 and item.utility_per_drop == 0 for item in no_calls)
    assert "all methods abstained" in study_conclusion(paired_gains(unresolved, settings), no_calls, methods, settings)
    with pytest.raises(ValueError, match="exactly one"):
        score_observations(observations + observations[:1], methods, settings)
    with pytest.raises(ValueError, match="payout"):
        score_observations((evolve(observations[0], utility=100.0), *observations[1:]), methods, settings)
    with pytest.raises(ValueError, match="same held-out"):
        score_observations((evolve(observations[0], outcome="left", utility=0.5), *observations[1:]), methods, settings)
    assert paired_interval((1.0,), seed=7, samples=100) is None
    assert paired_interval((1.0, 1.0, 1.0), seed=7, samples=100) == (1.0, 1.0)
    with pytest.raises(ValueError):
        paired_interval((float("inf"), 0.0), seed=7, samples=100)


def test_shared_network_learns_local_speed_residuals_without_pin_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Fit an analytic shared speed-dependent law and evaluate new independent contact observations.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped geometry-observation boundary for an explicit synthetic law.

    Returns:
        None: Seventeen shared parameters improve over one scalar without learning pin identity or outer-test labels.
    """
    training = tuple(analytic_round(f"train-{index}", x=30 + index) for index in range(6))
    validation = tuple(analytic_round(f"validate-{index}", x=50 + index) for index in range(3))

    def examples(rounds: tuple[Trajectory, ...], *, quantization: float = 0.1) -> tuple[ContactExample, ...]:
        """
        Project a known local-speed restitution law independently of any collider number.

        Args:
            rounds (tuple[Trajectory, ...]): Explicit development identities only.
            quantization (float): Accepted production uncertainty input; these exact synthetic targets have no rounding error.

        Returns:
            tuple[ContactExample, ...]: Exact synthetic training targets, distinct from inferred real contact ratios.
        """
        return tuple(
            ContactExample(item.round_id, 20 + index * 8, "pin", f"pin:{index}", 50 + index * 50, 20.0, 0.76 + index * 0.025)
            for item in rounds
            for index in range(6)
        )

    monkeypatch.setattr(fitting, "contact_examples", examples)
    settings = NecessitySettings(epochs=250, bootstrap_samples=100)
    fit = fitting.fit_controls(training, validation, settings, timestamp=lambda: "2026-11-28T00:00:00+00:00")
    assert fit.methods[2].available and fit.methods[2].learned_parameters == 17
    assert fit.methods[2].correction is not None and fit.methods[2].correction.kind == "shared"
    assert "insufficient" in fit.material_selection
    held_out = examples((analytic_round("outer-test-only"),))
    losses = {item.method: item.normal_velocity_mse for item in fitting.contact_losses(held_out, fit.methods)}
    assert losses["contact-nn"] < losses["calibrated-contact"] * 0.3
    assert all(item.round_id != "outer-test-only" for item in fit.observations)
    renamed_pins = tuple(evolve(item, collider="pin:37") for item in held_out)
    assert fitting.contact_losses(renamed_pins, fit.methods) == fitting.contact_losses(held_out, fit.methods)


@pytest.mark.parametrize("material_difference", [False, True])
def test_material_split_requires_independent_validation_gain(monkeypatch: pytest.MonkeyPatch, material_difference: bool) -> None:
    """
    Admit extra pin/wall weights only when supported validation drops distinguish their behavior.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped observation and fixed-candidate fitting boundaries.
        material_difference (bool): Whether validation truth supports two distinct restitution laws.

    Returns:
        None: More weights are selected for supported held-out gain and rejected when shared behavior suffices.
    """
    training = tuple(analytic_round(f"train-{index}", x=30 + index) for index in range(6))
    validation = tuple(analytic_round(f"validate-{index}", x=50 + index) for index in range(4))

    def examples(rounds: tuple[Trajectory, ...], *, quantization: float = 0.1) -> tuple[ContactExample, ...]:
        """
        Supply well-supported synthetic coarse materials without a pin-index model input.

        Args:
            rounds (tuple[Trajectory, ...]): Source identities already assigned to a development partition.
            quantization (float): Accepted production uncertainty input; these exact synthetic targets have no rounding error.

        Returns:
            tuple[ContactExample, ...]: Local observations with either shared or differing coarse material truth.
        """
        rows: list[ContactExample] = []
        for item in rounds:
            for material in ("pin", "wall"):
                kind: Literal["pin", "wall"] = "pin" if material == "pin" else "wall"
                value = (0.8 if material == "pin" else 0.9) if material_difference else 0.85
                rows.extend(
                    ContactExample(item.round_id, 10 + index * 8, kind, "pin:37" if kind == "pin" else "wall:left", 100.0, 20.0, value)
                    for index in range(4)
                )
        return tuple(rows)

    def fixed_network(examples: tuple[ContactExample, ...], settings: NecessitySettings, *, split: bool) -> ContactCorrection:
        """
        Supply independently specified candidates so the test isolates material-selection evidence.

        Args:
            examples (tuple[ContactExample, ...]): Admitted training evidence, excluded from this deterministic candidate constructor.
            settings (NecessitySettings): Predeclared comparison choices.
            split (bool): Whether the higher-capacity coarse material candidate was requested.

        Returns:
            ContactCorrection: Exact shared or pin/wall synthetic candidate.
        """
        base = ContactWeights(((0.0, 0.0),) * 4, (0.0,) * 4, (0.0,) * 4, 0.0)
        weights = (evolve(base, output_bias=-1 / 3), evolve(base, output_bias=1 / 3)) if split else (base,)
        return ContactCorrection("pin-wall" if split else "shared", weights)

    monkeypatch.setattr(fitting, "contact_examples", examples)
    monkeypatch.setattr(fitting, "_neural", fixed_network)
    fit = fitting.fit_controls(
        training, validation, NecessitySettings(bootstrap_samples=100), timestamp=lambda: "2026-11-28T00:00:00+00:00"
    )
    correction = fit.methods[2].correction
    assert correction is not None
    assert correction.kind == ("pin-wall" if material_difference else "shared")
    assert fit.methods[2].learned_parameters == (34 if material_difference else 17)
    assert fit.split_gain_interval is not None
    assert (fit.split_gain_interval[0] > 0) == material_difference


def test_replay_uses_causal_prefixes_and_retains_partial_budget_failures() -> None:
    """
    Poison buffered future coordinates while preserving an identical current observation.

    Returns:
        None: Forecasts ignore future coordinates and a total-budget failure does not produce completed evidence.
    """
    trajectory = analytic_round()
    poisoned = evolve(trajectory, samples=tuple(sample if sample.frame <= 6 else evolve(sample, x=190.0) for sample in trajectory.samples))
    settings = NecessitySettings(
        times=(0.1,),
        primary_seconds=0.1,
        forecast_seconds=0.001,
        mesh=MeshConfig(initial_cells=1, new_points_per_update=4, max_points=4, max_cells=1, horizon=100),
    )
    original_rows: list[CallObservation] = []
    changed_rows: list[CallObservation] = []
    first = replay_methods((trajectory,), _methods(), settings, clock=_clock(), deadline=100, on_observation=original_rows.append)
    second = replay_methods((poisoned,), _methods(), settings, clock=_clock(), deadline=100, on_observation=changed_rows.append)
    assert first == second
    assert first == tuple(original_rows) and second == tuple(changed_rows)
    with pytest.raises(ValueError, match="budget expired"):
        replay_methods((trajectory,), _methods(), settings, clock=_clock(), deadline=0.0001, on_observation=original_rows.append)


def test_offline_study_retains_partitions_and_saved_data_rendering(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Exercise actual geometry, source copies, unavailable model evidence and render-only CLI results.

    Args:
        tmp_path (Path): Isolated owned study and presentation destinations.
        capsys (pytest.CaptureFixture[str]): Captured machine-readable command output.

    Returns:
        None: Independent source bindings, raw artifact hashes, strict reports and read-only operations are verified.
    """
    rounds = tuple(canonical_round(f"synthetic-{index}", start=137.001 + index * 7.123) for index in range(8))
    settings = NecessitySettings(
        times=(0.1,),
        primary_seconds=0.1,
        forecast_seconds=0.001,
        minimum_contacts=10000,
        bootstrap_samples=100,
        mesh=MeshConfig(initial_cells=1, new_points_per_update=4, max_points=4, max_cells=1, horizon=100),
    )
    output = tmp_path / "study"
    report = run_study(
        rounds,
        output,
        settings,
        source_revision="a" * 40,
        clock=_clock(),
        timestamp=lambda: "2026-11-28T00:00:00+00:00",
        allow_synthetic=True,
    )
    restored = read_report(output / "data/necessity-report.json")
    assert restored == report
    assert _csv(report) == _csv(restored)
    assert b"\r" not in _csv(report)
    assert "synthetic control" in report.conclusion
    assert not report.fit.methods[2].available
    assert {item.motion_sha256 for item in report.specification.sources} == {motion_fingerprint(item) for item in rounds}
    test_ids = {item.round_id for item in report.specification.sources if item.partition == "test"}
    assert {item.round_id for item in report.observations} == test_ids
    assert not test_ids.intersection(item.round_id for item in report.fit.observations)
    assert study_status(output)["state"] == "complete"
    assert main(["necessity-study", "--output", str(output), "results", "--method-prefix", "contact-nn"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(result["methods"]) == 1 and result["methods"][0]["key"] == "contact-nn"
    presentation = tmp_path / "presentation"
    artifacts = render_report(restored, presentation)
    assert len(artifacts) == 6
    assert artifacts == {name: hashlib.sha256((presentation / name).read_bytes()).hexdigest() for name in artifacts}
    assert not (presentation / "data/rounds").exists()
    assert "[Original independent source drops](data/rounds/)" not in (presentation / "README.md").read_text()
    subprocess.run([sys.executable, "-m", "mdformat", "--check", str(presentation / "README.md")], check=True, capture_output=True)
    receipt = json.loads((presentation / "data/necessity-artifacts.json").read_bytes())
    assert receipt["retrained"] is receipt["forecasts_recomputed"] is False
    with pytest.raises(ValueError, match="new presentation"):
        render_report(restored, presentation)
    assert main(["necessity-study", "--output", str(tmp_path / "unstarted"), "status"]) == 0
    assert json.loads(capsys.readouterr().out)["results_available"] is False
    assert main(["necessity-study", "--output", str(tmp_path / "unstarted"), "results"]) == 1
    assert json.loads(capsys.readouterr().out)["available"] is False
    with pytest.raises(ValueError, match="synthetic controls separate"):
        run_study(
            rounds,
            tmp_path / "undeclared",
            settings,
            source_revision="a" * 40,
            clock=_clock(),
            timestamp=lambda: "2026-11-28T00:00:00+00:00",
        )
    changed = json.loads((output / "data/necessity-report.json").read_bytes())
    changed["fit"]["methods"][0]["learned_parameters"] = True
    (tmp_path / "invalid.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Malformed"):
        read_report(tmp_path / "invalid.json")
    assert cattrs.unstructure(report) == cattrs.unstructure(restored)
