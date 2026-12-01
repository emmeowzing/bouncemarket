"""
Run cold-start walk-forward tuner campaigns and retain exact causal decisions with separate later evidence.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import platform
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from typing import Literal

import cattrs
import numpy as np
import torch
from attrs import evolve

from bouncemarket.learning.tuning.neural import TARGET_SCALE_FLOOR, LossSurrogate, economic_training_target, propose_controls
from bouncemarket.learning.tuning.portfolio import advance, replay, score_path
from bouncemarket.learning.tuning.records import PaperState, PaperStep, ParameterBounds, QuoteRound, ReplayPath, TuningProposal
from bouncemarket.storage import publish_bytes
from bouncemarket.studies.necessity.statistics import paired_interval
from bouncemarket.studies.tuner.data import read_tuner_input
from bouncemarket.studies.tuner.records import LossSurfacePoint, StudyArm, TunerInput, TunerStudyReport, TunerStudySettings
from bouncemarket.trajectories.serialization import record_converter
from bouncemarket.visualization.provenance import source_digests

__all__ = ["run_campaign", "run_tuner_study", "read_tuner_report", "primary_comparison"]

_LOGGER = logging.getLogger(__name__)
_RUNTIME = (
    "learning/tuning/records.py",
    "learning/tuning/neural.py",
    "learning/tuning/portfolio.py",
    "game/purchase.py",
    "studies/tuner/data.py",
    "studies/tuner/records.py",
    "studies/tuner/operations.py",
    "studies/necessity/statistics.py",
    "learning/tuning/runtime.py",
    "game/automation.py",
    "studies/live/market.py",
    "cli/commands/automation.py",
)
_METHODS: tuple[Literal["fixed", "neural", "grid", "cash"], ...] = ("fixed", "neural", "grid", "cash")


def _save(value: object, path: Path) -> str:
    """
    Publish one strict named JSON artifact without overwriting prior evidence.

    Args:
        value (object): Named records or a bounded provenance inventory.
        path (Path): Unused artifact destination.

    Returns:
        str: Exact written SHA-256 digest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    return publish_bytes((json.dumps(cattrs.unstructure(value), indent=2, allow_nan=False) + "\n").encode(), path)


def run_campaign(
    observations: tuple[QuoteRound, ...],
    settings: TunerStudySettings,
    *,
    phase: Literal["development", "confirmation"],
    method: Literal["fixed", "neural", "grid", "cash"],
    seed: int,
    timer: Callable[[], float],
) -> StudyArm:
    """
    Score each control vector before its outcome can enter a later fit, resetting initialization only between campaigns.

    Args:
        observations (tuple[QuoteRound, ...]): Chronological fixed forecasts and independent later labels.
        settings (TunerStudySettings): Frozen experiment and user authorization.
        phase (Literal["development", "confirmation"]): Independent capture-clock epoch.
        method (Literal["fixed", "neural", "grid", "cash"]): Declared policy algorithm.
        seed (int): Explicit seed; repeated seeds never add independent drops.
        timer (Callable[[], float]): Measurement-only monotonic clock, never used to select controls.

    Returns:
        StudyArm: Full prequential shadow path, historical gates and completed fit timing.

    Raises:
        ValueError: If method or measured timing is invalid.
    """
    if method not in _METHODS or phase not in {"development", "confirmation"}:
        raise ValueError("Select a declared tuner campaign and method")
    tuner = evolve(settings.tuner, search=evolve(settings.tuner.search, seed=seed))
    initial = LossSurrogate(seed).export() if method == "neural" else None
    previous_center = previous_scale = None
    current = settings.start
    state = PaperState(tuner.objective.initial_points, tuner.objective.initial_points)
    steps: list[PaperStep] = []
    proposals: list[TuningProposal] = []
    timings: list[float] = []
    adoptions = 0
    for index, observation in enumerate(observations):
        if steps and current != steps[-1].parameters:
            adoptions += 1
        step, state = advance(
            observation,
            current,
            state,
            tuner.objective,
            shares_per_round=settings.shares_per_round,
            max_shares=settings.max_shares,
            max_points=settings.max_points,
            min_points_per_round=settings.min_points_per_round,
            active=method != "cash",
        )
        steps.append(step)
        count = index + 1
        if method in {"neural", "grid"} and count >= tuner.search.warmup and (count - tuner.search.warmup) % tuner.search.every == 0:
            # Only already scored drops enter this request. A complete later campaign is never passed into a fit.
            history = observations[max(0, count - tuner.search.window) : count]
            started = timer()
            proposal = propose_controls(
                history,
                current,
                settings.start,
                tuner,
                initial,
                generation=len(proposals) + 1,
                shares_per_round=settings.shares_per_round,
                max_shares=settings.max_shares,
                max_points=settings.max_points,
                min_points_per_round=settings.min_points_per_round,
                method=method,
                previous_center=previous_center,
                previous_scale=previous_scale,
            )
            elapsed = timer() - started
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("Tuner study timing must advance monotonically with finite duration")
            proposals.append(proposal)
            timings.append(elapsed)
            current = proposal.selected
            if proposal.weights is not None:
                initial, previous_center, previous_scale = proposal.weights, proposal.target_center, proposal.target_scale
    path = ReplayPath(score_path(tuple(steps), tuner.objective, min_points_per_round=settings.min_points_per_round), tuple(steps), state)
    return StudyArm(phase, method, seed, path, tuple(proposals), tuple(timings), adoptions)


def primary_comparison(
    arms: tuple[StudyArm, ...],
    settings: TunerStudySettings,
) -> tuple[float, tuple[float, float] | None, tuple[float, float], tuple[str, ...]]:
    """
    Compare the first declared seed on later independent drops without selecting favorable seeds or entry times.

    Args:
        arms (tuple[StudyArm, ...]): Complete declared campaign results.
        settings (TunerStudySettings): Predeclared primary seed, evidence support and risk limit.

    Returns:
        tuple[float, tuple[float, float] | None, tuple[float, float], tuple[str, ...]]: Paired net gain, descriptive bootstrap,
            bounded conditional-mean interval and all unmet qualification gates.

    Raises:
        ValueError: If primary paths do not have identical whole-drop ownership.
    """
    candidate = next(item for item in arms if item.phase == "confirmation" and item.method == "neural" and item.seed == settings.seeds[0])
    fixed = next(item for item in arms if item.phase == "confirmation" and item.method == "fixed" and item.seed == settings.seeds[0])
    if tuple(step.round_id for step in candidate.path.steps) != tuple(step.round_id for step in fixed.path.steps):
        raise ValueError("Primary tuner comparison requires exactly matched independent later drops")
    gains = tuple(left.net - right.net for left, right in zip(candidate.path.steps, fixed.path.steps, strict=True))
    mean = fmean(gains)
    interval = paired_interval(gains, seed=settings.seeds[0], samples=settings.bootstrap_samples)
    bound = 2.0 * settings.shares_per_round
    radius = 2 * bound * math.sqrt(math.log(40) / (2 * len(gains)))
    bounded = (max(-bound, mean - radius), min(bound, mean + radius))
    score, reference = candidate.path.score, fixed.path.score
    reasons = []
    if len(gains) < settings.minimum_confirmation:
        reasons.append("Too few independent later drops for the declared primary comparison")
    if score.trades < 5:
        reasons.append("Too few later hypothetical shares to establish a profitable active strategy")
    if score.capital_roi <= 0:
        reasons.append("The tuned later path did not grow allocated shadow capital")
    if score.loss is None or reference.loss is not None and score.loss >= reference.loss - 1e-6:
        reasons.append("No strict later investor-loss improvement over fixed command controls")
    if score.maximum_drawdown > settings.tuner.objective.maximum_drawdown:
        reasons.append("Observed later drawdown exceeds the declared validation risk limit")
    if interval is None or interval[0] <= 0:
        reasons.append("The descriptive paired 95-percent quoted-net gain interval is not strictly positive")
    if bounded[0] <= 0:
        reasons.append("The bounded adaptive-path conditional-mean gain interval is not strictly positive")
    return mean, interval, bounded, tuple(reasons)


def _surface(
    data: TunerInput, arms: tuple[StudyArm, ...], settings: TunerStudySettings
) -> tuple[tuple[LossSurfacePoint, ...], tuple[str, ...]]:
    """
    Compare learned and exact losses on a two-control slice using only the first fit's earlier training drops.

    Args:
        data (TunerInput): Original immutable fixed forecast tapes.
        arms (tuple[StudyArm, ...]): Complete campaigns with retained first-fit weights.
        settings (TunerStudySettings): Fixed starting controls and investor objective.

    Returns:
        tuple[tuple[LossSurfacePoint, ...], tuple[str, ...]]: Numerical slice and its exact training ownership, or explicit absence.
    """
    arm = next(item for item in arms if item.phase == "development" and item.method == "neural" and item.seed == settings.seeds[0])
    if not arm.proposals:
        return (), ()
    proposal = arm.proposals[0]
    if proposal.weights is None or proposal.target_center is None or proposal.target_scale is None:
        return (), ()
    validation = set(proposal.validation_ids)
    ids = tuple(identity for identity in proposal.round_ids if identity not in validation)
    rows = tuple(item for item in data.development if item.round_id in ids)
    model = LossSurrogate(settings.seeds[0], proposal.weights)
    bounds = ParameterBounds.from_start(settings.start)
    current = bounds.encode(proposal.incumbent)
    radius = settings.tuner.search.trust_radius
    xs = np.linspace(max(0, current[0] - radius), min(1, current[0] + radius), 15)
    ys = np.linspace(max(math.nextafter(0.0, 1.0), current[1] - radius), min(math.nextafter(1.0, 0.0), current[1] + radius), 15)
    points = []
    for x in xs:
        for y in ys:
            value = bounds.decode((float(x), float(y), *current[2:]))
            exact = replay(
                rows,
                value,
                settings.tuner.objective,
                shares_per_round=settings.shares_per_round,
                max_shares=settings.max_shares,
                max_points=settings.max_points,
                min_points_per_round=settings.min_points_per_round,
            ).score.loss
            with torch.no_grad():
                predicted = float(model.forward(torch.tensor(bounds.encode(value), dtype=torch.float64)).item())
            points.append(
                LossSurfacePoint(
                    value.min_win_probability, value.min_edge, exact, predicted * proposal.target_scale + proposal.target_center
                )
            )
    return tuple(points), ids


def run_tuner_study(
    data: TunerInput,
    output: Path,
    settings: TunerStudySettings,
    *,
    source_revision: str,
    timestamp: Callable[[], str],
    timer: Callable[[], float],
) -> TunerStudyReport:
    """
    Freeze the complete new experiment and procure all sequential fixed/neural/grid/cash comparisons.

    Args:
        data (TunerInput): Admitted public-only fixed causal forecasts with original receipt clocks.
        output (Path): Unused named-study destination.
        settings (TunerStudySettings): Investor objective, exact starting parameters and declared seeds.
        source_revision (str): Exact clean committed source revision.
        timestamp (Callable[[], str]): Actual UTC specification clock, resolved at orchestration.
        timer (Callable[[], float]): Actual measurement clock, independent of decisions.

    Returns:
        TunerStudyReport: Complete sequential evidence and every failed qualification gate.

    Raises:
        ValueError: If source identity, output ownership or runtime freshness is invalid.
    """
    if (
        output.exists()
        or output.is_symlink()
        or len(source_revision) != 40
        or any(char not in "0123456789abcdef" for char in source_revision)
    ):
        raise ValueError("Choose a new tuner study directory and exact committed implementation revision")
    output.mkdir(parents=True)
    runtime = source_digests(_RUNTIME)
    input_sha = _save(data, output / "data/tuner-input.json")
    frozen = timestamp()
    hashes = {
        "data/tuner-input.json": input_sha,
        "data/settings.json": _save(settings, output / "data/settings.json"),
        "data/tuner-settings.json": _save(settings.tuner, output / "data/tuner-settings.json"),
        "data/specification.json": _save(
            {
                "format": "tuner-specification-v1",
                "source_revision": source_revision,
                "frozen_utc": frozen,
                "settings": settings,
                "input_sha256": input_sha,
                "runtime_sha256": runtime,
                "primary": "Later campaign, first declared seed, neural versus fixed controls; no favorable seed selection",
                "algorithm": "Score a drop before fitting; train the loss surrogate on an earlier prefix; "
                "gate on a separate historical suffix",
                "scope": "Reused real quote tapes; hypothetical stressed costs and completion delay, without fills or market impact",
            },
            output / "data/specification.json",
        ),
    }
    for seed in settings.seeds:
        hashes[f"data/initial-nn-{seed}.json"] = _save(LossSurrogate(seed).export(), output / f"data/initial-nn-{seed}.json")
    arms = []
    campaigns: tuple[tuple[Literal["development", "confirmation"], tuple[QuoteRound, ...]], ...] = (
        ("development", data.development),
        ("confirmation", data.confirmation),
    )
    for phase, observations in campaigns:
        for seed in settings.seeds:
            for method in _METHODS:
                _LOGGER.info(
                    "Starting tuner study arm: phase=%s method=%s seed=%d independent_drops=%d", phase, method, seed, len(observations)
                )
                arm = run_campaign(observations, settings, phase=phase, method=method, seed=seed, timer=timer)
                arms.append(arm)
                _LOGGER.info(
                    "Completed tuner arm: method=%s adoptions=%d capital_roi=%+.6f loss=%s",
                    method,
                    arm.adoptions,
                    arm.path.score.capital_roi,
                    arm.path.score.loss,
                )
    gain, interval, bounded, reasons = primary_comparison(tuple(arms), settings)
    surface, surface_ids = _surface(data, tuple(arms), settings)
    csv_data = io.StringIO()
    writer = csv.writer(csv_data)
    writer.writerow(
        (
            "phase",
            "method",
            "seed",
            "round_id",
            "trades",
            "spent",
            "net",
            "cash",
            "drawdown",
            "min_win_probability",
            "min_edge",
            "max_share_price",
            "bet_interval",
            "min_bet_points",
        )
    )
    for arm in arms:
        for step in arm.path.steps:
            writer.writerow(
                (
                    arm.phase,
                    arm.method,
                    arm.seed,
                    step.round_id,
                    step.trades,
                    step.spent,
                    step.net,
                    step.cash,
                    step.drawdown,
                    *step.parameters.values(),
                )
            )
    hashes["data/sequential-paths.csv"] = publish_bytes(csv_data.getvalue().encode(), output / "data/sequential-paths.csv")
    report = TunerStudyReport(
        "tuner-study-v1",
        source_revision,
        frozen,
        settings,
        input_sha,
        runtime,
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": version("numpy"),
            "machine": platform.machine(),
            "torch_threads": str(torch.get_num_threads()),
        },
        tuple(arms),
        gain,
        interval,
        bounded,
        not reasons,
        reasons,
        surface,
        surface_ids,
        hashes,
    )
    if source_digests(_RUNTIME) != runtime:
        raise ValueError("Tuner implementation changed while the experiment was running")
    _save(report, output / "data/tuner-report.json")
    _LOGGER.info("Completed separate runtime-tuner study: primary_gain=%+.6f qualified=%s", gain, report.qualifies)
    return report


def _validate_surrogate_targets(proposal: TuningProposal) -> None:
    """
    Recompute target normalization from the earlier economic losses without training.

    Args:
        proposal (TuningProposal): Neural or explicitly non-neural historical proposal.

    Returns:
        None: Confirms source-independent numerical target normalization.

    Raises:
        ValueError: If normalization differs from the earlier training targets.
    """
    if proposal.weights is None:
        if proposal.fit_mse is not None or proposal.target_center is not None or proposal.target_scale is not None:
            raise ValueError("A non-neural control cannot claim fitted neural measurements")
        return
    if not proposal.training:
        raise ValueError("A fitted surrogate requires explicit earlier training targets")
    targets = np.asarray([economic_training_target(point.score) for point in proposal.training], dtype=np.float64)
    center, scale = float(targets.mean()), max(TARGET_SCALE_FLOOR, float(targets.std()))
    if (
        proposal.target_center is None
        or proposal.target_scale is None
        or proposal.fit_mse is None
        or not math.isclose(center, proposal.target_center, abs_tol=1e-12)
        or not math.isclose(scale, proposal.target_scale, abs_tol=1e-12)
    ):
        raise ValueError("Surrogate normalization differs from its training-only economic loss targets")


def _validate_arm(arm: StudyArm, observations: tuple[QuoteRound, ...], settings: TunerStudySettings) -> None:
    """
    Recompute precommitted controls, exact shadow decisions and historical validation gates without fitting a network.

    Args:
        arm (StudyArm): Claimed sequential campaign.
        observations (tuple[QuoteRound, ...]): Original public forecasts and later outcomes.
        settings (TunerStudySettings): Frozen experiment.

    Returns:
        None: Confirms numerical evidence and causal parameter lineage.

    Raises:
        ValueError: If outcomes, controls, ownership, metrics or historical proposal gates do not match.
    """
    if len(arm.path.steps) != len(observations) or len(arm.fit_seconds) != len(arm.proposals):
        raise ValueError("A tuner arm lost complete independent-drop or timing coverage")
    current = settings.start
    state = PaperState(settings.tuner.objective.initial_points, settings.tuner.objective.initial_points)
    steps: list[PaperStep] = []
    proposal_index = 0
    adoptions = 0
    for index, (row, claimed) in enumerate(zip(observations, arm.path.steps, strict=True)):
        if steps and current != steps[-1].parameters:
            adoptions += 1
        step, state = advance(
            row,
            current,
            state,
            settings.tuner.objective,
            shares_per_round=settings.shares_per_round,
            max_shares=settings.max_shares,
            max_points=settings.max_points,
            min_points_per_round=settings.min_points_per_round,
            active=arm.method != "cash",
        )
        if step != claimed:
            raise ValueError("A tuner path differs from its precommitted causal controls or later settlement")
        steps.append(step)
        count, search = index + 1, settings.tuner.search
        if arm.method not in {"neural", "grid"} or count < search.warmup or (count - search.warmup) % search.every:
            continue
        if proposal_index >= len(arm.proposals):
            raise ValueError("A declared tuner fit is missing")
        proposal = arm.proposals[proposal_index]
        proposal_index += 1
        history = observations[max(0, count - search.window) : count]
        training, validation = history[: -search.validation], history[-search.validation :]
        if (
            proposal.generation != proposal_index
            or proposal.incumbent != current
            or proposal.min_points_per_round != settings.min_points_per_round
            or proposal.model_sha256 != row.model_sha256
            or proposal.round_ids != tuple(item.round_id for item in history)
            or proposal.validation_ids != tuple(item.round_id for item in validation)
            or (proposal.weights is None) != (arm.method == "grid")
        ):
            raise ValueError("A tuner proposal lost earlier-training/current-model ownership")
        bounds = ParameterBounds.from_start(settings.start)
        if not 1 <= len(proposal.training) <= search.probes:
            raise ValueError("A tuner proposal lost bounded training-probe coverage")
        _validate_surrogate_targets(proposal)
        if proposal.weights is not None:
            weights = proposal.weights
            features = np.asarray([bounds.encode(point.parameters) for point in proposal.training])
            targets = np.asarray([economic_training_target(point.score) for point in proposal.training])
            if proposal.target_center is None or proposal.target_scale is None or proposal.fit_mse is None:
                raise ValueError("A neural proposal requires complete numerical normalization")
            predicted = np.tanh(features @ np.asarray(weights.hidden_weights).T + np.asarray(weights.hidden_bias))
            predictions = predicted @ np.asarray(weights.output_weights) + weights.output_bias
            mse = float(np.mean((predictions - (targets - proposal.target_center) / proposal.target_scale) ** 2))
            if not math.isclose(mse, proposal.fit_mse, rel_tol=1e-8, abs_tol=1e-10):
                raise ValueError("Retained surrogate weights do not reproduce their fitted regression loss")
        if any(
            abs(left - right) > search.trust_radius + 1e-12
            for left, right in zip(bounds.encode(proposal.proposed), bounds.encode(current), strict=True)
        ):
            raise ValueError("A proposed control escaped its original trust region")
        for point in proposal.training:
            coordinates = bounds.encode(point.parameters)
            if any(
                abs(left - right) > search.trust_radius + 1e-12 for left, right in zip(coordinates, bounds.encode(current), strict=True)
            ):
                raise ValueError("A tuner probe escaped its declared local trust region")
            checked = replay(
                training,
                point.parameters,
                settings.tuner.objective,
                shares_per_round=settings.shares_per_round,
                max_shares=settings.max_shares,
                max_points=settings.max_points,
                min_points_per_round=settings.min_points_per_round,
            ).score
            if checked != point.score:
                raise ValueError("Surrogate training scores do not match the earlier training prefix")
        reference = replay(
            validation,
            current,
            settings.tuner.objective,
            shares_per_round=settings.shares_per_round,
            max_shares=settings.max_shares,
            max_points=settings.max_points,
            min_points_per_round=settings.min_points_per_round,
        ).score
        checked = replay(
            validation,
            proposal.proposed,
            settings.tuner.objective,
            shares_per_round=settings.shares_per_round,
            max_shares=settings.max_shares,
            max_points=settings.max_points,
            min_points_per_round=settings.min_points_per_round,
        ).score
        accepted = (
            checked.loss is not None
            and (reference.loss is None or checked.loss < reference.loss - 1e-6)
            and checked.maximum_drawdown <= settings.tuner.objective.maximum_drawdown
            and checked.minimum_spending_shortfall <= reference.minimum_spending_shortfall + 1e-9
        )
        if (
            reference != proposal.reference
            or checked != proposal.validation
            or accepted != proposal.accepted
            or proposal.selected != (proposal.proposed if accepted else current)
        ):
            raise ValueError("Tuner adoption does not match its exact historical validation gate")
        current = proposal.selected
    if (
        proposal_index != len(arm.proposals)
        or adoptions != arm.adoptions
        or state != arm.path.state
        or score_path(tuple(steps), settings.tuner.objective, min_points_per_round=settings.min_points_per_round) != arm.path.score
        or any(not math.isfinite(value) or value < 0 for value in arm.fit_seconds)
    ):
        raise ValueError("Tuner summary, final capital or fit coverage differs from its original path")


def read_tuner_report(root: Path) -> tuple[TunerStudyReport, TunerInput]:
    """
    Validate allowlisted data bytes and recompute every arm and primary comparison without acquisition or training.

    Args:
        root (Path): Existing named tuner-study root.

    Returns:
        tuple[TunerStudyReport, TunerInput]: Exact report and independently retained public forecast input.

    Raises:
        ValueError: If record shape, data bindings, ownership or recomputed results are invalid.
    """
    path = root / "data/tuner-report.json"
    if root.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024**2:
        raise ValueError("Select a bounded regular tuner study report")
    try:
        report = record_converter().structure(json.loads(path.read_bytes()), TunerStudyReport)
    except (TypeError, ValueError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed tuner study report") from error
    expected = {
        "data/tuner-input.json",
        "data/settings.json",
        "data/tuner-settings.json",
        "data/specification.json",
        "data/sequential-paths.csv",
        *(f"data/initial-nn-{seed}.json" for seed in report.settings.seeds),
    }
    if report.format != "tuner-study-v1" or set(report.data_sha256) != expected:
        raise ValueError("Tuner numerical inventory differs from its declared closed contract")
    for name, digest in report.data_sha256.items():
        selected = root / name
        if (
            selected.is_symlink()
            or not selected.is_file()
            or not selected.resolve().is_relative_to(root.resolve())
            or any(parent.is_symlink() for parent in selected.parents if parent.is_relative_to(root))
            or selected.stat().st_size > 64 * 1024**2
            or hashlib.sha256(selected.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("Tuner numerical evidence changed after publication")
    if report.data_sha256["data/tuner-input.json"] != report.input_sha256:
        raise ValueError("Tuner report does not bind its retained fixed forecasts")
    settings = record_converter().structure(json.loads((root / "data/settings.json").read_bytes()), TunerStudySettings)
    if settings != report.settings:
        raise ValueError("Tuner report differs from its separately frozen settings")
    tuner_settings = record_converter().structure(
        json.loads((root / "data/tuner-settings.json").read_bytes()),
        type(settings.tuner),
    )
    specification = json.loads((root / "data/specification.json").read_bytes())
    if (
        tuner_settings != settings.tuner
        or not isinstance(specification, dict)
        or specification.get("format") != "tuner-specification-v1"
        or specification.get("source_revision") != report.source_revision
        or specification.get("frozen_utc") != report.frozen_utc
        or specification.get("settings") != cattrs.unstructure(settings)
        or specification.get("input_sha256") != report.input_sha256
        or specification.get("runtime_sha256") != report.runtime_sha256
    ):
        raise ValueError("Tuner report differs from its pre-scoring experiment specification")
    for seed in settings.seeds:
        initial = record_converter().structure(
            json.loads((root / f"data/initial-nn-{seed}.json").read_bytes()),
            type(LossSurrogate(seed).export()),
        )
        if initial != LossSurrogate(seed).export():
            raise ValueError("A runtime-command initialization differs from its declared seed")
    data = read_tuner_input(root / "data/tuner-input.json", allow_synthetic=True)
    expected_arms = {(phase, method, seed) for phase in ("development", "confirmation") for method in _METHODS for seed in settings.seeds}
    if {(arm.phase, arm.method, arm.seed) for arm in report.arms} != expected_arms or len(report.arms) != len(expected_arms):
        raise ValueError("Tuner report omitted or duplicated a declared method/seed campaign")
    for arm in report.arms:
        _validate_arm(arm, data.development if arm.phase == "development" else data.confirmation, settings)
    mean, interval, bounded, reasons = primary_comparison(report.arms, settings)
    if (
        mean != report.paired_gain
        or interval != report.paired_interval
        or bounded != report.bounded_gain_interval
        or reasons != report.reasons
        or report.qualifies != (not reasons)
    ):
        raise ValueError("Tuner primary qualification differs from its complete fixed-algorithm evidence")
    surface, surface_ids = _surface(data, report.arms, settings)
    if surface_ids != report.surface_round_ids or len(surface) != len(report.surface):
        raise ValueError("Tuner loss surface lost its training-only source ownership")
    for actual, claimed in zip(surface, report.surface, strict=True):
        if (
            actual.min_probability != claimed.min_probability
            or actual.min_edge != claimed.min_edge
            or (actual.exact_loss is None) != (claimed.exact_loss is None)
            or actual.exact_loss is not None
            and claimed.exact_loss is not None
            and not math.isclose(actual.exact_loss, claimed.exact_loss, abs_tol=1e-12)
            or not math.isclose(actual.predicted_loss, claimed.predicted_loss, abs_tol=1e-10)
        ):
            raise ValueError("Tuner cost surface differs from exact training-only replay and retained neural weights")
    return report, data
