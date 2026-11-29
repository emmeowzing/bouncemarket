"""
Finish a bounded hybrid run from validated frozen models and complete primary/sensitivity forecasts without repeating them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
from attrs import evolve, frozen

from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, motion_fingerprint
from bouncemarket.physics.calibration.contact_windows import ContactWindow, measure_contacts
from bouncemarket.studies.hybrid.fitting import native_position_loss
from bouncemarket.studies.hybrid.operations import _measurement_summary, runtime_digests
from bouncemarket.studies.hybrid.predictor import read_hybrid_artifact
from bouncemarket.studies.hybrid.records import (
    ILLUSTRATION_TIMES,
    HybridContinuation,
    HybridMethod,
    HybridObservation,
    HybridReport,
    HybridSettings,
)
from bouncemarket.studies.hybrid.replay import replay_hybrids
from bouncemarket.studies.hybrid.scoring import calibrated_observations, calibration_scale, paired_gains, score_hybrid
from bouncemarket.studies.hybrid.storage import retained_partitions
from bouncemarket.studies.live.predictors import neural_method
from bouncemarket.studies.necessity.records import StudySpecification
from bouncemarket.studies.necessity.storage import write_record
from bouncemarket.trajectories.serialization import record_converter
from bouncemarket.visualization.provenance import source_digests

if TYPE_CHECKING:
    from collections.abc import Callable


__all__ = ["finish_hybrid_study", "validate_saved_forecasts"]

_LOGGER = logging.getLogger(__name__)
_MAX_BYTES = 64 * 1024**2


@frozen
class _SavedSpecification:
    """
    Restore the exact original run manifest, preserving its ownership and source scope.

    Attributes:
        settings (HybridSettings): Original predeclared scientific/work choices.
        partitions (dict[str, tuple[str, ...]]): Original whole-drop ownership.
        original_specification (StudySpecification): Prior owned source-record bindings.
        source_report_sha256 (str): Original retained report digest.
        source_revision (str): Original fitting/replay source commit.
        runtime_sha256 (dict[str, str]): Original source and default-control digests.
        runtime_versions (dict[str, str]): Original numerical execution context.
        created_utc (str): Actual initial run start.
        selection (str): Declared selection rule.
        calibration (str): Declared independent calibration rule.
        confirmation (str): Declared fresh-confirmation boundary.
        illustrations (tuple[str, ...]): Preselected independent-drop illustrations.
        direct_control_scope (str): Explicit old-control training exclusion.
        scope (str): Conditional physical inference scope.
    """

    settings: HybridSettings
    partitions: dict[str, tuple[str, ...]]
    original_specification: StudySpecification
    source_report_sha256: str
    source_revision: str
    runtime_sha256: dict[str, str]
    runtime_versions: dict[str, str]
    created_utc: str
    selection: str
    calibration: str
    confirmation: str
    illustrations: tuple[str, ...]
    direct_control_scope: str
    scope: str


@frozen
class _FrozenMethods:
    """
    Restore the original weight-freeze boundary.

    Attributes:
        frozen_utc (str): Original all-method freeze time.
        methods (tuple[HybridMethod, ...]): Exact original weights and control definitions.
    """

    frozen_utc: str
    methods: tuple[HybridMethod, ...]


@frozen
class _Selection:
    """
    Restore the selection boundary recorded before outer replay.

    Attributes:
        selected_utc (str): Original selection/calibration freeze time.
        method (str): Frozen selected method identity.
        calibration_scale (float): Reserved-calibration shrinkage.
        test_outcomes_used_for_selection (bool): Must remain false for this study's ownership contract.
    """

    selected_utc: str
    method: str
    calibration_scale: float
    test_outcomes_used_for_selection: bool


def _bytes(path: Path) -> bytes:
    """
    Read one regular bounded evidence record without following a symbolic link.

    Args:
        path (Path): Existing owned record.

    Returns:
        bytes: Exact retained bytes, at most 64 MiB.

    Raises:
        ValueError: If the file or readable byte budget is invalid.
    """
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_BYTES:
        raise ValueError("Saved hybrid completion requires regular bounded evidence files")
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("Saved hybrid evidence exceeds 64 MiB")
    return data


def _restore[T](data: bytes, target: type[T]) -> T:
    """
    Decode a strict finite typed evidence record without executable serialization.

    Args:
        data (bytes): Bounded caller-owned JSON bytes.
        target (type[T]): Expected immutable evidence type.

    Returns:
        T: Validated typed record.

    Raises:
        ValueError: If JSON or the declared record contract is malformed.
    """
    try:
        return record_converter().structure(json.loads(data), target)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed saved hybrid completion evidence") from error


def validate_saved_forecasts(
    observations: tuple[HybridObservation, ...],
    methods: tuple[HybridMethod, ...],
    partitions: dict[str, tuple[str, ...]],
    settings: HybridSettings,
    *,
    selected: str,
    scale: float,
    outcomes: dict[str, bool],
    modeled_open: dict[tuple[str, float], bool],
) -> None:
    """
    Require a complete unique original forecast grid and exact calibrated copies before allowing later completion phases.

    Args:
        observations (tuple[HybridObservation, ...]): Original unmodified primary/sensitivity stream.
        methods (tuple[HybridMethod, ...]): Original frozen laws and controls.
        partitions (dict[str, tuple[str, ...]]): Original independent-drop ownership.
        settings (HybridSettings): Original causal cutoffs and work choices.
        selected (str): Originally selected law.
        scale (float): Originally fixed calibration scale.
        outcomes (dict[str, bool]): Original settlement truth bound to retained source bytes.
        modeled_open (dict[tuple[str, float], bool]): Published-rule eligibility derived independently from source motion.

    Returns:
        None: Confirms exact coverage, ownership, outcomes and calibrated-copy semantics without refitting or replaying.

    Raises:
        ValueError: If any phase is missing, duplicated, unsupported, incorrectly labeled or outside the bounded grid.
    """
    keys = tuple(method.key for method in methods)
    phases = {
        "selection": (tuple(key for key in keys if key != "direct-default"), partitions["selection"]),
        "calibration": ((selected,), partitions["calibration"]),
        "test": ((*keys, "selected-calibrated"), partitions["test"]),
        **{phase: ((selected,), partitions["test"]) for phase in ("history-6", "history-120", "budget-25ms", "budget-200ms")},
    }
    count = sum(len(names) * len(identities) * len(settings.times) for names, identities in phases.values())
    if count > 100000 or len(keys) != len(set(keys)) or selected not in keys:
        raise ValueError("Saved forecast completion exceeds its bounded unique-method domain")
    expected = {
        (phase, method, round_id, seconds)
        for phase, (names, identities) in phases.items()
        for method in names
        for round_id in identities
        for seconds in settings.times
    }
    actual = {(item.phase, item.method, item.round_id, item.seconds) for item in observations}
    if len(actual) != len(observations) or actual != expected:
        raise ValueError("Saved primary/sensitivity forecasts are incomplete, duplicated or outside their declared ownership")
    if any(
        item.outcome_right != outcomes[item.round_id] or item.modeled_open != modeled_open[(item.round_id, item.seconds)]
        for item in observations
    ):
        raise ValueError("Saved forecasts disagree with original outcomes or causal market-close eligibility")
    calibration = tuple(item for item in observations if item.phase == "calibration")
    if calibration_scale(calibration, primary_seconds=settings.primary_seconds) != scale:
        raise ValueError("Saved calibration differs from the original reserved-drop rule")
    originals = tuple(item for item in observations if item.phase == "test" and item.method == selected)
    copies = {
        item.round_id + ":" + str(item.seconds): item
        for item in observations
        if item.phase == "test" and item.method == "selected-calibrated"
    }
    derived = {
        item.round_id + ":" + str(item.seconds): item
        for item in calibrated_observations(originals, scale=scale, method="selected-calibrated")
    }
    if copies != derived:
        raise ValueError("Saved calibrated forecasts are not exact transformations of the original issued values")


def finish_hybrid_study(
    source: Path,
    output: Path,
    *,
    source_revision: str,
    timestamp: Callable[[], str],
    clock: Callable[[], float],
    attempt: str = "001",
    max_bytes: int = 256 * 1024**2,
) -> HybridReport:
    """
    Finish illustrations, test-contact diagnostics and summaries after all original primary/sensitivity forecasts completed.

    Args:
        source (Path): Original retained necessity report, checked against the saved input identity.
        output (Path): Existing incomplete hybrid root with frozen methods, selected model and complete forecast stream.
        source_revision (str): Current committed completion implementation.
        timestamp (Callable[[], str]): Actual UTC clock supplied by orchestration.
        clock (Callable[[], float]): Explicit monotonic compute/deadline clock.
        attempt (str): New bounded exclusive completion-attempt label, preserving failed prior attempts.
        max_bytes (int): Aggregate original raw-source read budget.

    Returns:
        HybridReport: Completed report preserving original fits, issued forecasts and original/continuation source identities.

    Raises:
        ValueError: If saved coverage, source kernels, weights, ownership or evidence bytes fail validation.
    """
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", attempt) or (output / "data/hybrid-report.json").exists():
        raise ValueError("Choose a new completion-attempt label for an incomplete hybrid report; completed reports use results/render")
    names = (
        "specification.json",
        "frozen-methods.json",
        "selection.json",
        "selected-model.json",
        "forecasts.jsonl",
        "training-contact-windows.json",
    )
    saved = {name: _bytes(output / "data" / name) for name in names}
    inputs = {name: hashlib.sha256(data).hexdigest() for name, data in saved.items()}
    specification = _restore(saved["specification.json"], _SavedSpecification)
    frozen_methods = _restore(saved["frozen-methods.json"], _FrozenMethods)
    selection = _restore(saved["selection.json"], _Selection)
    artifact = read_hybrid_artifact(output / "data/selected-model.json")
    current = runtime_digests()

    # Only orchestration and record-validation extensions may change; completed numerical kernels and the default control remain exact.
    allowed = {"studies/hybrid/operations.py", "studies/hybrid/records.py"}
    if any(current.get(name) != digest for name, digest in specification.runtime_sha256.items() if name not in allowed):
        raise ValueError("A completed fit/forecast numerical kernel changed; saved-data completion cannot silently rebind it")
    if hashlib.sha256(source.read_bytes()).hexdigest() != specification.source_report_sha256:
        raise ValueError("The original retained partition report changed")
    prior, original = retained_partitions(source, max_bytes=max_bytes)
    groups = {
        "training": original["training"],
        "selection": original["validation"][: -specification.settings.calibration_drops],
        "calibration": original["validation"][-specification.settings.calibration_drops :],
        "test": original["test"],
    }
    ownership = {key: tuple(item.round_id for item in values) for key, values in groups.items()}
    method = next((item for item in frozen_methods.methods if item.key == selection.method), None)
    development = (*groups["training"], *groups["selection"], *groups["calibration"])
    if (
        ownership != specification.partitions
        or prior.specification != specification.original_specification
        or specification.illustrations != ownership["test"][:3]
        or method is None
        or method.correction != artifact.correction
        or method.key != artifact.method
        or artifact.hypotheses != specification.settings.hypotheses
        or artifact.source_revision != specification.source_revision
        or artifact.calibration_scale != selection.calibration_scale
        or selection.test_outcomes_used_for_selection
        or artifact.development_ids != tuple(item.round_id for item in development)
        or artifact.development_fingerprints != tuple(motion_fingerprint(item) for item in development)
        or artifact.fingerprint_contract != MOTION_FINGERPRINT_CONTRACT
    ):
        raise ValueError("Saved frozen weights, selection, original partitions or illustration ownership changed")
    for binding in prior.specification.sources:
        if hashlib.sha256(_bytes(output / "data/rounds" / f"round-{binding.round_id}.json")).hexdigest() != binding.record_sha256:
            raise ValueError("An owned retained raw-source copy changed")
    converter = record_converter()
    try:
        observations = tuple(converter.structure(json.loads(line), HybridObservation) for line in saved["forecasts.jsonl"].splitlines())
        training_windows = converter.structure(json.loads(saved["training-contact-windows.json"]), tuple[ContactWindow, ...])
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed original forecast or native measurement evidence") from error
    truths = {item.round_id: item.outcome == "right" for values in groups.values() for item in values}
    eligibility = {}
    for values in groups.values():
        for trajectory in values:
            close = next(
                (max(0, sample.frame - 12) for sample in trajectory.samples if round(sample.y, 1) > trajectory.board.last_row_y), None
            )
            for seconds in specification.settings.times:
                frame = round(seconds * 60)
                eligibility[(trajectory.round_id, seconds)] = frame < len(trajectory.samples) and close is not None and frame < close
    validate_saved_forecasts(
        observations,
        frozen_methods.methods,
        ownership,
        specification.settings,
        selected=selection.method,
        scale=selection.calibration_scale,
        outcomes=truths,
        modeled_open=eligibility,
    )
    _LOGGER.info(
        "Validated %d original forecasts and %d frozen methods; fitting and primary/sensitivity replay will not repeat",
        len(observations),
        len(frozen_methods.methods),
    )
    created = timestamp()
    continuation_sources = {
        **current,
        **source_digests(
            (
                "studies/hybrid/completion.py",
                "cli/commands/hybrid.py",
                "studies/hybrid/rendering.py",
                "visualization/style.py",
                "studies/uncertainty.py",
            )
        ),
    }
    write_record(
        {
            "created_utc": created,
            "source_revision": source_revision,
            "runtime_sha256": continuation_sources,
            "original_input_sha256": inputs,
            "preserved_forecasts": len(observations),
        },
        output / "data" / f"completion-{attempt}.json",
    )
    direct = neural_method(None, key="direct-default")
    trace_settings = evolve(specification.settings, times=ILLUSTRATION_TIMES)
    trace_path = output / "data" / f"completion-{attempt}-forecasts.jsonl"
    with trace_path.open("x", encoding="utf-8") as stream:

        def record(observation: HybridObservation) -> None:
            """
            Preserve only newly executed illustrative forecasts in their own exclusive stream.

            Args:
                observation (HybridObservation): New causal illustrative forecast.

            Returns:
                None: Appends and flushes one owned public record without editing original main forecasts.
            """
            stream.write(json.dumps(cattrs.unstructure(observation), allow_nan=False) + "\n")
            stream.flush()

        illustrations = replay_hybrids(
            groups["test"][:3],
            (method, next(item for item in frozen_methods.methods if item.key == "direct-default")),
            trace_settings,
            phase="illustration",
            direct=direct,
            source_revision=specification.source_revision,
            clock=clock,
            on_observation=record,
            deadline=clock() + 900,
        )
    common = set.intersection(
        *(
            {item.round_id for item in observations if item.phase == "test" and item.seconds == seconds and item.modeled_open}
            for seconds in specification.settings.times
        )
    )
    fixed = tuple(evolve(item, phase="test-fixed-cohort") for item in observations if item.phase == "test" and item.round_id in common)
    all_observations = (*observations, *fixed, *illustrations)
    test_windows = measure_contacts(groups["test"], quantization=specification.settings.hypotheses.quantization)
    write_record(test_windows, output / "data/test-contact-windows.json")
    summary = {**_measurement_summary(training_windows, "training"), **_measurement_summary(test_windows, "test")}
    for definition in frozen_methods.methods:
        if definition.key not in {"direct-default", "neutral-half", "launch-mesh"}:
            loss = native_position_loss(test_windows, definition.correction, limit=specification.settings.fit_hypotheses)
            if loss is not None:
                summary[f"test_position_mse:{definition.key}"] = loss
    metrics = score_hybrid(all_observations)
    primary = next(
        item
        for item in metrics
        if item.phase == "test" and item.method == "selected-calibrated" and item.seconds == specification.settings.primary_seconds
    )
    score = f"Brier {primary.brier:.4f}" if primary.brier is not None else "no eligible primary outcome score"
    conclusion = (
        f"Selection-only outcomes chose {selection.method}; reserved calibration fixed shrinkage {selection.calibration_scale:g}. "
        f"At {specification.settings.primary_seconds:g}s, selected output had {score} across {primary.eligible} eligible drops, "
        f"with {primary.available} supported on-time forecasts and neutral fallback for abstentions. "
        "The outer outcomes were previously examined, so this is exploratory. Fresh independent confirmation is pending; "
        "the packaged direct classifier remains the default. "
        "Native position reconstruction and local contact fit do not establish live profitability."
    )
    if (
        any(hashlib.sha256(_bytes(output / "data" / name)).hexdigest() != digest for name, digest in inputs.items())
        or runtime_digests() != current
    ):
        raise ValueError("Saved evidence or numerical source changed during completion; preserve partial outputs and inspect the conflict")
    continuation = HybridContinuation(
        created, source_revision, continuation_sources, inputs, ("illustration", "test-contact-reconstruction", "summary")
    )
    report = HybridReport(
        specification.settings,
        specification.source_revision,
        specification.runtime_sha256,
        specification.runtime_versions,
        specification.source_report_sha256,
        ownership,
        specification.created_utc,
        frozen_methods.frozen_utc,
        selection.selected_utc,
        frozen_methods.methods,
        selection.method,
        selection.calibration_scale,
        all_observations,
        metrics,
        paired_gains(all_observations, "selected-calibrated", specification.settings),
        summary,
        False,
        conclusion,
        (continuation,),
    )
    write_record(report, output / "data/hybrid-report.json")
    _LOGGER.info("Completed saved hybrid evidence without repeating fits or original forecasts")
    return report
