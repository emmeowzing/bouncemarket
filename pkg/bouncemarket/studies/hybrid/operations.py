"""
Run the retained-data native-contact depth study with outcome selection, reserved calibration and frozen outer testing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import platform
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import torch
from attrs import evolve

from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.devices import execution_metadata
from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, motion_fingerprint
from bouncemarket.physics.calibration.contact_windows import ContactWindow, measure_contacts
from bouncemarket.storage import publish_bytes
from bouncemarket.studies.hybrid.fitting import fit_hybrid_methods, native_position_loss
from bouncemarket.studies.hybrid.predictor import HybridArtifact
from bouncemarket.studies.hybrid.records import ILLUSTRATION_TIMES, HybridMethod, HybridReport
from bouncemarket.studies.hybrid.replay import replay_hybrids
from bouncemarket.studies.hybrid.scoring import calibrated_observations, calibration_scale, paired_gains, score_hybrid
from bouncemarket.studies.hybrid.storage import retained_partitions
from bouncemarket.studies.live.predictors import neural_method
from bouncemarket.studies.necessity.fitting import fit_controls
from bouncemarket.studies.necessity.storage import write_record
from bouncemarket.visualization.provenance import source_digests

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.studies.hybrid.records import HybridObservation, HybridSettings

__all__ = ["run_hybrid_study", "runtime_digests"]

_LOGGER = logging.getLogger(__name__)


def runtime_digests() -> dict[str, str]:
    """
    Bind the actual fit, inference, scoring, native physics and causal direct-control implementation.

    Returns:
        dict[str, str]: Portable package-relative source hashes, without machine paths or credentials.
    """
    sources = source_digests(
        tuple(
            f"studies/hybrid/{name}.py"
            for name in ("architectures", "records", "fitting", "predictor", "operations", "replay", "scoring", "storage")
        )
        + tuple(
            f"physics/server/{name}.py"
            for name in ("records", "solver", "contact", "hypotheses", "bounds", "mesh", "mesh_records", "enclosure", "prior")
        )
        + tuple(f"physics/calibration/{name}.py" for name in ("contact_alignment", "contact_windows", "impacts", "geometry", "records"))
        + tuple(f"learning/{name}.py" for name in ("artifacts", "devices", "features", "fingerprints", "inference", "network"))
        + (
            "studies/necessity/fitting.py",
            "studies/necessity/statistics.py",
            "studies/live/predictors.py",
            "trajectories/records.py",
            "trajectories/serialization.py",
        )
    )
    return {
        **sources,
        "assets/default-model.json": hashlib.sha256(files("bouncemarket").joinpath("assets/default-model.json").read_bytes()).hexdigest(),
    }


def _measurement_summary(windows: tuple[ContactWindow, ...], prefix: str) -> dict[str, float | int]:
    """
    Count reconstructed, ambiguous and mismatched windows without claiming a uniquely identified real-data cause.

    Args:
        windows (tuple[ContactWindow, ...]): Actual retained native contact-window evidence.
        prefix (str): Partition identity for the report's flattened diagnostic keys.

    Returns:
        dict[str, float | int]: Finite sampled support, timing ambiguity and position-mismatch counts.
    """
    supported = tuple(item for item in windows if item.hypotheses)
    return {
        f"{prefix}_windows": len(windows),
        f"{prefix}_native_branches": len(supported),
        f"{prefix}_admitted": sum(item.hypotheses[0].position_mse <= item.quantization**2 for item in supported),
        f"{prefix}_rounding_box_matches": sum(any(value.lower is not None for value in item.hypotheses) for item in supported),
        f"{prefix}_multiple_native_timings": sum(len({value.contact_step for value in item.hypotheses}) > 1 for item in supported),
        f"{prefix}_candidate_states": sum(item.attempted for item in windows),
    }


def run_hybrid_study(
    source: Path,
    output: Path,
    settings: HybridSettings,
    *,
    source_revision: str,
    timestamp: Callable[[], str],
    clock: Callable[[], float],
    max_bytes: int = 256 * 1024**2,
) -> HybridReport:
    """
    Freeze every requested contact depth and control before outcome-based selection, reserved calibration and outer replay.

    Args:
        source (Path): Retained original necessity report with exact owned 45/15/20 real-drop partitions.
        output (Path): New empty study root; prior measurements and model artifacts remain untouched.
        settings (HybridSettings): Choices fixed before this run's fitting and outcome replay.
        source_revision (str): Committed implementation identity selected by the CLI boundary.
        timestamp (Callable[[], str]): Actual UTC clock read only at orchestration boundaries.
        clock (Callable[[], float]): Explicit monotonic execution/deadline clock.
        max_bytes (int): Aggregate retained source-byte budget.

    Returns:
        HybridReport: Complete exploratory fixed-width/matched-capacity evidence, live-capable selected artifact and explicit default gate.

    Raises:
        ValueError: If source ownership, whole-drop exclusions, model fitting, total budget or runtime immutability fails.
    """
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new empty hybrid-study destination")
    deadline = clock() + settings.total_seconds
    prior, original = retained_partitions(source, max_bytes=max_bytes)
    validation = original["validation"]
    if len(validation) < settings.calibration_drops + 4:
        raise ValueError("Keep at least four original validation drops for architecture selection after reserving calibration")
    partitions = {
        "training": original["training"],
        "selection": validation[: -settings.calibration_drops],
        "calibration": validation[-settings.calibration_drops :],
        "test": original["test"],
    }
    ownership = {key: tuple(item.round_id for item in values) for key, values in partitions.items()}
    bundle, created = runtime_digests(), timestamp()
    versions = {
        "python": platform.python_version(),
        "architecture": platform.machine(),
        **{name: version(name) for name in ("numpy", "scipy", "torch")},
        "torch_threads": str(torch.get_num_threads()),
        **execution_metadata(),
    }
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    direct_model, _ = load_model(None)
    direct = neural_method(None, key="direct-default")
    development = (*partitions["training"], *partitions["selection"], *partitions["calibration"])
    for trajectory in partitions["test"]:
        if trajectory.round_id in direct.training_ids or motion_fingerprint(trajectory) in direct.training_fingerprints:
            raise ValueError("The direct-control training set overlaps this study's outer-test cohort")
    write_record(
        {
            "settings": settings,
            "partitions": ownership,
            "original_specification": prior.specification,
            "source_report_sha256": source_hash,
            "source_revision": source_revision,
            "runtime_sha256": bundle,
            "runtime_versions": versions,
            "created_utc": created,
            "selection": (
                "Primary pre-close neutral-fallback Brier, then descriptive calibration, lateness, coverage, latency, capacity and key"
            ),
            "calibration": "Last sorted original validation drops only; fixed grid shrinkage toward 0.5; no weight refit",
            "confirmation": "Previously examined outer outcomes are exploratory; reserve fresh confirmation for the selected method",
            "illustrations": ownership["test"][:3],
            "direct_control_scope": "Outer test and illustrations only; some original validation motion was used by the packaged control",
            "scope": "Finite uniform-area state prior over explicit rolling history, not an all-physics or full-launch guarantee",
        },
        output / "data/specification.json",
    )
    for binding in prior.specification.sources:
        path = source.parent / "rounds" / f"round-{binding.round_id}.json"
        with path.open("rb") as raw_stream:
            copied = raw_stream.read(8 * 1024**2 + 1)
        if hashlib.sha256(copied).hexdigest() != binding.record_sha256:
            raise ValueError("A retained source changed between validation and the owned study copy")
        destination = output / "data/rounds" / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        publish_bytes(copied, destination)
    publish_bytes(files("bouncemarket").joinpath("assets/default-model.json").read_bytes(), output / "data/direct-default.json")

    _LOGGER.info(
        "Reusing %d real drops: training=%d selection=%d calibration=%d test=%d; no acquisition or orders",
        len(prior.specification.sources),
        *(len(partitions[key]) for key in ("training", "selection", "calibration", "test")),
    )
    training_windows = measure_contacts(partitions["training"], quantization=settings.hypotheses.quantization)
    write_record(training_windows, output / "data/training-contact-windows.json")
    methods = list(fit_hybrid_methods(training_windows, settings))
    for units, key in ((1, "raw-tiny"), (4, "raw-shallow")):
        raw = fit_controls(
            partitions["training"],
            (),
            evolve(
                prior.specification.settings,
                seed=settings.seeds[0],
                epochs=settings.epochs,
                contact_hidden_units=units,
                allow_material_split=False,
            ),
            timestamp=timestamp,
        )
        raw_choice = next(item for item in raw.methods if item.key == "contact-nn")
        if not raw_choice.available or raw_choice.correction is None:
            raise ValueError("The raw-contact control lacks the predeclared minimum training support")
        methods.append(
            HybridMethod(
                key,
                "raw-proxy",
                (units,),
                settings.seeds[0],
                raw_choice.correction,
                raw_choice.learned_parameters,
                "legacy-secant-normal-velocity",
                native_position_loss(training_windows, raw_choice.correction),
            )
        )
        if units == 1:
            scalar = next(item for item in raw.methods if item.key == "calibrated-contact")
            methods.append(
                HybridMethod(
                    "raw-scalar",
                    "raw-proxy",
                    (),
                    None,
                    scalar.correction,
                    1,
                    "legacy-secant-normal-velocity",
                    native_position_loss(training_windows, scalar.correction),
                )
            )
    methods.extend(
        (
            HybridMethod(
                "direct-default",
                "direct-classifier",
                (),
                None,
                None,
                sum(item.numel() for item in direct_model.parameters()),
                "frozen-outcome-classifier",
            ),
            HybridMethod("neutral-half", "neutral", (), None, None, 0, "unfitted"),
            HybridMethod("launch-mesh", "launch-interval", (), None, None, 0, "unfitted-continuous-launch-enclosure"),
        )
    )
    frozen = timestamp()
    write_record({"frozen_utc": frozen, "methods": tuple(methods)}, output / "data/frozen-methods.json")
    _LOGGER.info("Froze %d physics/contact/direct controls before selection outcomes", len(methods))

    observations: list[HybridObservation] = []
    with (output / "data/forecasts.jsonl").open("x", encoding="utf-8") as stream:

        def record(observation: HybridObservation) -> None:
            """
            Preserve each causal forecast immediately without waiting for completion of the overall study.

            Args:
                observation (HybridObservation): Public independent-drop forecast and later retained outcome evidence.

            Returns:
                None: Appends and flushes bounded JSON to the owned partial-evidence stream.
            """
            stream.write(json.dumps(cattrs.unstructure(observation), allow_nan=False) + "\n")
            stream.flush()

        def replay(phase: str, chosen_methods: tuple[HybridMethod, ...], chosen_settings: HybridSettings) -> tuple[HybridObservation, ...]:
            """
            Resolve the requested owned partition and run an equal-budget frozen forecast comparison.

            Args:
                phase (str): Partition or explicit sensitivity identity.
                chosen_methods (tuple[HybridMethod, ...]): Fixed laws evaluated in this phase.
                chosen_settings (HybridSettings): Explicit immutable sensitivity choices.

            Returns:
                tuple[HybridObservation, ...]: Retained causal forecasts, including explicit abstentions.
            """
            rounds = partitions[phase] if phase in partitions else partitions["test"]
            return replay_hybrids(
                rounds,
                chosen_methods,
                chosen_settings,
                phase=phase,
                direct=direct,
                source_revision=source_revision,
                clock=clock,
                on_observation=record,
                deadline=deadline,
            )

        selection = replay("selection", tuple(item for item in methods if item.key != "direct-default"), settings)
        observations.extend(selection)
        metrics = {item.method: item for item in score_hybrid(selection) if item.seconds == settings.primary_seconds}
        candidates = [item for item in methods if item.key not in {"direct-default", "neutral-half", "launch-mesh"}]
        chosen = min(
            candidates,
            key=lambda item: (
                metrics[item.key].brier if metrics[item.key].brier is not None else math.inf,
                metrics[item.key].calibration_error if metrics[item.key].calibration_error is not None else math.inf,
                metrics[item.key].late,
                -metrics[item.key].available,
                metrics[item.key].elapsed_p95 if metrics[item.key].elapsed_p95 is not None else math.inf,
                item.parameters,
                item.key,
            ),
        )
        calibration = replay("calibration", (chosen,), settings)
        observations.extend(calibration)
        scale = calibration_scale(calibration, primary_seconds=settings.primary_seconds)
        artifact = HybridArtifact(
            "hybrid-contact-v1",
            chosen.key,
            chosen.correction,
            settings.hypotheses,
            settings.forecast_seconds,
            scale,
            tuple(item.round_id for item in development),
            tuple(motion_fingerprint(item) for item in development),
            MOTION_FINGERPRINT_CONTRACT,
            source_revision,
        )
        selected_utc = timestamp()
        write_record(artifact, output / "data/selected-model.json")
        write_record(
            {"selected_utc": selected_utc, "method": chosen.key, "calibration_scale": scale, "test_outcomes_used_for_selection": False},
            output / "data/selection.json",
        )
        _LOGGER.info("Selected %s and calibration scale %.1f before outer-test replay", chosen.key, scale)
        testing = replay("test", tuple(methods), settings)
        observations.extend(testing)
        calibrated = calibrated_observations(
            tuple(item for item in testing if item.method == chosen.key), scale=scale, method="selected-calibrated"
        )
        observations.extend(calibrated)
        for observation in calibrated:
            record(observation)
        common_ids = set.intersection(
            *({item.round_id for item in testing if item.seconds == seconds and item.modeled_open} for seconds in settings.times)
        )
        observations.extend(evolve(item, phase="test-fixed-cohort") for item in (*testing, *calibrated) if item.round_id in common_ids)

        # Sensitivities preserve the selected weights and calibration; no test result can choose a new model or inference configuration.
        for history in (6, 120):
            sensitivity = evolve(settings, hypotheses=evolve(settings.hypotheses, history_frames=history))
            observations.extend(replay(f"history-{history}", (chosen,), sensitivity))
        for allowance in (0.025, 0.2):
            observations.extend(replay(f"budget-{round(allowance * 1000)}ms", (chosen,), evolve(settings, forecast_seconds=allowance)))
        illustrated = partitions["test"][:3]
        trace_settings = evolve(settings, times=ILLUSTRATION_TIMES, primary_seconds=settings.primary_seconds)
        observations.extend(
            replay_hybrids(
                illustrated,
                (chosen, next(item for item in methods if item.key == "direct-default")),
                trace_settings,
                phase="illustration",
                direct=direct,
                source_revision=source_revision,
                clock=clock,
                on_observation=record,
                deadline=deadline,
            )
        )
    test_windows = measure_contacts(partitions["test"], quantization=settings.hypotheses.quantization)
    write_record(test_windows, output / "data/test-contact-windows.json")
    summary = {**_measurement_summary(training_windows, "training"), **_measurement_summary(test_windows, "test")}
    for method in methods:
        if method.key not in {"direct-default", "neutral-half", "launch-mesh"}:
            loss = native_position_loss(test_windows, method.correction, limit=settings.fit_hypotheses)
            if loss is not None:
                summary[f"test_position_mse:{method.key}"] = loss
    scores = score_hybrid(tuple(observations))
    primary = next(
        item
        for item in scores
        if item.phase == "test" and item.method == "selected-calibrated" and item.seconds == settings.primary_seconds
    )
    gains = paired_gains(tuple(observations), "selected-calibrated", settings)
    value = f"Brier {primary.brier:.4f}" if primary.brier is not None else "no eligible primary-cutoff outcomes"
    conclusion = (
        f"Selection-only outcomes chose {chosen.key}; independent calibration fixed shrinkage {scale:g}. "
        f"At {settings.primary_seconds:g}s, selected calibrated output had {value} across {primary.eligible} eligible drops, "
        f"with {primary.available} supported on-time forecasts and neutral fallback for abstentions. "
        "This reuses previously examined retained outcomes and is exploratory. Fresh independent confirmation is pending; "
        "the packaged direct classifier remains the default. Native reconstruction addresses finite-frame timing/normal assumptions "
        "within sampled hypotheses, without proving the cause of real-data mismatch or establishing live profitability."
    )
    report = HybridReport(
        settings,
        source_revision,
        bundle,
        versions,
        source_hash,
        ownership,
        created,
        frozen,
        selected_utc,
        tuple(methods),
        chosen.key,
        scale,
        tuple(observations),
        scores,
        gains,
        summary,
        False,
        conclusion,
    )
    if runtime_digests() != bundle:
        raise ValueError("Hybrid runtime source changed during the run; retain partial evidence and replay from an immutable source")
    write_record(report, output / "data/hybrid-report.json")
    _LOGGER.info("Completed retained-data hybrid study; default promotion remains pending fresh confirmation")
    return report
