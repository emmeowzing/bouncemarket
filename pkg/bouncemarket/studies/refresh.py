"""
Refresh public evidence, fixed CPU models, live decisions, and local study artifacts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
from attrs import frozen

if TYPE_CHECKING:
    from bouncemarket.game.models import PlayerConfig
    from bouncemarket.studies.live.predictors import ForecastMethod
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["RefreshConfig", "acquire_refresh", "fit_refresh", "collect_refresh", "finish_refresh", "run_refresh"]

_LOGGER = logging.getLogger(__name__)
_LABELS = ("position", "velocity-3", "velocity-9", "acceleration-3", "acceleration-9")


@frozen
class RefreshConfig:
    """
    Declare bounded acquisition and computation inputs before observing test outcomes.

    Attributes:
        output (Path): New exclusively owned campaign directory.
        share_ids (tuple[str, ...]): Previously selected public historical segments to retrieve again.
        development_rounds (int): Complete live development target, at least four.
        test_rounds (int): Later independent live evaluation target.
        seconds (float): Separate finite wall-clock budget for each collection.
        seed (int): Fixed partition and training initialization seed.
        epochs (int): Fixed CPU training budget for all feature variants.
        stride (int): Common announced-frame forecast cadence.
        development_dataset (Path | None): Optional already acquired live development collection.
        existing_campaign (bool): Explicitly reopen an acquired campaign for a later independent stage.
    """

    output: Path
    share_ids: tuple[str, ...]
    development_rounds: int = 20
    test_rounds: int = 10
    seconds: float = 1200.0
    seed: int = 7
    epochs: int = 200
    stride: int = 30
    development_dataset: Path | None = None
    existing_campaign: bool = False

    def __attrs_post_init__(self) -> None:
        """
        Reject invalid budgets and an already owned output before any network access.

        Returns:
            None: Validates workload and publication ownership.

        Raises:
            ValueError: If inputs are invalid or the output already contains evidence.
        """
        import re

        if (
            not self.share_ids
            or len(set(self.share_ids)) != len(self.share_ids)
            or any(not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", key) for key in self.share_ids)
            or self.development_rounds < 4
            or self.test_rounds < 1
            or not math.isfinite(self.seconds)
            or not 1 <= self.seconds <= 3600
            or not 0 <= self.seed < 2**32 - 1
            or not 1 <= self.epochs <= 1000
            or not 1 <= self.stride <= 3600
            or self.output.exists()
            and any(self.output.iterdir())
            and not self.existing_campaign
        ):
            raise ValueError("Use selected public replay IDs, bounded positive budgets, and a new refresh directory")


def _save(path: Path, value: object) -> None:
    """
    Save one new structured evidence artifact without overwriting an earlier result.

    Args:
        path (Path): New local artifact path.
        value (object): Non-executable JSON-compatible data or immutable attrs record.

    Returns:
        None: Creates parents and writes strict JSON exclusively.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(cattrs.unstructure(value), stream, indent=2, allow_nan=False)
        stream.write("\n")


def _acquire(config: PlayerConfig, settings: RefreshConfig) -> tuple[tuple[Trajectory, ...], tuple[str, ...]]:
    """
    Re-fetch selected history and collect or admit explicitly supplied real development rounds.

    Args:
        config (PlayerConfig): In-memory observer credential and public origin.
        settings (RefreshConfig): Validated acquisition inputs and owned output.

    Returns:
        tuple[tuple[Trajectory, ...], tuple[str, ...]]: Deduplicated development evidence and required historical training IDs.

    Raises:
        ValueError: If capture is incomplete, geometry changes, or external development evidence is unsuitable.
    """
    from bouncemarket.game.board import fetch_board
    from bouncemarket.game.capture import capture_rounds
    from bouncemarket.game.layout import require_canonical_layout
    from bouncemarket.game.replays import fetch_replay
    from bouncemarket.learning.datasets import combine_datasets, dataset_rounds
    from bouncemarket.trajectories.serialization import save_trajectory

    board = fetch_board(config.base_url)
    require_canonical_layout(board)
    _save(settings.output / "board.json", board)
    history = settings.output / "history"
    history.mkdir()
    historical_ids = []
    for key in settings.share_ids:
        trajectory = fetch_replay(config.base_url, key)
        if not trajectory.complete or trajectory.board != board:
            raise ValueError("Historical replay must be complete and use the freshly observed geometry")
        save_trajectory(trajectory, history / f"round-{trajectory.round_id}.json")
        historical_ids.append(trajectory.round_id)
    development = settings.development_dataset or settings.output / "development"
    if settings.development_dataset is None:
        count = capture_rounds(config, development, rounds=settings.development_rounds, seconds=settings.seconds)
        if count < settings.development_rounds:
            raise ValueError("Development capture did not reach its requested complete-round target; retained records remain available")
    admitted = dataset_rounds(development)
    if len(admitted) != settings.development_rounds or any(item.source != "live" or item.board != board for item in admitted):
        raise ValueError("Development data must contain exactly the requested complete live rounds on the fresh board")
    rounds = combine_datasets((history, development))
    _save(
        settings.output / "development-inputs.json",
        {
            "historical_training_ids": historical_ids,
            "live_round_ids": [item.round_id for item in admitted],
            "external_development_dataset": settings.development_dataset is not None,
            "rounds_after_motion_deduplication": len(rounds),
        },
    )
    return rounds, tuple(historical_ids)


def _finish_studies(rounds: tuple[Trajectory, ...], live: tuple[Trajectory, ...], settings: RefreshConfig) -> None:
    """
    Render diagnostics and fixed-model replays using the same already collected records.

    Args:
        rounds (tuple[Trajectory, ...]): Original historical and live development inputs.
        live (tuple[Trajectory, ...]): Later independently settled test sample.
        settings (RefreshConfig): Fixed computation settings and output ownership.

    Returns:
        None: Saves complete motion, distributions, neural depth curves, and explicit synthetic controls.
    """
    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.evaluation import evaluate_model
    from bouncemarket.physics.calibration.serialization import load_calibration
    from bouncemarket.physics.ensemble import forecast_ensemble
    from bouncemarket.physics.simulation import simulate_dataset
    from bouncemarket.studies.brier.alignment import time_decomposition
    from bouncemarket.studies.brier.rendering import render_brier_study
    from bouncemarket.studies.brier.replay import replay_forecasts
    from bouncemarket.studies.distributions.rendering import compare_runs
    from bouncemarket.studies.models.comparison import render_feature_study
    from bouncemarket.studies.models.rendering import render_model_study
    from bouncemarket.studies.synthetic import StudyConfig, run_study
    from bouncemarket.visualization.trajectories import render_study

    output = settings.output
    calibration = load_calibration(output / "physics-fit.json")
    for trajectory in (*rounds, *live):
        render_study(trajectory, output / "motion" / trajectory.round_id, calibration=calibration)
    for label in _LABELS:
        model, training_ids = load_model(output / "models" / f"model-{label}.json")
        render_model_study(model, training_ids, (*rounds, *live), output / "neural" / label, examples=3, every=3)
        _save(output / "evaluation" / f"{label}.json", evaluate_model(model, live, training_ids))

    history = tuple(item for item in rounds if item.source == "historical")
    development = tuple(item for item in rounds if item.source == "live")
    compare_runs((("Historical", history), ("Development", development), ("Later live test", live)), output / "distributions")
    sizes = tuple(size for size in (5, 10, 20) if size <= min(len(development), len(live)))
    compare_runs((("Development", development), ("Later live test", live)), output / "sample-sizes", sample_sizes=sizes)
    _save(output / "historical-ensemble.json", forecast_ensemble(history[0], 10, calibration.parameters, members=16, seed=settings.seed))

    # Synthetic observation perturbations stay separate from real data and never add forces to the upstream law.
    control = run_study(StudyConfig(seed=settings.seed))
    _save(output / "synthetic-control.json", control)
    clean = simulate_dataset(rounds[0].board, output / "synthetic-clean", seed=settings.seed)
    noisy = simulate_dataset(rounds[0].board, output / "synthetic-noisy", seed=settings.seed, measurement_noise=0.5)
    clean = tuple(item for item in clean if item.complete)
    noisy = tuple(item for item in noisy if item.complete)
    render_feature_study(clean, output / "synthetic-features", epochs=settings.epochs, seed=settings.seed)
    compare_runs((("Synthetic clean", clean), ("Synthetic noisy", noisy)), output / "synthetic-distributions")
    if live:
        paths = tuple(output / "models" / f"model-{label}.json" for label in _LABELS)
        series, digests = replay_forecasts(paths, (output / "live" / "rounds",), labels=_LABELS, every=15)
        render_brier_study(time_decomposition(series), output / "brier-replay", source_sha256=digests)


def acquire_refresh(config: PlayerConfig, settings: RefreshConfig) -> dict[str, object]:
    """
    Collect the selected history and development cohort without fitting or rendering.

    Args:
        config (PlayerConfig): Explicit observer configuration, kept out of persisted reports.
        settings (RefreshConfig): Bounded collection inputs and owned campaign directory.

    Returns:
        dict[str, object]: Acquisition start and exact selected historical identities.
    """
    settings.output.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat()
    rounds, required = _acquire(config, settings)
    report: dict[str, object] = {"started_at": started, "historical_training_rounds": list(required), "development_rounds": len(rounds)}
    _save(settings.output / "acquisition.json", report)
    return report


def _development(settings: RefreshConfig) -> tuple[tuple[Trajectory, ...], tuple[str, ...]]:
    """
    Reload one frozen development/history boundary for independent CI stages.

    Args:
        settings (RefreshConfig): Owned campaign and optional original development directory.

    Returns:
        tuple[tuple[Trajectory, ...], tuple[str, ...]]: Deduplicated source rounds and explicit historical training identities.
    """
    from bouncemarket.learning.datasets import combine_datasets

    acquisition = json.loads((settings.output / "acquisition.json").read_text())
    rounds = combine_datasets((settings.output / "history", settings.development_dataset or settings.output / "development"))
    return rounds, tuple(acquisition["historical_training_rounds"])


def fit_refresh(settings: RefreshConfig) -> dict[str, object]:
    """
    Fit and freeze every real-data method before later evaluation capture.

    Args:
        settings (RefreshConfig): Original partition seed, training budget and acquired campaign.

    Returns:
        dict[str, object]: Explicit real-data partition identities and model bindings.
    """
    from bouncemarket.learning.datasets import split_rounds
    from bouncemarket.physics.calibration.diagnostics import flight_residuals
    from bouncemarket.physics.calibration.fitting import calibrate
    from bouncemarket.studies.models.comparison import render_feature_study

    rounds, required = _development(settings)
    training, validation = split_rounds(rounds, settings.seed, required_training_ids=required)
    calibration = calibrate(training)
    residuals = []
    for trajectory in validation:
        values = flight_residuals(trajectory, calibration.parameters)
        residuals.append(
            {"round_id": trajectory.round_id, "position_rmse_pixels": float((values[:, 1:] ** 2).mean() ** 0.5) if len(values) else None}
        )
    _save(settings.output / "physics-fit.json", {"calibration": calibration, "held_out_rounds": residuals})
    render_feature_study(rounds, settings.output / "models", seed=settings.seed, epochs=settings.epochs, required_training_ids=required)
    methods = _methods(settings, rounds)
    report: dict[str, object] = {
        "frozen_before_live_collection": datetime.now(UTC).isoformat(),
        "seed": settings.seed,
        "epochs": settings.epochs,
        "stride": settings.stride,
        "methods": [{"key": method.key, "source_sha256": method.source_sha256, "description": method.description} for method in methods],
        "training_rounds": [item.round_id for item in training],
        "validation_rounds": [item.round_id for item in validation],
    }
    _save(settings.output / "forecast-methods.json", report)
    _LOGGER.info("Froze %d methods before the later live evaluation cohort", len(methods))
    return report


def _methods(settings: RefreshConfig, rounds: tuple[Trajectory, ...]) -> tuple[ForecastMethod, ...]:
    """
    Load only previously frozen method artifacts at a stage boundary.

    Args:
        settings (RefreshConfig): Owned fitted campaign.
        rounds (tuple[Trajectory, ...]): Exact development evidence for physical overlap exclusion.

    Returns:
        tuple[ForecastMethod, ...]: Shared neural, physical, server and neutral method bindings.
    """
    from bouncemarket.studies.live.predictors import constant_method, neural_method, physical_method, server_method

    methods = tuple(neural_method(settings.output / "models" / f"model-{label}.json", key=label) for label in _LABELS) + (
        physical_method(settings.output / "physics-fit.json", rounds),
        server_method(),
        constant_method(),
    )
    return methods


def collect_refresh(config: PlayerConfig, settings: RefreshConfig) -> int:
    """
    Commit shared live forecasts without fitting or generating figures.

    Args:
        config (PlayerConfig): Explicit existing observer, held only in memory.
        settings (RefreshConfig): Frozen method campaign and bounded evaluation target.

    Returns:
        int: Complete independently settled evaluation drops.
    """
    from bouncemarket.game.capture import capture_rounds
    from bouncemarket.studies.live.comparison import ComparisonRecorder

    rounds, _ = _development(settings)
    methods = _methods(settings, rounds)
    online = settings.output / "live"
    online.mkdir()
    descriptor = os.open(online / "online-predictions.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        recorder = ComparisonRecorder(methods, stream, settings.stride)
        try:
            count = capture_rounds(
                config,
                online / "rounds",
                rounds=settings.test_rounds,
                seconds=settings.seconds,
                on_prefix=recorder.observe,
                on_round=recorder.settle,
            )
        finally:
            _save(online / "capture.json", {"complete_rounds": len(recorder.completed), "target": settings.test_rounds})
    return count


def finish_refresh(settings: RefreshConfig) -> dict[str, object]:
    """
    Score committed events and render the collected campaign without game access or refitting live-evaluation methods.

    Args:
        settings (RefreshConfig): Original budgets, frozen methods and collected source cohorts.

    Returns:
        dict[str, object]: Exact source/artifact bindings, real-data partitions and observed acquisition counts.

    Raises:
        ValueError: If an audit event refers to a method outside the frozen inventory.
    """
    from bouncemarket.learning.datasets import dataset_rounds
    from bouncemarket.learning.devices import execution_metadata
    from bouncemarket.learning.fingerprints import dataset_fingerprint
    from bouncemarket.studies.live.comparison import ComparisonRecorder
    from bouncemarket.studies.live.records import OnlinePrediction
    from bouncemarket.trajectories.serialization import record_converter
    from bouncemarket.visualization.provenance import source_digests

    rounds, required = _development(settings)
    online = settings.output / "live"
    methods = _methods(settings, rounds)
    recorder = ComparisonRecorder(methods, StringIO(), settings.stride)
    live = dataset_rounds(online / "rounds")
    recorder.completed = {trajectory.round_id: trajectory for trajectory in live}
    with (online / "online-predictions.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "settlement":
                continue
            key = event.get("method")
            if key not in recorder.predictions:
                raise ValueError("Committed forecast refers to a method outside the frozen inventory")
            if event["event"] == "prediction":
                recorder.predictions[key].append(record_converter().structure(event["observation"], OnlinePrediction))
            elif event["event"] == "abstention":
                recorder.unavailable[key] += 1
    recorder.report(online)
    _finish_studies(rounds, live, settings)
    acquisition = json.loads((settings.output / "acquisition.json").read_text())
    frozen = json.loads((settings.output / "forecast-methods.json").read_text())
    count = len(live)
    artifacts = {
        str(path.relative_to(settings.output)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(settings.output.rglob("*"))
        if path.is_file()
    }
    report: dict[str, object] = {
        "started_at": acquisition["started_at"],
        "finished_at": datetime.now(UTC).isoformat(),
        **execution_metadata(),
        "historical_training_rounds": required,
        "live_development_rounds": settings.development_rounds,
        "training_rounds": frozen["training_rounds"],
        "validation_rounds": frozen["validation_rounds"],
        "later_live_test_rounds": count,
        "target_live_test_rounds": settings.test_rounds,
        "target_reached": count >= settings.test_rounds,
        "development_input_sha256": dataset_fingerprint(rounds),
        "live_input_sha256": dataset_fingerprint(live),
        "source_sha256": source_digests(("studies/refresh.py", "studies/live/comparison.py", "studies/live/predictors.py")),
        "artifacts": artifacts,
        "scope": (
            "Local CPU studies; synthetic controls separate; all fixed real-data methods issued live left/right forecasts; no orders placed"
        ),
    }
    _save(settings.output / "refresh.json", report)
    _LOGGER.info("Completed local refresh with %d artifacts and %d later live test drops", len(artifacts), count)
    return report


def run_refresh(config: PlayerConfig, settings: RefreshConfig) -> dict[str, object]:
    """
    Execute the same explicitly staged campaign locally in dependency order.

    Args:
        config (PlayerConfig): Existing observer, kept out of reports.
        settings (RefreshConfig): Bounded acquisition, fitting and rendering contract.

    Returns:
        dict[str, object]: Final campaign evidence after acquisition, frozen fitting and later live scoring.
    """
    import torch

    torch.set_num_threads(1)
    acquire_refresh(config, settings)
    fit_refresh(settings)
    collect_refresh(config, settings)
    return finish_refresh(settings)
