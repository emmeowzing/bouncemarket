"""
Render Brier components from committed online forecasts or matched fixed-model replays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

if TYPE_CHECKING:
    from bouncemarket.brier import ForecastSeries

__all__ = ["configure_brier", "load_online_forecasts"]


def load_online_forecasts(path: Path, *, max_bytes: int, label: str = "Committed live NN") -> tuple[ForecastSeries, str]:
    """
    Project a bounded online report into strict scored records without rerunning the model.

    Args:
        path (Path): Existing online-evaluation JSON report.
        max_bytes (int): Positive source-byte budget.
        label (str): Plot label identifying the fixed online model.

    Returns:
        tuple[ForecastSeries, str]: Eligible committed forecasts and exact report-byte digest.

    Raises:
        ValueError: If input is oversized, malformed, or lacks IDs needed to exclude training overlap.
    """
    from bouncemarket.brier import ForecastSeries, ScoredForecast
    from bouncemarket.trajectories import record_converter

    if max_bytes < 1:
        raise ValueError("Use a positive source-byte budget")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Online forecast report exceeds the selected source-byte budget")
    try:
        payload: object = json.loads(data)
        if not isinstance(payload, dict):
            raise ValueError("Invalid report object")
        predictions = payload.get("predictions")
        settlements = payload.get("settlements")
        excluded = payload.get("training_overlap_excluded", 0)
        if (
            not isinstance(predictions, list)
            or not isinstance(settlements, dict)
            or type(excluded) is not int
            or excluded < 0
            or any(type(value) is not str or value not in ("left", "right") for value in settlements.values())
        ):
            raise ValueError("Invalid report fields")
        eligible = payload.get("eligible_round_ids")
        if eligible is None:
            if excluded:
                raise ValueError("Report omits eligible IDs for excluded training rounds")
            eligible = list(settlements)
        if (
            not isinstance(eligible, list)
            or any(type(key) is not str or key not in settlements for key in eligible)
            or len(set(eligible)) != len(eligible)
            or len(settlements) - len(eligible) != excluded
        ):
            raise ValueError("Invalid eligible round selection")
        selected = []
        eligible_ids = set(eligible)
        converter = record_converter()
        for observation in predictions:
            if not isinstance(observation, dict) or type(observation.get("round_id")) is not str:
                raise ValueError("Invalid prediction object")
            key = observation["round_id"]
            point = observation.get("point")
            if not isinstance(point, dict):
                raise ValueError("Invalid prediction point")
            if key not in eligible_ids:
                continue
            selected.append(
                converter.structure(
                    {
                        "round_id": key,
                        "frame": point.get("frame"),
                        "seconds": point.get("seconds"),
                        "probability_right": point.get("probability_right"),
                        "outcome": int(settlements[key] == "right"),
                    },
                    ScoredForecast,
                )
            )
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid online forecast report; preserve explicit eligible IDs when training overlap was excluded") from error
    return ForecastSeries(label, tuple(selected), "online_committed"), hashlib.sha256(data).hexdigest()


def _replay_forecasts(arguments: argparse.Namespace) -> tuple[tuple[ForecastSeries, ...], tuple[str, ...]]:
    """
    Replay fixed CPU models against the same captured rounds after known-training exclusions.

    Args:
        arguments (argparse.Namespace): Models, labels, datasets, cadence, and source budget.

    Returns:
        tuple[tuple[ForecastSeries, ...], tuple[str, ...]]: Matched replay records and model/dataset digests.

    Raises:
        ValueError: If labels, model inputs, dataset bounds, or cadence are invalid.
    """
    import torch

    from bouncemarket.brier import ForecastSeries, ScoredForecast
    from bouncemarket.model_studies import probability_trace
    from bouncemarket.modeling import MOTION_FINGERPRINT_CONTRACT, combine_datasets, dataset_fingerprint, load_model, motion_fingerprint

    paths: list[Path] = arguments.model
    datasets: list[Path] = arguments.dataset
    labels: list[str] = arguments.label or [path.stem for path in paths]
    if len(labels) != len(paths) or arguments.every < 1:
        raise ValueError("Supply one label per model and a positive replay frame stride")
    source_bytes = sum(path.stat().st_size for path in paths)
    source_bytes += sum(path.stat().st_size for directory in datasets for path in directory.glob("round-*.json"))
    if arguments.dataset_byte_budget < 1 or source_bytes > arguments.dataset_byte_budget:
        raise ValueError("Selected models and datasets exceed the positive aggregate source-byte budget")
    torch.set_num_threads(1)
    models = []
    digests = []
    for path in paths:
        with path.open("rb") as stream:
            before = stream.read(min(arguments.dataset_byte_budget, 8 * 1024 * 1024) + 1)
        model, training_ids = load_model(path)
        with path.open("rb") as stream:
            after = stream.read(len(before) + 1)
        if before != after:
            raise ValueError("A model changed while loading; choose stable model artifacts")
        models.append((model, training_ids))
        digests.append(hashlib.sha256(before).hexdigest())
    rounds = combine_datasets(tuple(datasets), max_bytes=arguments.dataset_byte_budget)
    eligible = tuple(
        trajectory
        for trajectory in rounds
        if all(
            trajectory.round_id not in training_ids and motion_fingerprint(trajectory) not in model.training_fingerprints
            for model, training_ids in models
        )
    )
    digests.append(dataset_fingerprint(eligible))
    results = []
    for label, (model, _) in zip(labels, models, strict=True):
        forecasts = tuple(
            ScoredForecast(trajectory.round_id, point.frame, point.seconds, point.probability_right, int(trajectory.outcome == "right"))
            for trajectory in eligible
            for point in probability_trace(model, trajectory, every=arguments.every)
        )
        mode = (
            "retrospective_unseen_replay"
            if model.training_fingerprint_contract == MOTION_FINGERPRINT_CONTRACT
            else "retrospective_replay_legacy_training_bindings"
        )
        results.append(ForecastSeries(label, forecasts, mode))
    logging.info(
        "Replayed %d fixed methods on %d common evaluated drops; excluded %d known overlapping drops",
        len(models),
        len(eligible),
        len(rounds) - len(eligible),
    )
    return tuple(results), tuple(digests)


def _run(arguments: argparse.Namespace) -> int:
    """
    Select the declared evidence mode and render a bounded matched-time decomposition.

    Args:
        arguments (argparse.Namespace): Stored report or models/datasets, grouping, cadence, and output.

    Returns:
        int: Zero for shared evidence, one for an explicitly empty common cohort or interval.

    Raises:
        ValueError: If stored online and retrospective replay inputs are mixed or incomplete.
    """
    from bouncemarket.brier import render_brier_study, time_decomposition

    series: tuple[ForecastSeries, ...]
    digests: tuple[str, ...]
    if arguments.input is not None:
        if arguments.dataset or arguments.label and len(arguments.label) != 1:
            raise ValueError("Online report mode accepts one label and no replay datasets")
        method, digest = load_online_forecasts(
            arguments.input,
            max_bytes=arguments.dataset_byte_budget,
            label=arguments.label[0] if arguments.label else "Committed live NN",
        )
        series, digests = (method,), (digest,)
    else:
        if not arguments.dataset:
            raise ValueError("Fixed-model replay requires at least one captured dataset")
        series, digests = _replay_forecasts(arguments)
    study = time_decomposition(series, time_step=arguments.time_step, probability_decimals=arguments.probability_decimals)
    render_brier_study(study, arguments.output, source_sha256=digests)
    print(
        json.dumps(
            {"rounds": len(study.round_ids), "methods": len(study.curves), "study_written": True, "missing_reason": study.missing_reason}
        )
    )
    return 0 if study.curves else 1


def configure_brier(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register one lazy Brier-study leaf without importing PyTorch or Matplotlib.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning root parser registry.

    Returns:
        None: Adds stored online and matched replay modes to the ordinary dispatcher.
    """
    command = commands.add_parser("brier-study", help="plot reliability, resolution, and uncertainty versus round time")
    inputs = command.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="saved online-evaluation.json; no new forecasts are generated")
    inputs.add_argument("--model", type=Path, action="append", help="fixed model for retrospective replay; repeat for matched methods")
    command.add_argument("--dataset", type=Path, action="append", help="captured replay data, required with --model")
    command.add_argument("--label", action="append", help="one label per selected method")
    command.add_argument("--every", type=int, default=15, help="forecast frame stride for retrospective replay")
    command.add_argument("--time-step", type=float, default=0.25, help="shared motion-time checkpoint spacing in seconds")
    command.add_argument("--probability-decimals", type=int, help="explicitly round before decomposition; raw score is retained separately")
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(handler=_run)
