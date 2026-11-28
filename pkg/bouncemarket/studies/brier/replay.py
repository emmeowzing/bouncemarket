"""
Replay fixed CPU models against common captured evaluation evidence.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bouncemarket.studies.brier.records import ForecastSeries

__all__ = ["replay_forecasts"]


def replay_forecasts(
    paths: tuple[Path, ...],
    datasets: tuple[Path, ...],
    *,
    labels: tuple[str, ...] = (),
    every: int = 15,
    max_bytes: int = 256 * 1024 * 1024,
) -> tuple[tuple[ForecastSeries, ...], tuple[str, ...]]:
    """
    Replay fixed CPU models against the same captured rounds after known-training exclusions.

    Args:
        paths (tuple[Path, ...]): Fixed CPU model artifacts in method order.
        datasets (tuple[Path, ...]): Captured datasets shared by every method.
        labels (tuple[str, ...]): Optional method labels in model order.
        every (int): Positive causal forecast frame stride.
        max_bytes (int): Positive aggregate byte budget for models and datasets.

    Returns:
        tuple[tuple[ForecastSeries, ...], tuple[str, ...]]: Matched replay records and model/dataset digests.

    Raises:
        ValueError: If labels, model inputs, dataset bounds, or cadence are invalid.
    """
    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, dataset_fingerprint, motion_fingerprint
    from bouncemarket.studies.brier.records import ForecastSeries, ScoredForecast
    from bouncemarket.studies.models.metrics import probability_trace

    labels = labels or tuple(path.stem for path in paths)
    if len(labels) != len(paths) or every < 1:
        raise ValueError("Supply one label per model and a positive replay frame stride")
    source_bytes = sum(path.stat().st_size for path in paths)
    source_bytes += sum(path.stat().st_size for directory in datasets for path in directory.glob("round-*.json"))
    if max_bytes < 1 or source_bytes > max_bytes:
        raise ValueError("Selected models and datasets exceed the positive aggregate source-byte budget")
    models = []
    digests = []
    for path in paths:
        with path.open("rb") as stream:
            before = stream.read(min(max_bytes, 8 * 1024 * 1024) + 1)
        model, training_ids = load_model(path)
        with path.open("rb") as stream:
            after = stream.read(len(before) + 1)
        if before != after:
            raise ValueError("A model changed while loading; choose stable model artifacts")
        models.append((model, training_ids))
        digests.append(hashlib.sha256(before).hexdigest())
    rounds = combine_datasets(datasets, max_bytes=max_bytes)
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
            for point in probability_trace(model, trajectory, every=every)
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
