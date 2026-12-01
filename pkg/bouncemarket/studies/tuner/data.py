"""
Project original public receipt clocks into fixed basic-NN quote tapes without retaining private stream payloads.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path

import cattrs
from attrs import evolve

from bouncemarket.game.layout import require_canonical_layout
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, motion_fingerprint
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.limits import MAX_MODEL_BYTES
from bouncemarket.learning.tuning.records import QuoteRound, TuningQuote
from bouncemarket.studies.opportunity.operations import read_opportunity_report
from bouncemarket.studies.opportunity.records import PublicQuote
from bouncemarket.studies.tuner.records import TunerInput
from bouncemarket.trajectories.serialization import load_trajectory, record_converter
from bouncemarket.visualization.provenance import source_digests

__all__ = ["prepare_tuner_input", "read_tuner_input"]

_LOGGER = logging.getLogger(__name__)
_FORECAST_SOURCES = (
    "learning/artifacts.py",
    "learning/features.py",
    "learning/inference.py",
    "learning/network.py",
    "learning/kernels.py",
    "learning/fingerprints.py",
    "studies/tuner/data.py",
)


def _read(path: Path, maximum: int) -> bytes:
    """
    Read a bounded original regular file without following a symbolic final component.

    Args:
        path (Path): Selected original input.
        maximum (int): Actual byte allowance.

    Returns:
        bytes: Complete original bytes.

    Raises:
        ValueError: If file ownership or byte bounds are invalid.
    """
    if path.is_symlink() or not path.is_file() or maximum < 1:
        raise ValueError("Tuner evidence requires regular original files within its aggregate byte allowance")
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError("Tuner evidence exceeds its actual input-byte allowance")
    return data


def read_tuner_input(path: Path, *, allow_synthetic: bool = False) -> TunerInput:
    """
    Restore retained fixed forecast tapes without acquisition, model inference or mutation.

    Args:
        path (Path): Saved bounded tuner-input.json.
        allow_synthetic (bool): Explicit permission to admit a separate synthetic control.

    Returns:
        TunerInput: Validated immutable whole-drop campaigns.

    Raises:
        ValueError: If record format, source provenance or numerical fields are invalid.
    """
    try:
        data = record_converter().structure(json.loads(_read(path, 64 * 1024**2)), TunerInput)
    except (TypeError, ValueError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid source-bound tuner input") from error
    if data.source_kind == "synthetic" and not allow_synthetic:
        raise ValueError("Synthetic tuner controls require explicit --allow-synthetic")
    return data


def prepare_tuner_input(
    source: Path,
    events: tuple[Path, ...],
    *,
    max_bytes: int = 256 * 1024**2,
) -> TunerInput:
    """
    Bind original quote timestamps to the prior independently owned real cohorts and replay only causal fixed-NN prefixes.

    Args:
        source (Path): Validated existing opportunity study containing public original rounds and unchanged NN bytes.
        events (tuple[Path, ...]): Its original mixed streams in the original declared order.
        max_bytes (int): Aggregate consumed original byte allowance.

    Returns:
        TunerInput: Minimal public forecasts, receipt clocks and later outcomes; no account/order events survive.

    Raises:
        ValueError: If clocks are absent, sources change, inputs overlap or original hashes do not match.
    """
    if not 1 <= max_bytes <= 2 * 1024**3:
        raise ValueError("Use a finite bounded tuner dataset byte allowance")
    prior = read_opportunity_report(source)
    forecast_sources = source_digests(_FORECAST_SOURCES)
    report_path, model_path = source / "data/opportunity-report.json", source / "data/model.json"
    report_bytes, model_bytes = _read(report_path, max_bytes), _read(model_path, MAX_MODEL_BYTES)
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    model, training_ids = load_model(model_path, device="cpu")
    if (
        model.specification.kind != "position"
        or model.training_fingerprint_contract != MOTION_FINGERPRINT_CONTRACT
        or model_sha != prior.runtime_sha256.get("portable-model")
        or not training_ids
    ):
        raise ValueError("Tuner comparison requires the unchanged basic position NN with current training-motion provenance")
    expected = {key: value for key, value in prior.inputs_sha256.items() if key.startswith("events-")}
    if len(events) != len(expected):
        raise ValueError("Supply every original receipt-clock stream in its prior declared order")
    total = len(report_bytes) + len(model_bytes)
    original: dict[str, tuple[Path, str]] = {
        "prior-report": (report_path, hashlib.sha256(report_bytes).hexdigest()),
        "portable-model": (model_path, model_sha),
    }
    identities = {identity for group in prior.partitions.values() for identity in group}
    quotes: dict[str, list[tuple[PublicQuote, float]]] = defaultdict(list)
    converter = record_converter()

    # Project named public fields before any persistence. Original probabilities may come from a different online model and are ignored.
    for index, path in enumerate(events):
        data = _read(path, max_bytes - total)
        total += len(data)
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected.get(f"events-{index}"):
            raise ValueError("Tuner quote stream differs from the original source-bound capture")
        original[f"events-{index}"] = path, digest
        for line in data.splitlines():
            if len(line) > 128 * 1024:
                raise ValueError("Tuner source events must fit the bounded public projection line allowance")
            event = json.loads(line)
            if not isinstance(event, dict) or event.get("event") != "quote_forecast":
                continue
            raw = event.get("quote")
            if not isinstance(raw, dict) or raw.get("round_id") not in identities:
                continue
            projected = {
                key: raw.get(key)
                for key in (
                    "round_id",
                    "frame",
                    "left_price",
                    "right_price",
                    "left_cost",
                    "right_cost",
                    "betting_open",
                )
            }
            try:
                public = converter.structure(projected, PublicQuote)
                received = converter.structure(raw.get("received_seconds"), float)
            except (TypeError, ValueError, cattrs.ClassValidationError) as error:
                raise ValueError("Tuner input requires original finite receipt timestamps and valid public quotes") from error
            quotes[public.round_id].append((public, received))
    groups: dict[str, list[QuoteRound]] = {"development": [], "confirmation": []}
    _LOGGER.info("Replaying the unchanged basic NN at every original announcement for the separate tuner study")
    for phase in ("calibration", "selection", "confirmation"):
        for identity in prior.partitions[phase]:
            path = source / "data" / phase / "rounds" / f"round-{identity}.json"
            data = _read(path, max_bytes - total)
            total += len(data)
            original[f"{phase}:{path.name}"] = path, hashlib.sha256(data).hexdigest()
            trajectory = load_trajectory(path)
            require_canonical_layout(trajectory.board)
            motion = motion_fingerprint(trajectory)
            if (
                not trajectory.complete
                or trajectory.source not in {"live", "historical"}
                or trajectory.round_id != identity
                or trajectory.fps != 60
                or tuple(sample.frame for sample in trajectory.samples) != tuple(range(len(trajectory.samples)))
                or identity in training_ids
                or motion in model.training_fingerprints
                or not quotes[identity]
            ):
                raise ValueError("Tuner source rounds must retain independent complete real motion outside outcome-NN training")
            issued = []
            for quote, received in quotes[identity]:
                if not 2 <= quote.frame < len(trajectory.samples):
                    raise ValueError("Tuner announcements must have the collector's three causal positions within retained motion")
                prefix = evolve(
                    trajectory,
                    samples=trajectory.samples[: quote.frame + 1],
                    arrivals=(),
                    complete=False,
                    outcome=None,
                    result_added=False,
                    incomplete_reason="Fixed causal tuner-study forecast without later motion or truth",
                )
                probability = predict_probability(model, prefix, quote.frame)
                issued.append(
                    TuningQuote(quote.frame, received, 1 - probability, probability, quote.left_cost, quote.right_cost, quote.betting_open)
                )
            group = "confirmation" if phase == "confirmation" else "development"
            groups[group].append(QuoteRound(identity, motion, model_sha, tuple(issued), trajectory.outcome == "right"))
    for path, digest in original.values():
        if hashlib.sha256(_read(path, max_bytes)).hexdigest() != digest:
            raise ValueError("A tuner source changed during causal forecast admission")
    if source_digests(_FORECAST_SOURCES) != forecast_sources:
        raise ValueError("Fixed-forecast implementation changed during tuner source admission")
    result = TunerInput(
        "tuner-input-v1",
        "real-replay",
        model_sha,
        tuple(groups["development"]),
        tuple(groups["confirmation"]),
        {key: digest for key, (_, digest) in original.items()},
        forecast_sources,
    )
    _LOGGER.info(
        "Retained public tuner tapes: development=%d later=%d; original private events discarded",
        len(result.development),
        len(result.confirmation),
    )
    return result
