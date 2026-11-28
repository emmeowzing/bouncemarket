"""
Train, test, and replay prefix classifiers with whole-round separation and safe JSON weights.
"""

from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
import torch
from attrs import frozen

from bouncemarket.board import Board
from bouncemarket.features import DEFAULT_FEATURE_SPEC, FeatureSpec, prefix_features
from bouncemarket.study import PathClassifier, train_classifier
from bouncemarket.trajectories import Sample, Trajectory, load_trajectory, record_converter

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "MOTION_FINGERPRINT_CONTRACT",
    "combine_datasets",
    "dataset_rounds",
    "dataset_fingerprint",
    "evaluate_model",
    "load_model",
    "motion_fingerprint",
    "predict_probability",
    "split_rounds",
    "train_model",
]

_LOGGER = logging.getLogger(__name__)
MOTION_FINGERPRINT_CONTRACT = "canonical-numeric-motion-v1"


@frozen
class _MotionRecord:
    """
    Normalize measured float fields while preserving integer frame identities.

    Attributes:
        board (Board): Public geometry with canonical floating-point field representations.
        fps (float): Canonical frame frequency.
        samples (tuple[Sample, ...]): Integer frames and canonical floating-point coordinates.
    """

    board: Board
    fps: float
    samples: tuple[Sample, ...]


@lru_cache(maxsize=1)
def _motion_converter() -> cattrs.Converter:
    """
    Reuse the strict numeric structuring plan without exposing mutable converter registration.

    Returns:
        cattrs.Converter: Private converter used only to normalize motion records.
    """
    return record_converter()


def dataset_rounds(directory: Path, *, max_bytes: int = 256 * 1024 * 1024) -> tuple[Trajectory, ...]:
    """
    Load a bounded inventory of complete independent examples from a dataset directory.

    Args:
        directory (Path): Directory containing round-*.json files.
        max_bytes (int): Explicit aggregate source-byte budget, independent of the number of drops.

    Returns:
        tuple[Trajectory, ...]: Valid complete examples in stable filename order; partial examples are explicitly excluded.

    Raises:
        ValueError: If the inventory is empty, oversized, or contains duplicate round identities.
    """
    paths = sorted(directory.glob("round-*.json"))
    if not paths or max_bytes <= 0 or sum(path.stat().st_size for path in paths) > max_bytes:
        raise ValueError("A dataset needs round JSON files within its positive aggregate byte budget")
    rounds = tuple(load_trajectory(path) for path in paths)
    complete = tuple(trajectory for trajectory in rounds if trajectory.complete)
    if len({trajectory.round_id for trajectory in rounds}) != len(rounds):
        raise ValueError("Dataset round identities must be unique")
    _LOGGER.info("Loaded dataset: %d complete examples, %d partial examples excluded", len(complete), len(rounds) - len(complete))
    return complete


def motion_fingerprint(trajectory: Trajectory) -> str:
    """
    Identify repeated motion independently of filenames, player data, and source labels.

    Args:
        trajectory (Trajectory): Measured positions and their geometry/frame clock.

    Returns:
        str: SHA-256 binding canonical numeric motion, board, and frame rate without using its outcome.

    Raises:
        ValueError: If the internal motion cannot satisfy the strict numeric record contract.
    """
    payload = {"board": cattrs.unstructure(trajectory.board), "fps": trajectory.fps, "samples": cattrs.unstructure(trajectory.samples)}
    # Integers are valid inputs for float-annotated geometry, but JSON reloading
    # normalizes them. Hash the same typed representation before and after storage.
    try:
        normalized = _motion_converter().structure(payload, _MotionRecord)
    except cattrs.ClassValidationError as error:
        raise ValueError("Motion fingerprints require valid typed geometry and samples") from error
    return hashlib.sha256(json.dumps(cattrs.unstructure(normalized), sort_keys=True, allow_nan=False).encode()).hexdigest()


def dataset_fingerprint(rounds: tuple[Trajectory, ...]) -> str:
    """
    Bind complete source records and labels independently of input-directory ordering.

    Args:
        rounds (tuple[Trajectory, ...]): Explicit dataset partition or experiment inputs.

    Returns:
        str: SHA-256 over length-prefixed canonical round records in stable identity order.
    """
    digest = hashlib.sha256()
    for trajectory in sorted(rounds, key=lambda item: item.round_id):
        data = json.dumps(cattrs.unstructure(trajectory), sort_keys=True, allow_nan=False).encode()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def combine_datasets(directories: tuple[Path, ...], *, max_bytes: int = 256 * 1024 * 1024) -> tuple[Trajectory, ...]:
    """
    Combine live, historical, or synthetic sources while keeping repeated motion in one example.

    Args:
        directories (tuple[Path, ...]): Explicit stored datasets in caller-selected precedence order.
        max_bytes (int): Positive aggregate byte budget for all selected source files.

    Returns:
        tuple[Trajectory, ...]: Stable unique complete examples, with the first matching copy retained.

    Raises:
        ValueError: If identifiers conflict or identical motion has inconsistent settlement labels.
    """
    by_id: dict[str, str] = {}
    unique: dict[str, Trajectory] = {}
    duplicates = 0
    if max_bytes < 1 or sum(path.stat().st_size for directory in directories for path in directory.glob("round-*.json")) > max_bytes:
        raise ValueError("Selected datasets exceed the positive aggregate source-byte budget")
    for directory in directories:
        for trajectory in dataset_rounds(directory, max_bytes=max_bytes):
            fingerprint = motion_fingerprint(trajectory)
            if trajectory.round_id in by_id and by_id[trajectory.round_id] != fingerprint:
                raise ValueError("The same round identifier has conflicting motion across datasets")
            by_id[trajectory.round_id] = fingerprint
            if fingerprint in unique:
                if unique[fingerprint].outcome != trajectory.outcome:
                    raise ValueError("Repeated motion has conflicting settlement labels")
                duplicates += 1
            else:
                unique[fingerprint] = trajectory
    _LOGGER.info("Combined %d unique complete rounds; excluded %d repeated motion records", len(unique), duplicates)
    return tuple(unique.values())


def predict_probability(model: PathClassifier, trajectory: Trajectory, frame: int) -> float:
    """
    Predict the right-side probability from a stored or currently observed prefix.

    Args:
        model (PathClassifier): Trained CPU classifier.
        trajectory (Trajectory): Measured example, possibly still in progress.
        frame (int): Last permitted observed frame; later buffered coordinates are excluded.

    Returns:
        float: Right-side probability; calibration quality depends on held-out evidence.
    """
    row = torch.tensor(prefix_features(trajectory, frame, model.specification)[None, :], dtype=torch.float32, device="cpu")
    with torch.inference_mode():
        return float(torch.sigmoid(model.forward(row))[0].item())


def _rows(rounds: tuple[Trajectory, ...], specification: FeatureSpec) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Construct labeled prefix examples after whole-round assignment.

    Args:
        rounds (tuple[Trajectory, ...]): Complete examples belonging exclusively to one partition.
        specification (FeatureSpec): Causal model input contract.

    Returns:
        tuple[NDArray[np.float32], NDArray[np.float32]]: Feature rows and binary labels.
    """
    features: list[NDArray[np.float32]] = []
    labels: list[float] = []
    for trajectory in rounds:
        cutoffs = sorted({max(2, int((len(trajectory.samples) - 1) * fraction)) for fraction in (0.1, 0.25, 0.5, 0.75, 0.9)})
        for frame in cutoffs:
            features.append(prefix_features(trajectory, frame, specification))
            labels.append(float(trajectory.outcome == "right"))
    return np.asarray(features, dtype=np.float32).reshape(-1, specification.dimensions), np.asarray(labels, dtype=np.float32)


def evaluate_model(
    model: PathClassifier,
    rounds: tuple[Trajectory, ...],
    training_ids: tuple[str, ...],
    *,
    include_training: bool = False,
) -> dict[str, object]:
    """
    Evaluate only complete examples that were not used to train this model.

    Args:
        model (PathClassifier): Trained CPU prefix classifier.
        rounds (tuple[Trajectory, ...]): Candidate historical or newly collected examples.
        training_ids (tuple[str, ...]): Exact round identities used for fitting.
        include_training (bool): Explicitly score the supplied partition for a labeled resubstitution study.

    Returns:
        dict[str, object]: Held-out metrics and per-round play-by-play probabilities.

    Raises:
        ValueError: If no complete unseen round is available.
    """
    held_out = tuple(
        trajectory
        for trajectory in rounds
        if trajectory.complete
        and (
            include_training
            or (trajectory.round_id not in training_ids and motion_fingerprint(trajectory) not in model.training_fingerprints)
        )
    )
    if not held_out:
        raise ValueError("Evaluation requires complete rounds excluded from training")
    features, labels = _rows(held_out, model.specification)
    with torch.inference_mode():
        probability = torch.sigmoid(model.forward(torch.tensor(features, device="cpu"))).numpy()
    predictions = []
    for trajectory in held_out:
        predictions.append(
            {
                "round_id": trajectory.round_id,
                "outcome": trajectory.outcome,
                "prefixes": [
                    {"frame": frame, "probability_right": predict_probability(model, trajectory, frame)}
                    for frame in sorted({max(2, int((len(trajectory.samples) - 1) * fraction)) for fraction in (0.1, 0.25, 0.5, 0.75, 0.9)})
                ],
            }
        )
    return {
        "rounds": len(held_out),
        "prefixes": len(labels),
        "training_overlap": any(
            trajectory.round_id in training_ids or motion_fingerprint(trajectory) in model.training_fingerprints for trajectory in held_out
        ),
        "evaluation_scope": "supplied partition; may include training data" if include_training else "unseen whole rounds",
        "training_motion_binding": model.training_fingerprint_contract,
        "source_counts": {
            source: sum(trajectory.source == source for trajectory in held_out) for source in ("live", "historical", "synthetic")
        },
        "round_ids": [trajectory.round_id for trajectory in held_out],
        "accuracy": float(np.mean((probability >= 0.5) == (labels >= 0.5))),
        "brier_score": float(np.mean((probability - labels) ** 2)),
        "classes_present": sorted({trajectory.outcome for trajectory in held_out if trajectory.outcome is not None}),
        "play_by_play": predictions,
    }


def train_model(
    rounds: tuple[Trajectory, ...],
    output: Path,
    *,
    seed: int = 7,
    epochs: int = 200,
    specification: FeatureSpec = DEFAULT_FEATURE_SPEC,
) -> dict[str, object]:
    """
    Split by complete round, train on CPU, and save non-executable JSON model weights.

    Args:
        rounds (tuple[Trajectory, ...]): At least four unique complete examples.
        output (Path): New model JSON destination.
        seed (int): Explicit partition and parameter seed.
        epochs (int): Fixed training epochs, selected before held-out evaluation.
        specification (FeatureSpec): Derivative feature order and causal smoothing window.

    Returns:
        dict[str, object]: Model metadata, exact partition identities, input digest, and held-out evidence.

    Raises:
        ValueError: If examples are incomplete, duplicate, or too few for a round-level split.
    """
    if len(rounds) < 4 or any(not trajectory.complete or len(trajectory.samples) < 3 for trajectory in rounds):
        raise ValueError("Training requires at least four complete measured rounds")
    if len({trajectory.round_id for trajectory in rounds}) != len(rounds):
        raise ValueError("Training round identities must be unique")
    training, testing = split_rounds(rounds, seed)
    features, labels = _rows(training, specification)
    _LOGGER.info("Training CPU model: %d rounds; holding out %d entire rounds", len(training), len(testing))
    model = train_classifier(features, labels, seed=seed, epochs=epochs, specification=specification)
    ids = tuple(trajectory.round_id for trajectory in training)
    model.training_fingerprints = tuple(motion_fingerprint(trajectory) for trajectory in training)
    model.training_fingerprint_contract = MOTION_FINGERPRINT_CONTRACT
    report: dict[str, object] = {
        "version": 2,
        "device": "cpu",
        "seed": seed,
        "epochs": epochs,
        "feature_contract": "causal-prefix-polynomial-v2",
        "features": cattrs.unstructure(specification),
        "input_sha256": dataset_fingerprint(rounds),
        "torch_version": str(torch.__version__),
        "training_rounds": list(ids),
        "training_motion_sha256": list(model.training_fingerprints),
        "motion_fingerprint_contract": model.training_fingerprint_contract,
        "test_rounds": [trajectory.round_id for trajectory in testing],
        "weights": {name: value.tolist() for name, value in model.state_dict().items()},
        "evaluation": evaluate_model(model, testing, ids),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    _LOGGER.info("Saved CPU model with whole-round held-out evidence")
    return report


def split_rounds(rounds: tuple[Trajectory, ...], seed: int) -> tuple[tuple[Trajectory, ...], tuple[Trajectory, ...]]:
    """
    Assign complete rounds before deriving any training or evaluation prefixes.

    Args:
        rounds (tuple[Trajectory, ...]): At least four unique complete examples.
        seed (int): Explicit stable partition seed.

    Returns:
        tuple[tuple[Trajectory, ...], tuple[Trajectory, ...]]: Training and held-out partitions.

    Raises:
        ValueError: If the examples cannot support a separate round-level evaluation.
    """
    if (
        len(rounds) < 4
        or len({item.round_id for item in rounds}) != len(rounds)
        or len({motion_fingerprint(item) for item in rounds}) != len(rounds)
        or any(not item.complete for item in rounds)
    ):
        raise ValueError("A whole-round split requires four unique complete examples")
    ordered = sorted(rounds, key=lambda trajectory: hashlib.sha256(f"{seed}:{trajectory.round_id}".encode()).digest())
    test_count = max(1, len(rounds) // 4)
    return tuple(ordered[test_count:]), tuple(ordered[:test_count])


def load_model(path: Path) -> tuple[PathClassifier, tuple[str, ...]]:
    """
    Load only the fixed CPU classifier's finite JSON tensor shapes.

    Args:
        path (Path): Previously saved model JSON, at most one MiB.

    Returns:
        tuple[PathClassifier, tuple[str, ...]]: CPU model and original training-round identities.

    Raises:
        ValueError: If metadata, keys, tensor shapes, or numerical values are invalid.
    """
    with path.open("rb") as stream:
        data = stream.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError("Model exceeds one MiB")
    payload = json.loads(data)
    if (
        not isinstance(payload, dict)
        or type(payload.get("version")) is not int
        or payload.get("version") not in {1, 2}
        or payload.get("device") != "cpu"
        or payload.get("feature_contract") not in {"prefix-x-y-vx-vy-normalized-v1", "causal-prefix-polynomial-v2"}
        or not isinstance(payload.get("weights"), dict)
        or not isinstance(payload.get("training_rounds"), list)
        or any(not isinstance(value, str) for value in payload["training_rounds"])
    ):
        raise ValueError("Invalid CPU model metadata")
    specification = FeatureSpec()
    fingerprints: tuple[str, ...] = ()
    if payload["version"] == 2:
        if payload["feature_contract"] != "causal-prefix-polynomial-v2" or "features" not in payload:
            raise ValueError("Invalid model feature contract")
        try:
            specification = record_converter().structure(payload["features"], FeatureSpec)
        except (ValueError, TypeError, cattrs.ClassValidationError) as error:
            raise ValueError("Invalid model feature specification") from error
        raw_fingerprints = payload.get("training_motion_sha256")
        if (
            not isinstance(raw_fingerprints, list)
            or len(raw_fingerprints) != len(payload["training_rounds"])
            or any(
                not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                for value in raw_fingerprints
            )
        ):
            raise ValueError("Invalid model training-motion fingerprints")
        fingerprints = tuple(raw_fingerprints)
    elif payload["feature_contract"] != "prefix-x-y-vx-vy-normalized-v1":
        raise ValueError("Invalid legacy model feature contract")
    model = PathClassifier(0, specification)
    model.training_fingerprints = fingerprints
    contract = payload.get("motion_fingerprint_contract", "legacy-json-motion-v1" if fingerprints else "unavailable")
    if (
        not isinstance(contract, str)
        or contract not in {MOTION_FINGERPRINT_CONTRACT, "legacy-json-motion-v1", "unavailable"}
        or (not fingerprints and contract != "unavailable")
    ):
        raise ValueError("Unsupported training-motion fingerprint contract")
    model.training_fingerprint_contract = contract
    state: dict[str, torch.Tensor] = {}
    expected = model.state_dict()
    if set(payload["weights"]) != set(expected):
        raise ValueError("Model tensor keys differ from the supported classifier")
    for name, tensor in expected.items():
        try:
            raw_values = np.asarray(payload["weights"][name], dtype=object)
            if any(type(value) not in {int, float} for value in raw_values.flat):
                raise ValueError("Model weights must be JSON numbers")
            values = raw_values.astype(np.float32)
        except (ValueError, TypeError) as error:
            raise ValueError("Model contains invalid tensor values") from error
        if values.shape != tuple(tensor.shape) or not np.isfinite(values).all():
            raise ValueError("Model contains invalid tensor values or shapes")
        state[name] = torch.tensor(values, dtype=torch.float32, device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, tuple(payload["training_rounds"])
