"""
Fit one immutable settled-round batch in an isolated accelerator process.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from threading import Event
from time import monotonic

from attrs import asdict, frozen

from bouncemarket.learning.limits import (
    MAX_COHORT_BYTES,
    MAX_MODEL_BYTES,
    MAX_TRAINING_REQUEST_BYTES,
    MAX_TRAINING_ROUNDS,
    MAX_VALIDATION_ROUNDS,
)
from bouncemarket.learning.lineage import LineageReference, OnlineCheckpoint, RoundInput, read_lineage
from bouncemarket.storage import publish_bytes

__all__ = ["TrainingRequest", "encode_training_request", "run_request"]

_LOGGER = logging.getLogger(__name__)


@frozen
class TrainingRequest:
    """
    Bind one local worker to explicit immutable inputs without account credentials.

    Attributes:
        training (tuple[str, ...]): Settled complete training record paths.
        validation (tuple[str, ...]): Frozen whole-round validation paths, excluded from fitting.
        incumbent (str): Portable neural model supplying the frozen architecture and feature contract.
        candidate (str): New exclusive portable model destination.
        result (str): New exclusive numerical receipt destination.
        device (str): Explicit cpu, mps or cuda backend; admission resolves auto before launch.
        epochs (int): Bounded optimizer iterations.
        seed (int): Explicit parameter initialization seed.
        anchors (tuple[str, ...]): Original pinned training identities, preserved across restarts.
        lineage (LineageReference | None): Exact cumulative exclusion prefix for this fit; absent for legacy direct callers.
    """

    training: tuple[str, ...]
    validation: tuple[str, ...]
    incumbent: str
    candidate: str
    result: str
    device: str
    epochs: int
    seed: int = 7
    anchors: tuple[str, ...] = ()
    lineage: LineageReference | None = None


def encode_training_request(request: TrainingRequest) -> bytes:
    """
    Serialize the exact worker envelope under the same finite bound enforced by its independent reader.

    Args:
        request (TrainingRequest): Immutable fitting, validation and checkpoint references without account credentials.

    Returns:
        bytes: Finite JSON control data ready for exclusive owned-file publication.

    Raises:
        ValueError: If the encoded envelope exceeds the shared four-MiB control budget or contains nonfinite values.
    """
    data = (json.dumps(asdict(request), indent=2, allow_nan=False) + "\n").encode()
    if len(data) > MAX_TRAINING_REQUEST_BYTES:
        raise ValueError("Online training request exceeds the four-MiB control budget")
    return data


def run_request(request: TrainingRequest, cancelled: Event) -> None:
    """
    Fit training data only and score a completed portable CPU model on the same fixed cohort.

    Args:
        request (TrainingRequest): Explicit local input/output paths, backend and fixed training budget.
        cancelled (Event): Runtime-owned cooperative cancellation state.

    Returns:
        None: Publishes one exclusive candidate and exact-input score receipt after completed work.

    Raises:
        ValueError: If workload bounds, settlement, independence or source inputs are invalid.
        InterruptedError: If cancellation occurs before fitting or publication completes.
    """
    if cancelled.is_set():
        raise InterruptedError("Online training cancelled before accelerator initialization")
    import torch

    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.evaluation import evaluate_model
    from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
    from bouncemarket.learning.training import fit_model
    from bouncemarket.trajectories.serialization import load_trajectory

    torch.set_num_threads(1)
    if (
        not 4 <= len(request.training) <= MAX_TRAINING_ROUNDS
        or not 1 <= len(request.validation) <= MAX_VALIDATION_ROUNDS
        or request.device not in {"cpu", "mps", "cuda"}
        or not 1 <= request.epochs <= 1000
    ):
        raise ValueError("Use bounded independent training/validation cohorts and an explicit supported device")
    paths = (*request.training, *request.validation)
    if sum(Path(path).stat().st_size for path in paths) > MAX_COHORT_BYTES:
        raise ValueError("Online training inputs exceed the shared bounded cohort byte budget")
    training = tuple(load_trajectory(Path(path)) for path in request.training)
    validation = tuple(load_trajectory(Path(path)) for path in request.validation)
    fingerprints = [motion_fingerprint(item) for item in (*training, *validation)]
    if (
        any(not item.complete or not item.result_added or item.outcome is None for item in (*training, *validation))
        or len(set(fingerprints)) != len(fingerprints)
        or len({item.round_id for item in (*training, *validation)}) != len(fingerprints)
    ):
        raise ValueError("Online fitting requires unique settled motion and disjoint whole-round validation")
    lineage = read_lineage(Path(request.candidate).parent, request.lineage) if request.lineage is not None else None
    if lineage is not None and (
        any(
            (entry := lineage.entry(item.round_id)) is None
            or entry.motion_sha256 != motion_fingerprint(item)
            or entry.outcome != item.outcome
            for item in training
        )
        or any(lineage.entry(item.round_id) is not None for item in validation)
        or set(motion_fingerprint(item) for item in validation).intersection(lineage.fingerprints)
    ):
        raise ValueError("Online fit or fixed validation disagrees with its cumulative admission lineage")
    incumbent, parent_ids = load_model(Path(request.incumbent), device="cpu")
    if len(incumbent.training_fingerprints) != len(parent_ids):
        raise ValueError("Warm initialization requires complete parent training-motion provenance")
    if lineage is not None:
        if any(
            (entry := lineage.entry(identity)) is None or entry.motion_sha256 != fingerprint
            for identity, fingerprint in zip(parent_ids, incumbent.training_fingerprints, strict=True)
        ):
            raise ValueError("Online lineage does not retain the adopted parent's training exclusions")
    elif not set(parent_ids) <= {item.round_id for item in training} or not set(incumbent.training_fingerprints) <= {
        motion_fingerprint(item) for item in training
    }:
        raise ValueError("Warm initialization outside the fitting cohort requires cumulative lineage")
    _LOGGER.info("Starting isolated %s fit: training_rounds=%d validation_rounds=%d", request.device, len(training), len(validation))
    fit_path = Path(request.candidate).with_suffix(".fit.json")
    started = monotonic()
    report = fit_model(
        training,
        fit_path,
        seed=request.seed,
        epochs=request.epochs,
        specification=incumbent.specification,
        network=incumbent.network,
        device=request.device,
        cancelled=cancelled.is_set,
        initial_model=incumbent,
    )
    candidate, identities = load_model(fit_path, device="cpu")
    fitted = monotonic()
    evaluation = evaluate_model(candidate, validation, identities)
    evaluated = monotonic()
    if evaluation["rounds"] != len(validation) or evaluation["training_overlap"] or cancelled.is_set():
        raise InterruptedError("Online candidate publication was cancelled or its cohort changed")
    # Export the complete fixed-cohort contract so an admitted checkpoint remains usable by a later learner invocation.
    report["test_rounds"] = [item.round_id for item in validation]
    report["validation_motion_sha256"] = [motion_fingerprint(item) for item in validation]
    report["evaluation"] = evaluation
    report["evaluation_scope"] = "reused fixed whole-round validation; future live rounds are prequential evidence"
    report["fixed_validation_partition"] = True
    report["input_sha256"] = dataset_fingerprint((*training, *validation))
    if lineage is not None:
        if any(Path(path).parent.resolve() != Path(request.candidate).parent.resolve() for path in paths):
            raise ValueError("Restartable online inputs must remain in the candidate's owned learning directory")
        checkpoint = OnlineCheckpoint(
            request.anchors,
            tuple(RoundInput(item.round_id, Path(path).name) for item, path in zip(training, request.training, strict=True)),
            tuple(RoundInput(item.round_id, Path(path).name) for item, path in zip(validation, request.validation, strict=True)),
            lineage.reference,
            hashlib.sha256(Path(request.incumbent).read_bytes()).hexdigest(),
        )
        report["version"] = 4
        report["online"] = asdict(checkpoint)
        report["training_exclusion_scope"] = "all independent admissions through the frozen fit prefix; conservative after rejected fits"
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    if len(data) > MAX_MODEL_BYTES:
        raise ValueError("Online candidate exceeds the portable model byte budget")
    if cancelled.is_set():
        raise InterruptedError("Online candidate publication cancelled")
    publish_bytes(data, Path(request.candidate))
    receipt = {
        "candidate_sha256": hashlib.sha256(Path(request.candidate).read_bytes()).hexdigest(),
        "training_sha256": dataset_fingerprint(training),
        "validation_sha256": dataset_fingerprint(validation),
        "training_rounds": len(training),
        "lineage_count": lineage.reference.count if lineage is not None else len(training),
        "parent_model_sha256": hashlib.sha256(Path(request.incumbent).read_bytes()).hexdigest(),
        "validation_rounds": len(validation),
        "brier_score": evaluation["brier_score"],
        "accuracy": evaluation["accuracy"],
        "training_device": request.device,
        "fit_seconds": fitted - started,
        "validation_seconds": evaluated - fitted,
    }
    publish_bytes((json.dumps(receipt, allow_nan=False, indent=2) + "\n").encode(), Path(request.result))
    _LOGGER.info("Completed isolated fit and fixed-cohort CPU evaluation")
