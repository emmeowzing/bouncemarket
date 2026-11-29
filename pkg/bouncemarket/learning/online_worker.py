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

from attrs import frozen

from bouncemarket.storage import publish_bytes

__all__ = ["TrainingRequest", "run_request"]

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
    """

    training: tuple[str, ...]
    validation: tuple[str, ...]
    incumbent: str
    candidate: str
    result: str
    device: str
    epochs: int
    seed: int = 7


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
        not 4 <= len(request.training) <= 512
        or not 1 <= len(request.validation) <= 128
        or request.device not in {"cpu", "mps", "cuda"}
        or not 1 <= request.epochs <= 1000
    ):
        raise ValueError("Use bounded independent training/validation cohorts and an explicit supported device")
    paths = (*request.training, *request.validation)
    if sum(Path(path).stat().st_size for path in paths) > 256 * 1024 * 1024:
        raise ValueError("Online training inputs exceed 256 MiB")
    training = tuple(load_trajectory(Path(path)) for path in request.training)
    validation = tuple(load_trajectory(Path(path)) for path in request.validation)
    fingerprints = [motion_fingerprint(item) for item in (*training, *validation)]
    if (
        any(not item.complete or not item.result_added or item.outcome is None for item in (*training, *validation))
        or len(set(fingerprints)) != len(fingerprints)
        or len({item.round_id for item in (*training, *validation)}) != len(fingerprints)
    ):
        raise ValueError("Online fitting requires unique settled motion and disjoint whole-round validation")
    incumbent, _ = load_model(Path(request.incumbent), device="cpu")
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
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    if len(data) > 1024 * 1024:
        raise ValueError("Online candidate exceeds the one-MiB portable model budget")
    if cancelled.is_set():
        raise InterruptedError("Online candidate publication cancelled")
    publish_bytes(data, Path(request.candidate))
    receipt = {
        "candidate_sha256": hashlib.sha256(Path(request.candidate).read_bytes()).hexdigest(),
        "training_sha256": dataset_fingerprint(training),
        "validation_sha256": dataset_fingerprint(validation),
        "training_rounds": len(training),
        "validation_rounds": len(validation),
        "brier_score": evaluation["brier_score"],
        "accuracy": evaluation["accuracy"],
        "training_device": request.device,
        "fit_seconds": fitted - started,
        "validation_seconds": evaluated - fitted,
    }
    publish_bytes((json.dumps(receipt, allow_nan=False, indent=2) + "\n").encode(), Path(request.result))
    _LOGGER.info("Completed isolated fit and fixed-cohort CPU evaluation")
