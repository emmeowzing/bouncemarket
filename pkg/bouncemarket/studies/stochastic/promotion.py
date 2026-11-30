"""
Select a retained position checkpoint by fixed validation Brier and preserve exact default-replacement evidence.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

from attrs import frozen

from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.evaluation import evaluate_model
from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.learning.limits import MAX_MODEL_BYTES
from bouncemarket.storage import publish_bytes, replace_bytes
from bouncemarket.studies.stochastic.records import Forecast, ModelRun, StudyPlan
from bouncemarket.studies.stochastic.storage import owned_path, read_record, read_study, write_record
from bouncemarket.trajectories.records import Trajectory

__all__ = ["ValidationCandidate", "PromotionReceipt", "select_position", "promote_position"]

_LOGGER = logging.getLogger(__name__)


@frozen
class ValidationCandidate:
    """
    Bind one frozen initialization to its complete earlier-validation score.

    Attributes:
        model (ModelRun): Exact saved checkpoint and fitting metadata.
        count (int): One observation per validation parent and declared depth.
        brier (float): Mean squared probability error across those rows.
        accuracy (float): Descriptive threshold accuracy, unused for selection.
    """

    model: ModelRun
    count: int
    brier: float
    accuracy: float


@frozen
class PromotionReceipt:
    """
    Preserve default selection, original bytes and evidence limits without modifying frozen study results.

    Attributes:
        version (int): Receipt format one.
        policy (str): Explicit validation-Brier selection requested by the operator, without a live-confirmation claim.
        recorded_at (str): Actual UTC publication time supplied by the CLI.
        study_revision (str): Exact original measurement implementation.
        plan_sha256 (str): Pre-fit declaration digest.
        validation_sha256 (str): Exact earlier-validation predictions used for selection.
        previous_sha256 (str): Previous packaged model, preserved separately.
        selected_sha256 (str): Unmodified frozen checkpoint bytes.
        promoted_sha256 (str): Same weights plus original validation metadata for live-learning compatibility.
        candidates (tuple[ValidationCandidate, ...]): All position initializations ranked without using outer-test scores.
        scope (str): Synthetic, reused-test and fresh-live limitations.
    """

    version: int
    policy: str
    recorded_at: str
    study_revision: str
    plan_sha256: str
    validation_sha256: str
    previous_sha256: str
    selected_sha256: str
    promoted_sha256: str
    candidates: tuple[ValidationCandidate, ...]
    scope: str


def select_position(plan: StudyPlan, models: tuple[ModelRun, ...], forecasts: tuple[Forecast, ...]) -> tuple[ValidationCandidate, ...]:
    """
    Rank position checkpoints by complete fixed-validation Brier, breaking exact ties by initialization seed.

    Args:
        plan (StudyPlan): Original disjoint whole-drop partitions and observed depths.
        models (tuple[ModelRun, ...]): Frozen model inventory.
        forecasts (tuple[Forecast, ...]): Original validation-only predictions, never outer-test outcomes.

    Returns:
        tuple[ValidationCandidate, ...]: All declared position seeds, best Brier first.

    Raises:
        ValueError: If a declared model or validation parent/depth is missing, duplicated or outside its original cohort.
    """
    expected = {(parent, depth) for parent in plan.validation_ids for depth in plan.settings.checkpoints}
    candidates = []
    position = tuple(model for model in models if model.method == "position")
    if sorted(model.seed for model in position) != sorted(plan.settings.seeds):
        raise ValueError("Position selection requires every declared initialization exactly once")
    for model in position:
        rows = tuple(row for row in forecasts if row.method == "position" and row.seed == model.seed)
        if not expected or len(rows) != len(expected) or {(row.parent_id, row.depth) for row in rows} != expected:
            raise ValueError("Position selection requires exactly the original complete validation cohort and depths")
        candidates.append(
            ValidationCandidate(
                model,
                len(rows),
                math.fsum((row.probability_right - row.outcome_right) ** 2 for row in rows) / len(rows),
                sum((row.probability_right >= 0.5) == row.outcome_right for row in rows) / len(rows),
            )
        )
    return tuple(sorted(candidates, key=lambda item: (item.brier, item.model.seed)))


def promote_position(
    study: Path, destination: Path, rounds: tuple[Trajectory, ...], *, expected_sha256: str, recorded_at: str
) -> PromotionReceipt:
    """
    Atomically promote the validation-selected retained weights while retaining the previous default and all selection inputs.

    Args:
        study (Path): Owned completed stochastic study with hash-bound models and forecasts.
        destination (Path): Existing portable default artifact to replace.
        rounds (tuple[Trajectory, ...]): Original source dataset supplying every fitting and validation motion.
        expected_sha256 (str): Operator's exact expected previous-default digest, guarding concurrent replacement.
        recorded_at (str): Actual UTC action time supplied by orchestration.

    Returns:
        PromotionReceipt: Durable policy, model and evidence bindings; no fitting, collection or orders occur.

    Raises:
        ValueError: If original partitions, source motion, selected model or previous-default ownership differs.
    """
    if destination.is_symlink() or not destination.is_file() or destination.stat().st_size > MAX_MODEL_BYTES:
        raise ValueError("Promotion requires a bounded regular existing default artifact")
    plan, report = read_study(study)
    forecasts = read_record(owned_path(study, "data/validation-forecasts.json"), tuple[Forecast, ...])
    candidates = select_position(plan, report.models, forecasts)
    selected = candidates[0].model
    model_path = owned_path(study, selected.path)
    model, identities = load_model(model_path, device="cpu")
    inventory = {item.round_id: item for item in rounds}
    if (
        identities != plan.training_ids
        or not set((*plan.training_ids, *plan.validation_ids)) <= inventory.keys()
        or model.specification.kind != "position"
        or model.network.hidden_layers != (32, 16, 8, 2)
        or model.network.input_basis != "affine"
    ):
        raise ValueError("Promotion requires the original position model and complete fitting/validation inputs")
    training = tuple(inventory[key] for key in plan.training_ids)
    validation = tuple(inventory[key] for key in plan.validation_ids)
    if model.training_fingerprints != tuple(motion_fingerprint(item) for item in training):
        raise ValueError("Promotion source motion differs from the frozen fitted model")
    original = destination.read_bytes()
    if hashlib.sha256(original).hexdigest() != expected_sha256:
        raise ValueError("Packaged default changed before promotion")
    payload = json.loads(model_path.read_bytes())
    payload.update(
        test_rounds=list(plan.validation_ids),
        validation_motion_sha256=[motion_fingerprint(item) for item in validation],
        input_sha256=dataset_fingerprint((*training, *validation)),
        fixed_validation_partition=True,
        evaluation=evaluate_model(model, validation, identities),
        evaluation_scope="original synthetic validation only; earlier outer test reused; fresh live performance unmeasured",
    )
    promoted = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
    receipt = PromotionReceipt(
        1,
        "operator-requested position checkpoint; minimum all-depth validation Brier, then seed",
        recorded_at,
        plan.source_revision,
        report.plan_sha256,
        report.files["data/validation-forecasts.json"],
        expected_sha256,
        selected.sha256,
        hashlib.sha256(promoted).hexdigest(),
        candidates,
        "Synthetic admitted drops and exploratory reused outer test; no new live confirmation or betting-return evidence",
    )
    _LOGGER.info("Promoting position checkpoint seed %d after validation-only selection", selected.seed)
    # Preserve both model generations and a receipt before the guarded atomic replacement.
    publish_bytes(original, study / "data/prior-default.json")
    publish_bytes(promoted, study / "data/promoted-default.json")
    write_record(receipt, study / "data/default-promotion.json", pretty=True)
    replace_bytes(promoted, destination, expected_sha256=expected_sha256, max_bytes=MAX_MODEL_BYTES)
    _LOGGER.info("Promoted position checkpoint; previous default and selection evidence retained")
    return receipt
