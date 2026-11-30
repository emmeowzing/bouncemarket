"""
Load bounded tensor-free hybrid artifacts and share one memoized native forecast between observers and order decisions.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cattrs
from attrs import define, field, frozen

from bouncemarket.physics.server.contact import ContactCorrection
from bouncemarket.physics.server.hypotheses import HypothesisSettings, SequentialHypotheses
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.trajectories.records import Trajectory

__all__ = ["HybridArtifact", "HybridPredictor", "is_hybrid_artifact", "read_hybrid_artifact", "hybrid_method"]

_MAX_BYTES = 4 * 1024**2


@frozen
class HybridArtifact:
    """
    Bind a portable frozen contact law to its actual inference prior, calibration and development exclusions.

    Attributes:
        kind (Literal["hybrid-contact-v1"]): Explicit format discriminator, never executable tensor serialization.
        method (str): Selected training/validation method identity.
        correction (ContactCorrection | None): Frozen passive contact law, absent for unchanged published restitution.
        hypotheses (HypothesisSettings): Explicit finite state-prior, observation and integration assumptions.
        forecast_seconds (float): Full cooperative call allowance, in seconds.
        calibration_scale (float): Independently selected shrinkage toward one-half, fixed before test or live forecasts.
        development_ids (tuple[str, ...]): All training, selection and calibration drops excluded from fresh evaluation.
        development_fingerprints (tuple[str, ...]): Matching canonical motion identities for renamed-source exclusion.
        fingerprint_contract (str): Exact motion-fingerprint contract version.
        source_revision (str): Frozen implementation revision.
        confirmation (str): Actual fresh-confirmation status; retained-data selection alone does not qualify a new default.
        support_pseudocount (float): Neutral regularization strength for a small surviving quadrature, not physical probability mass.
    """

    kind: Literal["hybrid-contact-v1"]
    method: str
    correction: ContactCorrection | None
    hypotheses: HypothesisSettings
    forecast_seconds: float
    calibration_scale: float
    development_ids: tuple[str, ...]
    development_fingerprints: tuple[str, ...]
    fingerprint_contract: str
    source_revision: str
    confirmation: str = "Fresh independent confirmation pending; exploratory retained-data selection"
    support_pseudocount: float = 0.0

    def __attrs_post_init__(self) -> None:
        """
        Reject malformed operational budgets, calibration or exclusion ownership before constructing a live predictor.

        Returns:
            None: Validates bounded finite inference settings and exact development exclusion pairs.

        Raises:
            ValueError: If artifact shape, scalar ranges or provenance fields are inconsistent.
        """
        if (
            self.kind != "hybrid-contact-v1"
            or not self.method
            or len(self.method) > 60
            or not math.isfinite(self.forecast_seconds)
            or not 0.001 <= self.forecast_seconds <= 2
            or not math.isfinite(self.calibration_scale)
            or not 0 <= self.calibration_scale <= 1
            or len(self.development_ids) != len(self.development_fingerprints)
            or len(set(self.development_ids)) != len(self.development_ids)
            or len(set(self.development_fingerprints)) != len(self.development_fingerprints)
            or len(self.development_ids) > 10000
            or any(
                len(value) != 64 or any(character not in "0123456789abcdef" for character in value)
                for value in self.development_fingerprints
            )
            or not self.fingerprint_contract
            or len(self.source_revision) != 40
            or any(character not in "0123456789abcdef" for character in self.source_revision)
            or not self.confirmation
            or len(self.confirmation) > 240
            or not math.isfinite(self.support_pseudocount)
            or not 0 <= self.support_pseudocount <= 1024
        ):
            raise ValueError("Hybrid artifacts require bounded inference, calibration and exact development/source bindings")


def _read(path: Path) -> bytes:
    """
    Read one regular bounded artifact without following a symbolic link.

    Args:
        path (Path): Existing portable model file.

    Returns:
        bytes: Exact retained artifact content.

    Raises:
        ValueError: If the artifact is not a regular bounded file.
    """
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_BYTES:
        raise ValueError("Portable forecast artifacts must be regular files no larger than four MiB")
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("Portable forecast artifact exceeds four MiB")
    return data


def is_hybrid_artifact(path: Path) -> bool:
    """
    Inspect an explicit format discriminator without loading tensors, simulating or contacting a service.

    Args:
        path (Path): Existing bounded portable JSON model.

    Returns:
        bool: True only for the supported native-contact format discriminator.

    Raises:
        ValueError: If the selected file is invalid JSON or outside the file-size contract.
    """
    try:
        value = json.loads(_read(path))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("Malformed portable forecast JSON") from error
    return isinstance(value, dict) and value.get("kind") == "hybrid-contact-v1"


def read_hybrid_artifact(path: Path) -> HybridArtifact:
    """
    Restore strict finite weights and inference choices without executing untrusted model code.

    Args:
        path (Path): Existing native-contact JSON artifact.

    Returns:
        HybridArtifact: Validated immutable native contact law and development bindings.

    Raises:
        ValueError: If JSON, scalar types, architecture or operational settings are invalid.
    """
    try:
        return record_converter().structure(json.loads(_read(path)), HybridArtifact)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed hybrid forecast artifact") from error


@define
class HybridPredictor:
    """
    Own one sequential native-state filter per round and memoize each issued forecast for all consumers.

    Attributes:
        artifact (HybridArtifact): Fixed pre-session contact law, calibration and explicit inference assumptions.
        clock (Callable[[], float]): Monotonic orchestration clock.
        filters (dict[str, SequentialHypotheses]): Round-owned independent state hypotheses.
        issued (dict[tuple[str, int], ForecastValue]): Shared immutable issued forecasts; no duplicate compute or probability revision.
    """

    artifact: HybridArtifact
    clock: Callable[[], float] = field(default=time.perf_counter, repr=False)
    filters: dict[str, SequentialHypotheses] = field(factory=dict, repr=False)
    issued: dict[tuple[str, int], ForecastValue] = field(factory=dict, repr=False)

    def release(self, round_id: str) -> None:
        """
        Release settled or abandoned round state without affecting previously committed audit records.

        Args:
            round_id (str): Round identity whose lifecycle has ended.

        Returns:
            None: Idempotently removes only that round's inference state and memoized values.
        """
        self.filters.pop(round_id, None)
        for key in tuple(self.issued):
            if key[0] == round_id:
                del self.issued[key]

    def __call__(self, trajectory: Trajectory, frame: int) -> ForecastValue:
        """
        Issue one causal finite-hypothesis forecast and abstain on unsupported or late results.

        Args:
            trajectory (Trajectory): Current public snapshot; settlement and future buffered positions remain unused.
            frame (int): Last permitted measured frame, monotonically increasing within a round.

        Returns:
            ForecastValue: Calibrated midpoint and conditional operational bounds with raw native hypothesis diagnostics.

        Raises:
            ValueError: If a previously issued frame is presented with changed causal observations or source ownership.
        """
        if trajectory.round_id not in self.filters:
            if len(self.filters) >= 8:
                raise ValueError("Release completed hybrid rounds before admitting more than eight concurrent drops")
            self.filters[trajectory.round_id] = SequentialHypotheses(trajectory.board, self.artifact.hypotheses, self.artifact.correction)
        forecast = self.filters[trajectory.round_id].update(
            trajectory, frame, budget_seconds=self.artifact.forecast_seconds, clock=self.clock
        )
        key = (trajectory.round_id, frame)
        if key in self.issued:
            return self.issued[key]
        scale = self.artifact.calibration_scale
        probability = forecast.probability_right
        reason = ""
        if probability is None:
            reason = "No retained native state hypothesis supports the observed prefix"
        elif not forecast.deadline_met:
            probability = None
            reason = "Native forecast exceeded the fixed compute allowance; abstaining"
        else:
            # A small surviving finite quadrature does not establish a precise probability. This explicit calibration heuristic
            # shrinks its point estimate without describing deterministic state samples as independent posterior observations.
            support_scale = (
                forecast.compatible / (forecast.compatible + self.artifact.support_pseudocount)
                if self.artifact.support_pseudocount
                else 1.0
            )
            probability = 0.5 + scale * support_scale * (probability - 0.5)
        # Calibration can move the issued midpoint; it cannot erase unfinished physical support or create a narrow betting guarantee.
        lower = min(forecast.lower, probability) if forecast.lower is not None and probability is not None else forecast.lower
        upper = max(forecast.upper, probability) if forecast.upper is not None and probability is not None else forecast.upper
        result = ForecastValue(probability, reason, hypotheses=forecast, lower=lower, upper=upper)
        if len(self.issued) >= 100000:
            raise ValueError("Release hybrid round caches before the issued-forecast bound is exhausted")
        self.issued[key] = result
        return result


def hybrid_method(path: Path, *, key: str) -> ForecastMethod:
    """
    Bind a tensor-free hybrid artifact to shared live recording and explicitly bounded order workflows.

    Args:
        path (Path): Previously frozen native-contact JSON artifact.
        key (str): Safe unique live method identity.

    Returns:
        ForecastMethod: One shared memoized predictor with exact development exclusions and explicit retirement.
    """
    artifact = read_hybrid_artifact(path)
    predictor = HybridPredictor(artifact)
    return ForecastMethod(
        key,
        predictor,
        artifact.development_ids,
        artifact.development_fingerprints,
        artifact.fingerprint_contract,
        hashlib.sha256(_read(path)).hexdigest(),
        "Native 240 Hz contact law with separate finite state hypotheses, causal prefix pruning and explicit unfinished mass; "
        + artifact.confirmation,
        release_round=predictor.release,
    )
