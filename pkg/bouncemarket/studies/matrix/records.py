"""
Declare bounded, replayable settings and evidence for the architecture matrix.
"""

from __future__ import annotations

import math
from typing import Literal

from attrs import frozen

from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.network import NetworkSpec
from bouncemarket.studies.live.boundary import BoundaryStrategy

__all__ = [
    "MatrixSettings",
    "MatrixManifest",
    "MethodBinding",
    "FrozenMatrix",
    "ForecastBatch",
    "DropPrediction",
    "MethodScore",
    "MatrixReport",
    "ProgressObservation",
]


@frozen
class ProgressObservation:
    """
    Retain one bounded non-sensitive lifecycle counter.

    Attributes:
        phase (str): Operational phase, without user payloads or credentials.
        completed (int): Confirmed completed independent units.
        target (int): Predeclared target for that phase.
        observed_utc (str): Actual UTC observation time.
    """

    phase: str
    completed: int
    target: int
    observed_utc: str

    def __attrs_post_init__(self) -> None:
        """
        Reject unbounded phase labels and contradictory counters.

        Returns:
            None: Validates the stored progress record.

        Raises:
            ValueError: If the label or independent-unit counter is outside its domain.
        """
        if not self.phase or len(self.phase) > 64 or not 0 <= self.completed <= self.target or self.target < 1:
            raise ValueError("Matrix progress requires a bounded phase and a consistent nonnegative counter")


@frozen
class MatrixSettings:
    """
    Fix the complete experimental budget before acquiring test labels.

    Attributes:
        training_rounds (int): Independent real drops fitted by every learned method.
        test_rounds (int): Later independent real drops requested for the shared live test.
        depths (tuple[int, ...]): Distinct hidden-layer counts, including the one-layer reference.
        width (int): Equal hidden width in this controlled depth comparison.
        seeds (tuple[int, ...]): Distinct initialization replicates; they share the same test drops.
        epochs (int): Fixed optimization iterations per neural variant.
        activation (Literal["tanh", "relu", "gelu"]): Common hidden activation.
        optimizer (Literal["adam", "sgd"]): Common optimizer.
        learning_rate (float): Common finite positive optimizer step.
        prediction_stride (int): Minimum announced-frame spacing between live batches.
        connection_seconds (float): Maximum duration of one resumable stream connection.
        total_seconds (float): Overall run budget, including collection, fitting and testing.
        dataset_byte_budget (int): Maximum raw bytes admitted per collected cohort.
    """

    training_rounds: int = 1000
    test_rounds: int = 100
    depths: tuple[int, ...] = tuple(range(1, 11))
    width: int = 32
    seeds: tuple[int, ...] = (7, 19, 43)
    epochs: int = 200
    activation: Literal["tanh", "relu", "gelu"] = "tanh"
    optimizer: Literal["adam", "sgd"] = "adam"
    learning_rate: float = 0.02
    prediction_stride: int = 60
    connection_seconds: float = 3600.0
    total_seconds: float = 43200.0
    dataset_byte_budget: int = 256 * 1024 * 1024

    def __attrs_post_init__(self) -> None:
        """
        Reject unsupported dimensions, duplicate replicates and unbounded work before collection.

        Returns:
            None: Validates the predeclared matrix and its worst-case model size.

        Raises:
            ValueError: If settings exceed supported domains or the safe JSON model budget.
        """
        if (
            not 4 <= self.training_rounds <= 10000
            or not 1 <= self.test_rounds <= 1000
            or not self.depths
            or len(set(self.depths)) != len(self.depths)
            or any(type(depth) is not int or not 1 <= depth <= 10 for depth in self.depths)
            or not self.seeds
            or len(self.seeds) > 5
            or len(set(self.seeds)) != len(self.seeds)
            or any(type(seed) is not int or not 0 <= seed <= 2**32 - 2 for seed in self.seeds)
            or not 1 <= self.epochs <= 1000
            or not 1 <= self.prediction_stride <= 3600
            or not math.isfinite(self.connection_seconds)
            or not 1 <= self.connection_seconds <= 3600
            or not math.isfinite(self.total_seconds)
            or not 1 <= self.total_seconds <= 86400
            or not 1 <= self.dataset_byte_budget <= 4 * 1024**3
        ):
            raise ValueError("Use distinct bounded depths/seeds, positive cohort targets and finite collection budgets")
        for depth in self.depths:
            network = NetworkSpec((self.width,) * depth, self.activation, self.optimizer, self.learning_rate)
            widths = (6, *network.hidden_layers, 1)
            if sum(left * right + right for left, right in zip(widths, widths[1:], strict=False)) > 32000:
                raise ValueError("Matrix architecture exceeds the 32000-parameter JSON model budget")


@frozen
class MatrixManifest:
    """
    Bind one owned campaign to its source and predeclared inputs without credentials.

    Attributes:
        version (int): Matrix evidence format version.
        created_utc (str): Actual campaign creation time.
        source_revision (str): Source commit selected before collection.
        source_sha256 (str): Digest of the installed Python and packaged JSON inputs actually used.
        base_url (str): Explicit public game origin; never a player credential.
        training_directory (str): Study-relative raw training directory beneath its acquisition date.
        settings (MatrixSettings): Frozen model and acquisition choices.
    """

    version: int
    created_utc: str
    source_revision: str
    source_sha256: str
    base_url: str
    training_directory: str
    settings: MatrixSettings


@frozen
class MethodBinding:
    """
    Identify one pre-test model artifact or explicitly unfitted reference.

    Attributes:
        key (str): Unique safe forecast-method label.
        category (Literal["neural", "physics", "server", "neutral", "boundary"]): Method family.
        model (str): Study-relative artifact, or empty for an unfitted reference.
        source_sha256 (str): Exact artifact or implementation binding.
        features (FeatureSpec | None): Neural input contract, otherwise None.
        network (NetworkSpec | None): Neural hidden widths and optimizer, otherwise None.
        seed (int | None): Neural initialization replicate, otherwise None.
        layer_widths (tuple[int, ...]): Full neural input/hidden/output shape; empty for other methods.
        parameter_count (int): Neural trainable scalar count, otherwise zero.
        strategy (BoundaryStrategy | None): Frozen boundary-control settings, absent for other families.
    """

    key: str
    category: Literal["neural", "physics", "server", "neutral", "boundary"]
    model: str
    source_sha256: str
    features: FeatureSpec | None = None
    network: NetworkSpec | None = None
    seed: int | None = None
    layer_widths: tuple[int, ...] = ()
    parameter_count: int = 0
    strategy: BoundaryStrategy | None = None


@frozen
class FrozenMatrix:
    """
    Seal all fitted methods before beginning the independent live cohort.

    Attributes:
        frozen_utc (str): Actual time every selected model was ready before live collection.
        training_sha256 (str): Canonical digest of the exact full training cohort.
        training_ids (tuple[str, ...]): Every fitted independent round, shared by learned methods.
        training_motion (tuple[str, ...]): Canonical numeric motion hashes for leakage exclusion.
        test_directory (str): Study-relative raw test directory with its acquisition date.
        methods (tuple[MethodBinding, ...]): Complete predeclared method matrix and references.
    """

    frozen_utc: str
    training_sha256: str
    training_ids: tuple[str, ...]
    training_motion: tuple[str, ...]
    test_directory: str
    methods: tuple[MethodBinding, ...]


@frozen
class ForecastBatch:
    """
    Mark a completed common-cutoff forecast batch before its later settlement.

    Attributes:
        round_id (str): Current independent collector identity.
        frame (int): Announced frame admitted to every method.
        observed_betting_open (bool): Explicit server admission flag required for this batch.
        committed_utc (str): Actual time the complete batch was committed.
        batch_seconds (float): Measured synchronous computation time.
        probabilities (dict[str, float | None]): Every method's probability or explicit abstention.
    """

    round_id: str
    frame: int
    observed_betting_open: bool
    committed_utc: str
    batch_seconds: float
    probabilities: dict[str, float | None]

    def __attrs_post_init__(self) -> None:
        """
        Reject malformed or nonfinite common-cutoff evidence before scoring.

        Returns:
            None: Validates the complete forecast batch.

        Raises:
            ValueError: If the cutoff, duration or probability domain is invalid.
        """
        if (
            not self.round_id
            or self.observed_betting_open is not True
            or type(self.frame) is not int
            or self.frame < 2
            or not math.isfinite(self.batch_seconds)
            or self.batch_seconds < 0
            or not self.probabilities
            or any(value is not None and (not math.isfinite(value) or not 0 <= value <= 1) for value in self.probabilities.values())
        ):
            raise ValueError("Use complete finite matrix probabilities at a valid announced cutoff")


@frozen
class DropPrediction:
    """
    Retain the final common observed-open decision boundary for one settled test drop.

    Attributes:
        round_id (str): Independent accepted test identity.
        frame (int | None): Common announced cutoff, or None if no open-market batch was available.
        outcome (Literal["left", "right"]): Later settled truth.
        probabilities (dict[str, float | None]): Each method's issued probability or explicit abstention.
    """

    round_id: str
    frame: int | None
    outcome: Literal["left", "right"]
    probabilities: dict[str, float | None]

    def __attrs_post_init__(self) -> None:
        """
        Preserve missing decisions explicitly and reject invalid finite-probability evidence.

        Returns:
            None: Validates this independent-drop decision record.

        Raises:
            ValueError: If the outcome, cutoff or probabilities are malformed.
        """
        if (
            not self.round_id
            or self.outcome not in {"left", "right"}
            or self.frame is not None
            and (type(self.frame) is not int or self.frame < 2)
            or not self.probabilities
            or any(value is not None and (not math.isfinite(value) or not 0 <= value <= 1) for value in self.probabilities.values())
            or self.frame is None
            and any(value is not None for value in self.probabilities.values())
        ):
            raise ValueError("Use a valid independent-drop cutoff, settled side and finite probabilities or explicit missing evidence")


@frozen
class MethodScore:
    """
    Score one method with independent drops rather than correlated prefix rows.

    Attributes:
        key (str): Frozen method label.
        scored_rounds (int): Test drops with an available probability at the common cutoff.
        total_rounds (int): Independent accepted test drops, including missing forecasts.
        accuracy (float | None): Correct side fraction, or None without predictions.
        accuracy_interval (tuple[float, float] | None): Wilson 95% binomial interval for this replicate's drops.
        brier_score (float | None): Mean squared probability error on the scored drops.
        coverage (float): Scored fraction of all accepted test drops.
    """

    key: str
    scored_rounds: int
    total_rounds: int
    accuracy: float | None
    accuracy_interval: tuple[float, float] | None
    brier_score: float | None
    coverage: float

    def __attrs_post_init__(self) -> None:
        """
        Keep empty scores unavailable and enforce independent-drop coverage bounds.

        Returns:
            None: Validates metric domains and sample counts.

        Raises:
            ValueError: If count, interval or score semantics contradict one another.
        """
        if (
            not 0 <= self.scored_rounds <= self.total_rounds
            or (self.accuracy is None) != (self.scored_rounds == 0)
            or (self.brier_score is None) != (self.scored_rounds == 0)
            or (self.accuracy_interval is None) != (self.scored_rounds == 0)
            or any(value is not None and (not math.isfinite(value) or not 0 <= value <= 1) for value in (self.accuracy, self.brier_score))
            or not math.isfinite(self.coverage)
            or not math.isclose(self.coverage, self.scored_rounds / self.total_rounds if self.total_rounds else 0)
            or self.accuracy_interval is not None
            and not 0 <= self.accuracy_interval[0] <= self.accuracy_interval[1] <= 1
        ):
            raise ValueError("Matrix scores require consistent finite metrics, intervals and independent-drop coverage")


@frozen
class MatrixReport:
    """
    Retain replayable common-cutoff scores and their exact data/model boundaries.

    Attributes:
        manifest (MatrixManifest): Frozen acquisition and learning choices.
        frozen (FrozenMatrix): Exact methods sealed before the live test.
        completed_utc (str): Actual scoring time.
        test_sha256 (str): Canonical digest of the accepted independent test cohort.
        decisions (tuple[DropPrediction, ...]): One common observed-open boundary per scored test drop.
        scores (tuple[MethodScore, ...]): Complete matrix, preserving unavailable metrics.
        common_round_ids (tuple[str, ...]): Drops available to every method, including abstaining references.
        matched_scores (tuple[MethodScore, ...]): Same-drop comparison restricted to that common cohort.
        scope (str): Interpretation and selection limits of the experiment.
    """

    manifest: MatrixManifest
    frozen: FrozenMatrix
    completed_utc: str
    test_sha256: str
    decisions: tuple[DropPrediction, ...]
    scores: tuple[MethodScore, ...]
    common_round_ids: tuple[str, ...]
    matched_scores: tuple[MethodScore, ...]
    scope: str

    def __attrs_post_init__(self) -> None:
        """
        Require complete method coverage and a consistent accepted-drop denominator.

        Returns:
            None: Rejects partial or contradictory table bindings.

        Raises:
            ValueError: If the model, cohort or matched-table inventories differ.
        """
        keys = tuple(method.key for method in self.frozen.methods)
        common = tuple(item.round_id for item in self.decisions if all(value is not None for value in item.probabilities.values()))
        if (
            len(set(keys)) != len(keys)
            or tuple(score.key for score in self.scores) != keys
            or tuple(score.key for score in self.matched_scores) != keys
            or len(self.frozen.training_ids) != self.manifest.settings.training_rounds
            or len(self.decisions) != self.manifest.settings.test_rounds
            or len({item.round_id for item in self.decisions}) != len(self.decisions)
            or any(set(item.probabilities) != set(keys) for item in self.decisions)
            or any(score.total_rounds != len(self.decisions) for score in self.scores)
            or common != self.common_round_ids
            or any(score.total_rounds != len(common) for score in self.matched_scores)
        ):
            raise ValueError("Matrix report must retain every method on its exact independent and matched cohorts")
