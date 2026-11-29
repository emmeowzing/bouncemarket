"""
Declare the two minimal-neural study tracks and their separately labeled uncertainty evidence.
"""

from __future__ import annotations

import math

from attrs import frozen

from bouncemarket.learning.features import FeatureSpec
from bouncemarket.studies.models.records import ProbabilityPoint
from bouncemarket.studies.models.uncertainty import TraceUncertainty
from bouncemarket.studies.necessity.records import ContactLoss, FitEvidence, StudySpecification
from bouncemarket.studies.uncertainty import SamplingInterval

__all__ = [
    "MinimalSettings",
    "ClassifierDefinition",
    "ClassificationObservation",
    "ClassificationMetric",
    "ContactMetric",
    "StandaloneTrace",
    "MinimalReport",
]


@frozen
class MinimalSettings:
    """
    Freeze tiny capacities and evaluation choices before any new validation or outer-test measurement.

    Attributes:
        times (tuple[float, ...]): Shared fixed motion-time cutoffs for standalone classification.
        primary_seconds (float): Primary pre-close classification cutoff.
        epochs (int): Fixed CPU optimizer iterations for every fit.
        seed (int): Explicit network initialization and independent-drop bootstrap seed.
        bootstrap_samples (int): Fixed percentile-bootstrap replicate count.
        quantization (float): Full coordinate-rounding step in pixels.
        allow_synthetic (bool): Explicit admission for a separate all-synthetic control, never a mixed real/synthetic cohort.
    """

    times: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
    primary_seconds: float = 3.0
    epochs: int = 200
    seed: int = 7
    bootstrap_samples: int = 1000
    quantization: float = 0.1
    allow_synthetic: bool = False

    def __attrs_post_init__(self) -> None:
        """
        Validate bounded predeclared fitting, sampling and uncertainty choices.

        Returns:
            None: Rejects unsupported evaluation settings.

        Raises:
            ValueError: If cutoffs, optimizer budget, seed or rounding assumptions are invalid.
        """
        if (
            not 1 <= len(self.times) <= 20
            or self.times != tuple(sorted(set(self.times)))
            or any(not math.isfinite(value) or not 0.05 <= value <= 120 for value in self.times)
            or self.primary_seconds not in self.times
            or type(self.epochs) is not int
            or not 1 <= self.epochs <= 1000
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**32 - 1
            or type(self.bootstrap_samples) is not int
            or not 100 <= self.bootstrap_samples <= 10000
            or not math.isfinite(self.quantization)
            or not 0 < self.quantization <= 10
            or type(self.allow_synthetic) is not bool
        ):
            raise ValueError("Use bounded predeclared cutoffs, fitting budgets, seed and coordinate-rounding assumptions")


@frozen
class ClassifierDefinition:
    """
    Bind a one-hidden-neuron standalone classifier to its portable frozen JSON artifact.

    Attributes:
        key (str): Position, velocity or acceleration feature identity.
        features (FeatureSpec): Exact causal input order and three-position derivative window.
        learned_parameters (int): Actual five, seven or nine fitted scalars.
        model_file (str): Study-relative frozen JSON model path.
        model_sha256 (str): Exact exported model bytes.
        validation_brier (float | None): Primary-cutoff inner-validation Brier, unavailable without eligible drops.
        validation_rounds (int): Independent eligible inner-validation drops.
    """

    key: str
    features: FeatureSpec
    learned_parameters: int
    model_file: str
    model_sha256: str
    validation_brier: float | None
    validation_rounds: int


@frozen
class ClassificationObservation:
    """
    Retain one fixed model's same-drop, same-time outcome classification and input-rounding sensitivity.

    Attributes:
        method (str): Frozen standalone method or non-neural development-prior control.
        round_id (str): Independent outer-test drop.
        seconds (float): Predeclared observed motion cutoff.
        frame (int): Explicit last observed frame.
        modeled_open (bool): Whether that cutoff precedes the retained published-rule close.
        probability_right (float | None): Original fixed-model probability, or None if motion ended before the cutoff.
        rounding_lower (float | None): Conditional input-rounding lower probability.
        rounding_upper (float | None): Corresponding upper probability.
        outcome_right (bool): Later published truth, never provided to model inference.
    """

    method: str
    round_id: str
    seconds: float
    frame: int
    modeled_open: bool
    probability_right: float | None
    rounding_lower: float | None
    rounding_upper: float | None
    outcome_right: bool


@frozen
class ClassificationMetric:
    """
    Score one observed-prefix forecast per independent test drop and cutoff.

    Attributes:
        method (str): Frozen standalone method key.
        learned_parameters (int): Actual parameter count; one for the development-prior control.
        seconds (float): Shared evaluation cutoff.
        eligible_rounds (int): Independent pre-close drops with retained observations.
        accuracy (float | None): Classification fraction, or None without evidence.
        brier (float | None): Mean probability error, or None without evidence.
        accuracy_interval (SamplingInterval): Exact binomial 95 percent interval.
        brier_interval (SamplingInterval): Independent-drop percentile-bootstrap 95 percent interval.
        rounding_accuracy_lower (float | None): Mean worst-case accuracy over the fixed input boxes.
        rounding_accuracy_upper (float | None): Mean best-case accuracy over those boxes.
        rounding_brier_lower (float | None): Mean minimum Brier over the fixed input boxes.
        rounding_brier_upper (float | None): Mean maximum Brier over those boxes.
    """

    method: str
    learned_parameters: int
    seconds: float
    eligible_rounds: int
    accuracy: float | None
    brier: float | None
    accuracy_interval: SamplingInterval
    brier_interval: SamplingInterval
    rounding_accuracy_lower: float | None
    rounding_accuracy_upper: float | None
    rounding_brier_lower: float | None
    rounding_brier_upper: float | None


@frozen
class ContactMetric:
    """
    Summarize local contact prediction separately from full-trajectory classification or trading value.

    Attributes:
        method (str): Published, one-scalar or five-parameter shared contact correction.
        learned_parameters (int): Actual zero, one or five fitted scalars.
        rounds (int): Independent outer-test drops with admitted contacts.
        contacts (int): Admitted finite-frame contact count, not the resampling sample size.
        normal_velocity_mse (float | None): Equal-drop mean outgoing-normal velocity error.
        interval (SamplingInterval): Independent-drop 95 percent percentile-bootstrap interval.
        rounding_lower (float | None): Mean conditional fixed-contact rounding lower MSE.
        rounding_upper (float | None): Corresponding upper MSE.
    """

    method: str
    learned_parameters: int
    rounds: int
    contacts: int
    normal_velocity_mse: float | None
    interval: SamplingInterval
    rounding_lower: float | None
    rounding_upper: float | None


@frozen
class StandaloneTrace:
    """
    Retain a preselected outer-test example for deterministic probability-band restyling.

    Attributes:
        round_id (str): Independent outer-test example selected by stable source order.
        outcome (str): Later published result.
        points (tuple[ProbabilityPoint, ...]): Causal probabilities from the frozen minimal position classifier.
        uncertainty (TraceUncertainty): Separately labeled rounding sensitivity and held-out calibration-frequency intervals.
    """

    round_id: str
    outcome: str
    points: tuple[ProbabilityPoint, ...]
    uncertainty: TraceUncertainty


@frozen
class MinimalReport:
    """
    Retain a source-bound exploratory comparison with two intentionally separate neural roles.

    Attributes:
        settings (MinimalSettings): Choices frozen before this follow-up's new fits.
        prior_specification (StudySpecification): Original retained whole-drop partitions and source bindings.
        prior_report_sha256 (str): Exact prior necessity report identifying this exploratory follow-up.
        source_revision (str): Checkout HEAD at invocation; runtime digests identify any separate uncommitted implementation.
        runtime_sha256 (dict[str, str]): Exact source bundle used by fitting, measurements and renderers.
        runtime_versions (dict[str, str]): Actual Python/numerical versions and CPU-thread count.
        created_utc (str): Actual study creation time supplied at orchestration.
        frozen_utc (str): Time all final standalone and contact models were frozen before outer-test evaluation.
        classifiers (tuple[ClassifierDefinition, ...]): Five/seven/nine-parameter standalone controls.
        validation_preferred (str): Lowest primary validation Brier, with parameter count as the declared tie-breaker.
        development_prior (float): Right-outcome fraction fitted only on original training/validation drops.
        contact_fit (FitEvidence): Separate five-parameter shared correction with no material split or trajectory-classifier inputs.
        observations (tuple[ClassificationObservation, ...]): Complete outer-test cutoff inventory, including closed/missing cutoffs.
        classification_metrics (tuple[ClassificationMetric, ...]): Independent-drop standalone score estimates and both uncertainty sources.
        contact_losses (tuple[ContactLoss, ...]): Separate per-drop local-contact residual evidence.
        contact_metrics (tuple[ContactMetric, ...]): Local residual estimates and separately labeled sensitivity/statistical intervals.
        standalone_traces (tuple[StandaloneTrace, ...]): Preselected example probabilities and both retained uncertainty sources.
        conclusion (str): Observed results and interpretation limits, without changing the packaged default.
    """

    settings: MinimalSettings
    prior_specification: StudySpecification
    prior_report_sha256: str
    source_revision: str
    runtime_sha256: dict[str, str]
    runtime_versions: dict[str, str]
    created_utc: str
    frozen_utc: str
    classifiers: tuple[ClassifierDefinition, ...]
    validation_preferred: str
    development_prior: float
    contact_fit: FitEvidence
    observations: tuple[ClassificationObservation, ...]
    classification_metrics: tuple[ClassificationMetric, ...]
    contact_losses: tuple[ContactLoss, ...]
    contact_metrics: tuple[ContactMetric, ...]
    standalone_traces: tuple[StandaloneTrace, ...]
    conclusion: str
