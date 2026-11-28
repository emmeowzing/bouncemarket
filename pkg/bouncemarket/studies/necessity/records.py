"""
Declare pre-test choices, shared model bindings and independent-drop comparison evidence.
"""

from __future__ import annotations

import math
from typing import Literal

from attrs import field, frozen

from bouncemarket.physics.server.contact import ContactCorrection
from bouncemarket.physics.server.mesh_records import MeshConfig

__all__ = [
    "NecessitySettings",
    "ContactExample",
    "ContactLoss",
    "MethodDefinition",
    "FitEvidence",
    "SourceBinding",
    "StudySpecification",
    "CallObservation",
    "MethodMetric",
    "PairedGain",
    "NecessityReport",
]


@frozen
class NecessitySettings:
    """
    Freeze the comparison and decision rule before examining test outcomes.

    Attributes:
        times (tuple[float, ...]): Increasing fixed motion-time cutoffs, shared by every method.
        primary_seconds (float): Predeclared cutoff used for the study's primary conclusion.
        forecast_seconds (float): Equal cooperative compute allowance for each physics forecast.
        deadline_slack_seconds (float): Explicit allowance for one quantum and forecast serialization overhead.
        total_seconds (float): Overall local study budget, including fits and replay.
        call_cost (float): Hypothetical one-unit binary-contract cost; no actual quote or order is implied.
        minimum_edge (float): Required lower-bound net value before issuing a hypothetical call.
        seed (int): Stable whole-drop partition, CPU initialization and bootstrap seed.
        epochs (int): Fixed optimizer iterations for each small contact network.
        minimum_contacts (int): Minimum admitted training contacts before fitting learned controls.
        minimum_material_contacts (int): Minimum training contacts per coarse material for a split candidate.
        minimum_material_rounds (int): Minimum independent validation drops containing each material for split selection.
        minimum_test_drops (int): Minimum matched primary-cutoff drops before reporting evidence of a neural gain.
        bootstrap_samples (int): Fixed independent-drop bootstrap replicates for paired intervals.
        mesh (MeshConfig): Identical source-compatible adaptive-mesh work and horizon limits.
        contact_hidden_units (int): One through four shared ReLU units; four preserves the original seventeen-parameter fit.
        allow_material_split (bool): Whether inner validation may admit separate pin/wall networks.
    """

    times: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
    primary_seconds: float = 3.0
    forecast_seconds: float = 0.1
    deadline_slack_seconds: float = 0.005
    total_seconds: float = 300.0
    call_cost: float = 0.5
    minimum_edge: float = 0.02
    seed: int = 7
    epochs: int = 200
    minimum_contacts: int = 20
    minimum_material_contacts: int = 10
    minimum_material_rounds: int = 3
    minimum_test_drops: int = 20
    bootstrap_samples: int = 1000
    mesh: MeshConfig = field(factory=lambda: MeshConfig(initial_cells=1, max_points=256, max_cells=48, horizon=1800))
    contact_hidden_units: int = 4
    allow_material_split: bool = True

    def __attrs_post_init__(self) -> None:
        """
        Admit bounded compute and inference choices without deriving them from test labels.

        Returns:
            None: Validates the complete predeclared comparison domain.

        Raises:
            ValueError: If a time, budget, decision rule or evidence threshold is unsupported.
        """
        if (
            not 1 <= len(self.times) <= 20
            or any(not math.isfinite(value) or not 0 <= value <= 120 for value in self.times)
            or tuple(sorted(set(self.times))) != self.times
            or self.primary_seconds not in self.times
            or not math.isfinite(self.forecast_seconds)
            or not 0.001 <= self.forecast_seconds <= 2
            or not math.isfinite(self.deadline_slack_seconds)
            or not 0 <= self.deadline_slack_seconds <= 0.05
            or not math.isfinite(self.total_seconds)
            or not 1 <= self.total_seconds <= 3600
            or not math.isfinite(self.call_cost)
            or not 0 < self.call_cost < 1
            or not math.isfinite(self.minimum_edge)
            or not 0 <= self.minimum_edge < 1
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**32
            or type(self.epochs) is not int
            or not 1 <= self.epochs <= 10000
            or not 4 <= self.minimum_contacts <= 10000
            or not 2 <= self.minimum_material_contacts <= 10000
            or not 2 <= self.minimum_material_rounds <= 100
            or not 4 <= self.minimum_test_drops <= 1000
            or not 100 <= self.bootstrap_samples <= 10000
            or type(self.contact_hidden_units) is not int
            or not 1 <= self.contact_hidden_units <= 4
            or type(self.allow_material_split) is not bool
        ):
            raise ValueError("Use bounded predeclared times, compute, decision and independent-drop evidence settings")


@frozen
class ContactExample:
    """
    Retain a geometry-supported finite-frame contact observation separately from simulation truth.

    Attributes:
        round_id (str): Independent source drop.
        frame (int): Candidate contact frame, with one-frame timing uncertainty.
        material (Literal["pin", "wall"]): Coarse class used by an optional supported material split.
        collider (str): Geometric audit identity; excluded from all learned inputs.
        incoming (float): Estimated positive incoming normal speed in pixels/second.
        tangent (float): Estimated signed incoming tangent speed in pixels/second.
        restitution (float): Estimated outgoing/incoming normal-speed ratio admitted in zero through one.
        speed_rounding_radius (float | None): Fixed-normal pre/post speed sensitivity to coordinate rounding;
            None for legacy evidence.
    """

    round_id: str
    frame: int
    material: Literal["pin", "wall"]
    collider: str
    incoming: float
    tangent: float
    restitution: float
    speed_rounding_radius: float | None = None


@frozen
class ContactLoss:
    """
    Count one independent validation drop once when comparing contact residual models.

    Attributes:
        method (str): Frozen candidate name.
        round_id (str): Independent validation or test drop.
        contacts (int): Admitted local contacts within that drop.
        normal_velocity_mse (float): Mean squared outgoing-normal speed discrepancy in pixels squared per second squared.
        rounding_lower (float | None): Conditional fixed-contact measurement-box lower MSE, or None without the rounding assumption.
        rounding_upper (float | None): Corresponding upper MSE; geometry/contact-time ambiguity is separate.
    """

    method: str
    round_id: str
    contacts: int
    normal_velocity_mse: float
    rounding_lower: float | None = None
    rounding_upper: float | None = None


@frozen
class MethodDefinition:
    """
    Bind one fixed ablation without changing model size with pin count or rollout length.

    Attributes:
        key (str): Stable method key.
        label (str): Human-readable ablation label.
        correction (ContactCorrection | None): Shared contact law; None is the unchanged published physics.
        learned_parameters (int): Actual fitted scalar count, independent of pin count, trajectory count and rollout length.
        available (bool): Whether training evidence admitted this method.
        reason (str): Evidence and scope of the selected correction or its unavailability.
    """

    key: str
    label: str
    correction: ContactCorrection | None
    learned_parameters: int
    available: bool
    reason: str


@frozen
class FitEvidence:
    """
    Preserve fitting observations and material selection before any outer-test replay.

    Attributes:
        frozen_utc (str): Time when all available comparison methods were frozen.
        methods (tuple[MethodDefinition, ...]): Published, scalar-calibrated and selected neural ablations.
        validation_models (tuple[MethodDefinition, ...]): Candidate weights fitted only on training drops for inner validation.
        observations (tuple[ContactExample, ...]): Training and validation contact data; outer-test contacts are excluded.
        validation_losses (tuple[ContactLoss, ...]): Per-drop candidate residual checks used only for material selection.
        material_selection (str): Why one shared model or supported separate pin/wall models were selected.
        split_gain_interval (tuple[float, float] | None): Validation paired improvement interval, split versus shared.
    """

    frozen_utc: str
    methods: tuple[MethodDefinition, ...]
    validation_models: tuple[MethodDefinition, ...]
    observations: tuple[ContactExample, ...]
    validation_losses: tuple[ContactLoss, ...]
    material_selection: str
    split_gain_interval: tuple[float, float] | None


@frozen
class SourceBinding:
    """
    Retain a portable source identity without local paths or observer credentials.

    Attributes:
        round_id (str): Sanitized independent drop identity.
        source (Literal["live", "historical", "synthetic"]): Original acquisition category, preserved through replay.
        partition (Literal["training", "validation", "test"]): Whole-drop assignment made before extracting examples.
        motion_sha256 (str): Canonical motion-only binding used to prevent renamed-drop leakage.
        record_sha256 (str): Exact copied JSON bytes beneath this study's data/rounds directory.
    """

    round_id: str
    source: Literal["live", "historical", "synthetic"]
    partition: Literal["training", "validation", "test"]
    motion_sha256: str
    record_sha256: str


@frozen
class StudySpecification:
    """
    Bind predeclared choices to retained source and whole-drop partitions.

    Attributes:
        created_utc (str): Actual study creation time.
        settings (NecessitySettings): Choices fixed before fitting and testing.
        source_revision (str): Checkout commit at invocation; runtime digests identify any uncommitted implementation separately.
        runtime_sha256 (dict[str, str]): Exact runtime dependencies used by this study.
        runtime_versions (dict[str, str]): Actual Python, numerical-library and CPU-thread execution context.
        input_sha256 (str): Complete source-data binding, including labels.
        sources (tuple[SourceBinding, ...]): Owned raw copies and independent partition identities.
    """

    created_utc: str
    settings: NecessitySettings
    source_revision: str
    runtime_sha256: dict[str, str]
    runtime_versions: dict[str, str]
    input_sha256: str
    sources: tuple[SourceBinding, ...]


@frozen
class CallObservation:
    """
    Retain a causal fixed-time forecast and an explicitly hypothetical decision.

    Attributes:
        method (str): Pre-frozen ablation key.
        round_id (str): Independent held-out drop.
        seconds (float): Predeclared motion-time cutoff.
        frame (int | None): Last permitted frame, absent if the recorded motion ended earlier.
        modeled_open (bool): Retrospective published-rule close check, not actual server admission evidence.
        elapsed_seconds (float): Measured full forecast-call duration, including its returned summary.
        deadline_met (bool): Whether the target budget plus predeclared quantum allowance was met.
        probability_right (float | None): Midpoint of conditional solver bounds, never a mean trajectory.
        lower (float | None): Minimum conditional right probability.
        upper (float | None): Maximum conditional right probability.
        unresolved_mass (float): Remaining possible launch mass without a certified terminal side.
        simulated_starts (int): Distinct candidate paths that received native work.
        consistent_starts (int): Sampled paths consistent with the full permitted prefix.
        pick (Literal["left", "right"] | None): Positive lower-bound-value call, otherwise abstention.
        utility (float): Hypothetical one-unit payout minus declared cost; zero for abstention.
        outcome (Literal["left", "right"]): Held-out settlement used only after forecasting.
        status (str): Explicit unresolved, unavailable or inconsistent-support evidence.
    """

    method: str
    round_id: str
    seconds: float
    frame: int | None
    modeled_open: bool
    elapsed_seconds: float
    deadline_met: bool
    probability_right: float | None
    lower: float | None
    upper: float | None
    unresolved_mass: float
    simulated_starts: int
    consistent_starts: int
    pick: Literal["left", "right"] | None
    utility: float
    outcome: Literal["left", "right"]
    status: str


@frozen
class MethodMetric:
    """
    Summarize one method and cutoff without counting frames or contacts as independent drops.

    Attributes:
        method (str): Frozen ablation key.
        seconds (float): Fixed shared motion-time cutoff.
        eligible_drops (int): Recorded drops open under the retrospective source-rule check.
        forecast_drops (int): Eligible drops with consistent solver bounds and an on-time emission.
        accuracy (float | None): Midpoint categorical accuracy among usable forecasts; ties choose right.
        brier (float | None): Midpoint squared-probability error among usable forecasts.
        mean_interval_width (float | None): Mean conditional probability width among usable forecasts.
        mean_unresolved_mass (float | None): Mean unresolved launch mass among usable forecasts.
        calls (int): Hypothetical positive lower-bound-value calls.
        call_accuracy (float | None): Accuracy among issued hypothetical calls only.
        utility_per_drop (float | None): Hypothetical net utility per eligible drop, including zero for abstention.
        elapsed_p95 (float | None): Measured 95th percentile across eligible forecast calls.
        late_drops (int): Eligible forecasts missing the declared budget plus quantum allowance.
    """

    method: str
    seconds: float
    eligible_drops: int
    forecast_drops: int
    accuracy: float | None
    brier: float | None
    mean_interval_width: float | None
    mean_unresolved_mass: float | None
    calls: int
    call_accuracy: float | None
    utility_per_drop: float | None
    elapsed_p95: float | None
    late_drops: int


@frozen
class PairedGain:
    """
    Keep an exploratory paired comparison on the same independent eligible drops.

    Attributes:
        candidate (str): Method whose improvement is measured.
        reference (str): Fixed non-neural comparison method.
        seconds (float): Predeclared common cutoff.
        forecast_pairs (int): Same-drop usable forecast pairs for Brier improvement.
        decision_pairs (int): Same eligible drops for utility, retaining late or unavailable forecasts as abstentions.
        brier_improvement (float | None): Reference loss minus candidate loss; positive favors the candidate.
        brier_interval (tuple[float, float] | None): Paired independent-drop bootstrap 95% percentile interval.
        utility_improvement (float | None): Candidate utility minus reference utility per eligible drop.
        utility_interval (tuple[float, float] | None): Paired independent-drop bootstrap 95% percentile interval.
    """

    candidate: str
    reference: str
    seconds: float
    forecast_pairs: int
    decision_pairs: int
    brier_improvement: float | None
    brier_interval: tuple[float, float] | None
    utility_improvement: float | None
    utility_interval: tuple[float, float] | None


@frozen
class NecessityReport:
    """
    Preserve the complete physics-first ablation and its bounded interpretation.

    Attributes:
        specification (StudySpecification): Predeclared source and partition bindings.
        fit (FitEvidence): Frozen controls and data-supported material selection.
        observations (tuple[CallObservation, ...]): All shared cutoff decisions, including missing or late evidence.
        metrics (tuple[MethodMetric, ...]): All available-cohort metrics with coverage.
        gains (tuple[PairedGain, ...]): Same-drop improvements against both non-neural physics controls.
        test_contact_losses (tuple[ContactLoss, ...]): Retrospective held-out local residual checks, excluded from fitting.
        conclusion (str): Evidence for benefit or an explicit lack of established neural necessity.
        limits (str): Conditional physics, inferred contacts, retrospective admission and hypothetical-utility limits.
    """

    specification: StudySpecification
    fit: FitEvidence
    observations: tuple[CallObservation, ...]
    metrics: tuple[MethodMetric, ...]
    gains: tuple[PairedGain, ...]
    test_contact_losses: tuple[ContactLoss, ...]
    conclusion: str
    limits: str
