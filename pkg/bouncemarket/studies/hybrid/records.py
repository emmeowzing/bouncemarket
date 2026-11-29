"""
Declare an exploratory hybrid depth study with independent-drop selection, calibration and test ownership.
"""

from __future__ import annotations

import math
import re
from typing import Literal

from attrs import field, frozen

from bouncemarket.physics.server.contact import ContactCorrection
from bouncemarket.physics.server.hypotheses import HypothesisSettings

__all__ = [
    "ILLUSTRATION_TIMES",
    "HybridSettings",
    "HybridMethod",
    "HybridObservation",
    "HybridMetric",
    "HybridContinuation",
    "HybridReport",
    "RefinementSettings",
    "RefinementCutoff",
    "RefinementDecision",
    "RefinementReport",
]

ILLUSTRATION_TIMES = tuple(index / 10 for index in range(5, 101))


@frozen
class HybridSettings:
    """
    Freeze capacity, optimizer and outcome-based comparison choices before testing.

    Attributes:
        depths (tuple[int, ...]): Requested hidden-layer counts, in increasing order.
        width (int): Common hidden width in the fixed-width track.
        matched_parameters (int): Exact common scalar count in the separate matched-capacity track.
        seeds (tuple[int, ...]): CPU initialization replicates; these do not add independent outcome observations.
        epochs (int): Common full-batch Adam iterations.
        times (tuple[float, ...]): Up to 120 causal comparison/illustration cutoffs; the main comparison defaults to four.
        primary_seconds (float): Predeclared architecture-selection and paired-test cutoff.
        forecast_seconds (float): Equal maximum full forecast-call allowance for all methods.
        calibration_drops (int): Last sorted original validation drops reserved exclusively for probability calibration.
        bootstrap_samples (int): Independent-drop paired bootstrap replicates.
        hypotheses (HypothesisSettings): Common native state hypotheses and observational-history assumptions.
        fit_hypotheses (int): Maximum best reconstructing timing/state alternatives per training window.
        total_seconds (float): Overall bounded local run allowance, including measurement, fitting and replay.
    """

    depths: tuple[int, ...] = tuple(range(1, 11))
    width: int = 32
    matched_parameters: int = 125
    seeds: tuple[int, ...] = (7, 19, 43)
    epochs: int = 200
    times: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
    primary_seconds: float = 3.0
    forecast_seconds: float = 0.1
    calibration_drops: int = 5
    bootstrap_samples: int = 1000
    hypotheses: HypothesisSettings = field(factory=HypothesisSettings)
    fit_hypotheses: int = 8
    total_seconds: float = 3600.0

    def __attrs_post_init__(self) -> None:
        """
        Reject ambiguous sweeps, unsupported capacities and unbounded replay choices.

        Returns:
            None: Validates a reproducible finite study domain.

        Raises:
            ValueError: If a model, partition, cutoff or work setting is invalid.
        """
        if (
            not self.depths
            or tuple(sorted(set(self.depths))) != self.depths
            or any(type(value) is not int or not 1 <= value <= 10 for value in self.depths)
            or type(self.width) is not int
            or not 1 <= self.width <= 64
            or type(self.matched_parameters) is not int
            or not 5 <= self.matched_parameters <= 10000
            or not 1 <= len(self.seeds) <= 5
            or len(set(self.seeds)) != len(self.seeds)
            or any(type(value) is not int or not 0 <= value < 2**32 for value in self.seeds)
            or type(self.epochs) is not int
            or not 1 <= self.epochs <= 10000
            or not 1 <= len(self.times) <= 120
            or tuple(sorted(set(self.times))) != self.times
            or any(not math.isfinite(value) or not 0.05 <= value <= 120 for value in self.times)
            or self.primary_seconds not in self.times
            or not math.isfinite(self.forecast_seconds)
            or not 0.001 <= self.forecast_seconds <= 2
            or not 2 <= self.calibration_drops <= 100
            or not 100 <= self.bootstrap_samples <= 10000
            or not 1 <= self.fit_hypotheses <= 64
            or not math.isfinite(self.total_seconds)
            or not 1 <= self.total_seconds <= 7200
        ):
            raise ValueError("Use bounded, unique architectures/seeds, independent calibration drops and fixed causal forecast choices")


@frozen
class HybridMethod:
    """
    Bind one training-only contact law to its actual architecture and fitting objective.

    Attributes:
        key (str): Stable portable method identity.
        track (str): Fixed-width, matched-capacity or named non-neural/raw-proxy control.
        hidden_layers (tuple[int, ...]): Exact hidden shape, empty for non-neural controls.
        seed (int | None): Explicit CPU initialization seed, absent for deterministic controls.
        correction (ContactCorrection | None): Frozen bounded contact law; absent for unchanged physics and direct NN.
        parameters (int): Actual fitted scalar count, independent of pin count and simulated branches.
        objective (str): Native position-box loss or the explicitly retained legacy velocity proxy.
        training_loss (float | None): Mean independent-drop native position-box loss, in squared pixels.
    """

    key: str
    track: str
    hidden_layers: tuple[int, ...]
    seed: int | None
    correction: ContactCorrection | None
    parameters: int
    objective: str
    training_loss: float | None = None

    def __attrs_post_init__(self) -> None:
        """
        Validate portable method identity and the actual contact-network capacity.

        Returns:
            None: Rejects contradictory shapes, scalar counts and nonfinite local losses.

        Raises:
            ValueError: If a method's identity or model contract is inconsistent.
        """
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,59}", self.key)
            or not 0 <= self.parameters <= 1000000
            or any(type(width) is not int or not 1 <= width <= 64 for width in self.hidden_layers)
            or len(self.hidden_layers) > 10
            or self.correction is not None
            and (
                self.parameters != self.correction.parameter_count
                or self.correction.kind == "shared"
                and self.hidden_layers != self.correction.weights[0].hidden_layers
            )
            or self.training_loss is not None
            and (not math.isfinite(self.training_loss) or self.training_loss < 0)
        ):
            raise ValueError("Hybrid methods require valid portable identities, matching capacities and finite local losses")


@frozen
class HybridObservation:
    """
    Preserve one causal forecast, its availability and its later independent-drop outcome.

    Attributes:
        phase (str): Selection, calibration, test or an explicitly named sensitivity/illustration.
        method (str): Frozen method identity, with calibrated output identified separately.
        round_id (str): Independent retained source drop.
        seconds (float): Actual causal motion cutoff.
        modeled_open (bool): Retrospective source-rule close check, never actual quote/admission evidence.
        probability_right (float | None): Issued midpoint or calibrated probability; absent for unsupported/late evidence.
        lower (float | None): Finite-support conditional lower right share, absent for direct neural probabilities.
        upper (float | None): Corresponding upper share, distinct from calibration/sampling intervals.
        unresolved_mass (float): Unfinished finite-hypothesis share.
        elapsed_seconds (float): Measured full call duration.
        deadline_met (bool): Whether the shared cap and one quantum allowance were met.
        compatible (int): Non-rejected finite native hypotheses.
        anchor_frame (int | None): Earliest native continuation frame, showing actual history scope.
        outcome_right (bool): Later retained settlement, excluded from the predictor inputs.
        status (str): Explicit support, unavailable or lateness evidence.
    """

    phase: str
    method: str
    round_id: str
    seconds: float
    modeled_open: bool
    probability_right: float | None
    lower: float | None
    upper: float | None
    unresolved_mass: float
    elapsed_seconds: float
    deadline_met: bool
    compatible: int
    anchor_frame: int | None
    outcome_right: bool
    status: str

    def __attrs_post_init__(self) -> None:
        """
        Keep causal forecast, finite-support range and availability evidence numerically consistent.

        Returns:
            None: Validates one independent-drop forecast without inferring physical truth from support.

        Raises:
            ValueError: If a probability, timing, source identity or availability field is invalid.
        """
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,59}", self.phase)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,59}", self.method)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", self.round_id)
            or not math.isfinite(self.seconds)
            or not 0 <= self.seconds <= 120
            or not math.isfinite(self.elapsed_seconds)
            or self.elapsed_seconds < 0
            or not math.isfinite(self.unresolved_mass)
            or not 0 <= self.unresolved_mass <= 1
            or not 0 <= self.compatible <= 65536
            or self.probability_right is not None
            and (
                not math.isfinite(self.probability_right)
                or not 0 <= self.probability_right <= 1
                or not self.modeled_open
                or not self.deadline_met
            )
            or (self.lower is None) != (self.upper is None)
            or self.lower is not None
            and self.upper is not None
            and (
                not math.isfinite(self.lower)
                or not math.isfinite(self.upper)
                or not 0 <= self.lower <= self.upper <= 1
                or self.probability_right is not None
                and not self.lower - 1e-12 <= self.probability_right <= self.upper + 1e-12
            )
            or self.anchor_frame is not None
            and not 0 <= self.anchor_frame <= round(self.seconds * 60)
            or not self.status
            or len(self.status) > 1000
        ):
            raise ValueError("Hybrid observations require valid causal identities, probabilities, support ranges and availability")


@frozen
class HybridMetric:
    """
    Score whole drops with explicit neutral fallback and separate usable-forecast results.

    Attributes:
        phase (str): Partition or sensitivity identity.
        method (str): Frozen method key.
        seconds (float): Common causal cutoff.
        eligible (int): Independent pre-close drops present at this cutoff.
        available (int): Eligible, on-time supported forecasts.
        brier (float | None): Mean Brier over every eligible drop, using 0.5 for explicit abstentions.
        available_brier (float | None): Mean Brier restricted to usable forecasts, with coverage retained.
        accuracy (float | None): Categorical accuracy over the same neutral-fallback cohort; ties choose right.
        calibration_error (float | None): Four-bin weighted absolute forecast/outcome gap; descriptive with small samples.
        elapsed_p95 (float | None): Measured eligible-call 95th percentile in seconds.
        mean_unresolved (float | None): Mean unresolved share over eligible drops.
        late (int): Eligible calls that exceeded the shared deadline allowance.
    """

    phase: str
    method: str
    seconds: float
    eligible: int
    available: int
    brier: float | None
    available_brier: float | None
    accuracy: float | None
    calibration_error: float | None
    elapsed_p95: float | None
    mean_unresolved: float | None
    late: int


@frozen
class HybridContinuation:
    """
    Bind a bounded saved-data completion to its actual source and unchanged original forecast records.

    Attributes:
        created_utc (str): Actual continuation start time.
        source_revision (str): Committed continuation implementation revision.
        runtime_sha256 (dict[str, str]): Exact continuation, inference and presentation source identities.
        input_sha256 (dict[str, str]): Exact saved evidence bytes validated before any new work.
        phases (tuple[str, ...]): Newly executed phases; main fitting and forecasts remain explicitly excluded.
    """

    created_utc: str
    source_revision: str
    runtime_sha256: dict[str, str]
    input_sha256: dict[str, str]
    phases: tuple[str, ...]


@frozen
class HybridReport:
    """
    Retain the complete frozen depth comparison and its explicit exploratory/default-selection limits.

    Attributes:
        settings (HybridSettings): Predeclared fitting and comparison choices.
        source_revision (str): Committed implementation revision recorded before fitting.
        runtime_sha256 (dict[str, str]): Exact package source bindings used by the run.
        runtime_versions (dict[str, str]): Actual Python, numerical-library, architecture and CPU-thread execution context.
        source_report_sha256 (str): Original owned partition/report binding.
        partitions (dict[str, tuple[str, ...]]): Training, selection, calibration and test whole-drop ownership.
        created_utc (str): Actual run-creation time.
        frozen_utc (str): Time all contact laws were frozen before outcome replay.
        selected_utc (str): Time the selected law and calibration were fixed before outer-test replay.
        methods (tuple[HybridMethod, ...]): All frozen depth/seed variants and controls.
        selected (str): Candidate chosen only from selection outcomes at the primary cutoff.
        calibration_scale (float): Independent-calibration shrinkage toward 0.5, fixed before test scoring.
        observations (tuple[HybridObservation, ...]): Full raw causal forecast and sensitivity evidence.
        metrics (tuple[HybridMetric, ...]): Recomputable whole-drop summaries.
        paired_gains (dict[str, tuple[float, float, float, int]]): Primary same-drop reference-minus-selected Brier and interval/count.
        measurement_summary (dict[str, float | int]): Counts and native reconstruction diagnostics by partition.
        default_promoted (bool): True only with a separately authorized, qualified fresh-confirmation result.
        conclusion (str): Actual selected-method evidence and concrete remaining default gate.
        continuations (tuple[HybridContinuation, ...]): Explicit later completion phases and original saved-evidence bindings.
    """

    settings: HybridSettings
    source_revision: str
    runtime_sha256: dict[str, str]
    runtime_versions: dict[str, str]
    source_report_sha256: str
    partitions: dict[str, tuple[str, ...]]
    created_utc: str
    frozen_utc: str
    selected_utc: str
    methods: tuple[HybridMethod, ...]
    selected: str
    calibration_scale: float
    observations: tuple[HybridObservation, ...]
    metrics: tuple[HybridMetric, ...]
    paired_gains: dict[str, tuple[float, float, float, int]]
    measurement_summary: dict[str, float | int]
    default_promoted: bool
    conclusion: str
    continuations: tuple[HybridContinuation, ...] = ()


@frozen
class RefinementSettings:
    """
    Predeclare a bounded refinement of existing contact laws using separate fresh whole-drop cohorts.

    Attributes:
        selection_rounds (int): First chronological fresh drops used to choose the frozen law and anchor policy.
        calibration_rounds (int): Following fresh drops used only for point-estimate calibration.
        minimum_confirmation (int): Required final eligible independent drops at the primary cutoff.
        times (tuple[float, ...]): Common nominal motion cutoffs, mapped to the last actually announced frame.
        primary_seconds (float): Sole selection and qualification cutoff.
        support_pseudocounts (tuple[float, ...]): Predeclared neutral regularization strengths for finite support.
        forecast_seconds (float): Full per-method call allowance on the same machine.
        total_seconds (float): Overall bounded replay allowance.
        bootstrap_samples (int): Paired independent-drop resamples for the qualification interval.
        methods (tuple[str, ...]): Named frozen contact laws; selected resolves the prior report's selected law.
        candidate_counts (tuple[int, ...]): Explicit finite state populations, or empty to retain the prior population.
        history_windows (tuple[int, ...]): Explicit history limits, or empty to retain the prior history window.
        anchor_policies (tuple[Literal["original", "recent-recovery"], ...]): Explicit state-prior/recovery policies in the bounded grid.
    """

    selection_rounds: int = 20
    calibration_rounds: int = 10
    minimum_confirmation: int = 40
    times: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
    primary_seconds: float = 3.0
    support_pseudocounts: tuple[float, ...] = (0.0, 4.0, 16.0, 64.0)
    forecast_seconds: float = 0.1
    total_seconds: float = 1200.0
    bootstrap_samples: int = 2000
    methods: tuple[str, ...] = ("published-physics", "native-shallow", "raw-shallow", "selected")
    candidate_counts: tuple[int, ...] = ()
    history_windows: tuple[int, ...] = ()
    anchor_policies: tuple[Literal["original", "recent-recovery"], ...] = ("original", "recent-recovery")

    def __attrs_post_init__(self) -> None:
        """
        Reject overlapping/empty cohort budgets and unsupported numerical choices before reading outcomes.

        Returns:
            None: Validates positive independent partitions and finite bounded execution inputs.

        Raises:
            ValueError: If a cohort, cutoff, calibration grid or work allowance is invalid.
        """
        if (
            any(
                type(value) is not int
                for value in (self.selection_rounds, self.calibration_rounds, self.minimum_confirmation, self.bootstrap_samples)
            )
            or not 2 <= self.selection_rounds <= 1000
            or not 2 <= self.calibration_rounds <= 1000
            or not 2 <= self.minimum_confirmation <= 1000
            or not self.times
            or len(self.times) > 12
            or tuple(sorted(set(self.times))) != self.times
            or any(not math.isfinite(value) or not 0.05 <= value <= 120 for value in self.times)
            or self.primary_seconds not in self.times
            or not self.support_pseudocounts
            or len(self.support_pseudocounts) > 12
            or tuple(sorted(set(self.support_pseudocounts))) != self.support_pseudocounts
            or any(not math.isfinite(value) or not 0 <= value <= 1024 for value in self.support_pseudocounts)
            or not math.isfinite(self.forecast_seconds)
            or not 0.001 <= self.forecast_seconds <= 2
            or not math.isfinite(self.total_seconds)
            or not 1 <= self.total_seconds <= 7200
            or not 100 <= self.bootstrap_samples <= 10000
            or not self.methods
            or len(set(self.methods)) != len(self.methods)
            or not set(self.methods) <= {"published-physics", "native-shallow", "raw-shallow", "selected"}
            or tuple(sorted(set(self.candidate_counts))) != self.candidate_counts
            or any(type(value) is not int or not 4 <= value <= 1024 for value in self.candidate_counts)
            or tuple(sorted(set(self.history_windows))) != self.history_windows
            or any(type(value) is not int or not 3 <= value <= 7200 for value in self.history_windows)
            or not self.anchor_policies
            or len(set(self.anchor_policies)) != len(self.anchor_policies)
            or not set(self.anchor_policies) <= {"original", "recent-recovery"}
            or len(self.methods) * max(1, len(self.candidate_counts)) * max(1, len(self.history_windows)) * len(self.anchor_policies) > 16
        ):
            raise ValueError("Use separate bounded refinement cohorts, ordered cutoffs, finite regularization and explicit work budgets")


@frozen
class RefinementCutoff:
    """
    Bind a comparison to one actual stream announcement rather than buffered future motion.

    Attributes:
        round_id (str): Independent public capture identity.
        seconds (float): Nominal comparison time, in motion seconds.
        frame (int | None): Latest actual announcement at or before the nominal cutoff, absent without one.
        betting_open (bool): Actual retained server admission flag at that announcement.
    """

    round_id: str
    seconds: float
    frame: int | None
    betting_open: bool


@frozen
class RefinementDecision:
    """
    Separate a measured fresh comparison from authorization or mutation of the packaged default.

    Attributes:
        eligible (int): Same-cutoff independent confirmation drops.
        brier_gain (float | None): Current-default Brier minus candidate Brier.
        gain_interval (tuple[float, float] | None): Paired 95-percent bootstrap interval for that gain.
        qualifies (bool): Whether every predeclared count, score, accuracy, availability and timing gate passes.
        reasons (tuple[str, ...]): Concrete unmet gates, empty only for a qualified candidate.
    """

    eligible: int
    brier_gain: float | None
    gain_interval: tuple[float, float] | None
    qualifies: bool
    reasons: tuple[str, ...]


@frozen
class RefinementReport:
    """
    Retain source-bound selection, calibration and untouched confirmation without changing any default.

    Attributes:
        settings (RefinementSettings): Choices frozen before replay.
        source_revision (str): Committed implementation selected before execution.
        runtime_sha256 (dict[str, str]): Exact source and packaged-control bindings.
        runtime_versions (dict[str, str]): Actual numerical libraries, interpreter, architecture and thread configuration.
        inputs_sha256 (dict[str, str]): Source report, stream and whole-round input byte identities.
        partitions (dict[str, tuple[str, ...]]): Disjoint chronological selection, calibration and confirmation identities.
        cutoffs (tuple[RefinementCutoff, ...]): Actual observed market admission and causal frame for every requested case.
        selected (str): Frozen contact law and anchor policy chosen before calibration and confirmation.
        candidate_methods (tuple[str, ...]): Complete predeclared selection grid, including every attempted contact policy.
        calibration_scale (float): Reserved-calibration shrinkage toward one-half.
        support_pseudocount (float): Reserved-calibration support regularization, separate from physical support mass.
        selected_utc (str): Actual freeze time before confirmation outcomes are evaluated.
        candidate_sha256 (str): Exact portable candidate bytes frozen before confirmation.
        observations (tuple[HybridObservation, ...]): Same-cutoff probabilities, missing/late evidence and later truth.
        metrics (tuple[HybridMetric, ...]): Recomputable independent-drop summaries.
        decision (RefinementDecision): Predeclared promotion qualification result, not a default-file mutation.
    """

    settings: RefinementSettings
    source_revision: str
    runtime_sha256: dict[str, str]
    runtime_versions: dict[str, str]
    inputs_sha256: dict[str, str]
    partitions: dict[str, tuple[str, ...]]
    cutoffs: tuple[RefinementCutoff, ...]
    selected: str
    candidate_methods: tuple[str, ...]
    calibration_scale: float
    support_pseudocount: float
    selected_utc: str
    candidate_sha256: str
    observations: tuple[HybridObservation, ...]
    metrics: tuple[HybridMetric, ...]
    decision: RefinementDecision
