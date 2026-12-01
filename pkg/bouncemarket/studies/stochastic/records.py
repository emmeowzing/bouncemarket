"""
Define immutable source, cohort, replay, model and uncertainty contracts for predictability studies.
"""

from __future__ import annotations

import math
from typing import Literal

from attrs import frozen
from bouncemarket_collector.generation import GenerationSettings
from bouncemarket_collector.replay import PhysicsState
from bouncemarket_collector.upstream import SourceLock

__all__ = [
    "ReplaySettings",
    "Method",
    "StudyPlan",
    "Snapshot",
    "ContactPair",
    "SnapshotReplay",
    "NoiseOffCheckpoint",
    "ParentReplay",
    "ModelRun",
    "Forecast",
    "Estimate",
    "PartitionScore",
    "InputGain",
    "CeilingScore",
    "ExpectedScore",
    "ContactScore",
    "NoiseOffScore",
    "ConvergenceScore",
    "VelocityScore",
    "StudyReport",
]


@frozen
class ReplaySettings:
    """
    Freeze simulation and fitting budgets before any outcome-based comparison.

    Attributes:
        checkpoints (tuple[float, ...]): Ordered fractions of floor depth, triggered by observed served positions.
        snapshot_drops (int): Independently selected outer-test parent drops for mechanical replays.
        replays (int): Even count of independent future streams per snapshot.
        contact_pairs (int): Prefix of base streams receiving each one-contact intervention.
        seeds (tuple[int, ...]): Explicit neural initialization seeds, without changing cohort membership.
        epochs (int): Fixed full-batch fitting iterations for every model.
        history_frames (int): Trailing served-frame window for the temporal classifier.
        bootstrap_samples (int): Pointwise whole-parent-drop resampling replicates.
        seed (int): Local cohort/replay/resampling seed, separate from original trajectory seeds.
        workers (int): Owned bounded CPU simulation processes.
    """

    checkpoints: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
    snapshot_drops: int = 128
    replays: int = 128
    contact_pairs: int = 16
    seeds: tuple[int, ...] = (7, 19, 43)
    epochs: int = 200
    history_frames: int = 16
    bootstrap_samples: int = 1000
    seed: int = 43
    workers: int = 4

    def __attrs_post_init__(self) -> None:
        """
        Bound the declared domain before allocating tensors or scheduling physics.

        Returns:
            None: Validates immutable workload declarations.

        Raises:
            ValueError: If a budget, checkpoint, seed or aggregate workload is unsupported.
        """
        integers = (
            self.snapshot_drops,
            self.replays,
            self.contact_pairs,
            self.epochs,
            self.history_frames,
            self.bootstrap_samples,
            self.seed,
            self.workers,
        )
        if (
            any(type(value) is not int for value in integers)
            or not 1 <= self.snapshot_drops <= 10000
            or not 4 <= self.replays <= 4096
            or self.replays % 2 != 0
            or not 1 <= self.contact_pairs <= self.replays
            or not 1 <= len(self.seeds) <= 10
            or len(set(self.seeds)) != len(self.seeds)
            or any(type(value) is not int or not 0 <= value <= 2**32 - 2 for value in self.seeds)
            or not 1 <= self.epochs <= 1000
            or not 3 <= self.history_frames <= 64
            or not 100 <= self.bootstrap_samples <= 10000
            or not 0 <= self.seed < 2**32
            or not 1 <= self.workers <= 32
            or not 1 <= len(self.checkpoints) <= 9
            or tuple(sorted(set(self.checkpoints))) != self.checkpoints
            or any(not math.isfinite(value) or not 0 < value < 1 for value in self.checkpoints)
            or self.snapshot_drops * len(self.checkpoints) * (self.replays + 3 * self.contact_pairs + 4) > 1000000
        ):
            raise ValueError(
                "Use bounded ordered checkpoints, independent parent/replay budgets, unique seeds and at most one million rollouts"
            )


@frozen
class Method:
    """
    Declare an input/model comparison without selecting it from held-out scores.

    Attributes:
        name (Literal["position", "velocity", "temporal"]): Stable method identity.
        label (str): Human-readable model/input declaration.
        parameters (int): Every trainable scalar, including biases.
        inputs (str): Exact causal observation contract.
    """

    name: Literal["position", "velocity", "temporal"]
    label: str
    parameters: int
    inputs: str


@frozen
class StudyPlan:
    """
    Bind the complete predeclared study to immutable source and whole-drop partitions.

    Attributes:
        version (int): Supported plan format, initially one.
        source_revision (str): Clean committed implementation at admission.
        recorded_at (str): Actual UTC start supplied by the CLI boundary.
        source_hashes (dict[str, str]): Package-relative runtime source digests, without local paths.
        upstream (SourceLock): Exact native board/physics source and observation contract.
        generation (GenerationSettings): Inputs that reproduce the retained original launches.
        settings (ReplaySettings): Frozen experiment budgets.
        input_sha256 (str): Complete original dataset fingerprint.
        dataset_reference (str): Repository-relative original generated-archive root, without a local absolute path.
        archive_sha256 (dict[str, str]): Requested archive manifest and generation-receipt digests.
        training_ids (tuple[str, ...]): Whole-drop fitting membership.
        validation_ids (tuple[str, ...]): Whole-drop validation membership, unused by fitting.
        test_ids (tuple[str, ...]): Whole-drop outer-test membership shared by all methods.
        replay_ids (tuple[str, ...]): Outcome-independent subset of test parents used for mechanical replays.
        methods (tuple[Method, ...]): Predeclared causal input comparisons.
    """

    version: int
    source_revision: str
    recorded_at: str
    source_hashes: dict[str, str]
    upstream: SourceLock
    generation: GenerationSettings
    settings: ReplaySettings
    input_sha256: str
    dataset_reference: str
    archive_sha256: dict[str, str]
    training_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    replay_ids: tuple[str, ...]
    methods: tuple[Method, ...]

    def __attrs_post_init__(self) -> None:
        """
        Reject overlapping partitions or an unsupported retained plan.

        Returns:
            None: Preserves whole-parent ownership across all downstream studies.

        Raises:
            ValueError: If format or cohort membership is invalid.
        """
        combined = (*self.training_ids, *self.validation_ids, *self.test_ids)
        if (
            self.version != 1
            or len(self.training_ids) < 4
            or not self.validation_ids
            or not self.test_ids
            or len(set(combined)) != len(combined)
            or len(self.replay_ids) != self.settings.snapshot_drops
            or len(set(self.replay_ids)) != len(self.replay_ids)
            or not set(self.replay_ids) <= set(self.test_ids)
            or tuple(method.name for method in self.methods) != ("position", "velocity", "temporal")
        ):
            raise ValueError("Use format one, disjoint nonempty whole-drop partitions and the exact declared replay subset/methods")


@frozen
class Snapshot:
    """
    Save complete mechanical state separately from the observations available to a classifier.

    Attributes:
        parent_id (str): Independent original drop identity.
        depth (float): Predeclared observed floor-depth threshold.
        frame (int): First served frame reaching that threshold.
        state (PhysicsState): Exact unrounded mechanical x/y/vx/vy and native step.
        past_pin_contacts (int): Original pin reflections completed before this frame.
        outcome_right (bool): Original-seed future landing, excluded from model inputs.
        last_pin_step (int | None): Most recent completed pin reflection, retained only for post-fit derivative diagnostics.
    """

    parent_id: str
    depth: float
    frame: int
    state: PhysicsState
    past_pin_contacts: int
    outcome_right: bool
    last_pin_step: int | None = None


@frozen
class ContactPair:
    """
    Retain one matched future-stream intervention without attributing neural prediction errors.

    Attributes:
        contact (int): One-based future pin-reflection draw changed by the intervention.
        repetition (int): Zero-based independent base/replacement-stream pair identity.
        executed (bool): Whether a perturbed solver call was needed; unreachable targets are exact identity contrasts.
        eligible (bool): Whether the selected stochastic reflection actually occurred.
        base_right (bool): Base future landing side.
        perturbed_right (bool): Landing after changing exactly the selected uniform.
        matched_later_pins (int): Later common indices visiting the same physical pin.
        compared_later_contacts (int): Common later contact indices available in both paths.
        base_contacts (int): Actual number of base future pin reflections.
        perturbed_contacts (int): Actual number after intervention.
    """

    contact: int
    repetition: int
    executed: bool
    eligible: bool
    base_right: bool
    perturbed_right: bool
    matched_later_pins: int
    compared_later_contacts: int
    base_contacts: int
    perturbed_contacts: int


@frozen
class SnapshotReplay:
    """
    Keep every fresh future side and paired-contact receipt for one fixed state.

    Attributes:
        snapshot (Snapshot): Original exact mechanical state and observed checkpoint identity.
        future_outcomes (tuple[bool, ...]): Independent resampled-future right-side indicators.
        future_pin_contacts (tuple[int, ...]): Actual reflected-pin count in each corresponding future.
        contact_pairs (tuple[ContactPair, ...]): Coupled one-draw interventions for the declared prefix of base streams.
        future_noise_off_outcomes (tuple[bool, bool]): Two deterministic controls from the same noisy mechanical snapshot.
        future_noise_off_equal (bool): Whether both controls have identical mechanical termination and contacts.
    """

    snapshot: Snapshot
    future_outcomes: tuple[bool, ...]
    future_pin_contacts: tuple[int, ...]
    contact_pairs: tuple[ContactPair, ...]
    future_noise_off_outcomes: tuple[bool, bool]
    future_noise_off_equal: bool


@frozen
class NoiseOffCheckpoint:
    """
    Retain a separately generated no-nudge trajectory's checkpoint and exact continuation control.

    Attributes:
        depth (float): Shared floor-depth checkpoint.
        frame (int): First observed crossing in this separate noise-off path.
        state (PhysicsState): Exact no-nudge mechanical state.
        first_right (bool): First no-future-noise continuation side.
        second_right (bool): Second continuation side with a different ignored seed.
        exact_equal (bool): Whether complete termination/contact evidence agrees exactly.
    """

    depth: float
    frame: int
    state: PhysicsState
    first_right: bool
    second_right: bool
    exact_equal: bool


@frozen
class ParentReplay:
    """
    Preserve the complete bounded mechanical study for one independent original parent drop.

    Attributes:
        parent_id (str): Original complete generated drop identity.
        index (int): Original collector candidate index, including admission gaps.
        input_motion_sha256 (str): Verified original served-motion fingerprint.
        snapshots (tuple[SnapshotReplay, ...]): Every declared noisy checkpoint and future ensemble.
        noise_off (tuple[NoiseOffCheckpoint, ...]): Separate all-noise-off path controls.
        original_right (bool): Original noisy path's side.
        noise_off_right (bool): Same-launch no-nudge path's side, a counterfactual control.
        solver_calls (int): Actual native calls, including untouched-source equivalence checks and deterministic controls.
    """

    parent_id: str
    index: int
    input_motion_sha256: str
    snapshots: tuple[SnapshotReplay, ...]
    noise_off: tuple[NoiseOffCheckpoint, ...]
    original_right: bool
    noise_off_right: bool
    solver_calls: int


@frozen
class ModelRun:
    """
    Bind one fixed-seed fit to exact portable bytes and actual hardware metadata.

    Attributes:
        method (str): Predeclared input/model identity.
        seed (int): Explicit initialization seed.
        path (str): Safe study-relative JSON artifact path.
        sha256 (str): Frozen model digest before outer-test evaluation.
        parameters (int): Every learned scalar.
        fit_seconds (float): Completed fitting/export time measured at the orchestration boundary.
        training_device (str): Actual fitting device, distinct from portable CPU inference.
        training_dtype (str): Actual optimizer tensor precision.
    """

    method: str
    seed: int
    path: str
    sha256: str
    parameters: int
    fit_seconds: float
    training_device: str
    training_dtype: str


@frozen
class Forecast:
    """
    Retain one fixed-model probability per independent drop and checkpoint.

    Attributes:
        method (str): Predeclared model/input identity.
        seed (int): Frozen initialization.
        parent_id (str): Whole original drop, never an independent frame identity.
        depth (float): Shared floor-depth threshold.
        frame (int): Observed prediction cutoff.
        probability_right (float): Sigmoid probability using only measurements through the cutoff.
        outcome_right (bool): Held-out original landing side.
    """

    method: str
    seed: int
    parent_id: str
    depth: float
    frame: int
    probability_right: float
    outcome_right: bool


@frozen
class Estimate:
    """
    Report one point estimate and a separately named sampling interval.

    Attributes:
        value (float | None): Observed mean/ratio, or unavailable without support.
        lower (float | None): Pointwise 2.5th bootstrap percentile, when supported.
        upper (float | None): Pointwise 97.5th bootstrap percentile, when supported.
        parent_drops (int): Independent parent clusters contributing to the declared resampling frame.
        method (str): Exact interval/estimator scope, without a universal coverage guarantee.
    """

    value: float | None
    lower: float | None
    upper: float | None
    parent_drops: int
    method: str


@frozen
class PartitionScore:
    """
    Summarize seed-averaged scores without counting repeated seeds or frames as independent drops.

    Attributes:
        method (str): Predeclared model/input identity.
        partition (Literal["validation", "test"]): Explicit whole-drop evaluation cohort.
        depth (float): Shared physical cutoff.
        seeds (int): Number of fixed model initializations averaged within each drop.
        accuracy (Estimate): Per-drop average of binary correctness over fixed seeds.
        brier (Estimate): Per-drop average probability squared error over fixed seeds.
    """

    method: str
    partition: Literal["validation", "test"]
    depth: float
    seeds: int
    accuracy: Estimate
    brier: Estimate


@frozen
class InputGain:
    """
    Retain paired original-test changes relative to the fixed position-only baseline.

    Attributes:
        method (str): Velocity or temporal candidate.
        depth (float): Common physical checkpoint.
        accuracy_gain (Estimate): Candidate minus position correctness, averaged within each parent across fixed seeds.
        brier_gain (Estimate): Position minus candidate probability error; positive favors the candidate.
    """

    method: str
    depth: float
    accuracy_gain: Estimate
    brier_gain: Estimate


@frozen
class CeilingScore:
    """
    Keep full-state Bayes estimates distinct from finite-future Monte Carlo envelopes.

    Attributes:
        depth (float): Shared physical checkpoint.
        replays (int): Fresh independent futures per snapshot.
        accuracy (Estimate): Mean max(p_hat, 1-p_hat), with finite-ensemble upward bias explicitly retained.
        brier_floor (Estimate): Unbiased per-snapshot Bernoulli-variance estimate averaged across parents.
        crossfit_accuracy (Estimate): Majority selected on one ensemble half and scored on the other, symmetrized.
        accuracy_mc (tuple[float, float]): Bonferroni exact-binomial envelope for the finite retained-state mean accuracy ceiling.
        brier_mc (tuple[float, float]): Corresponding transformed envelope for the finite retained-state Brier floor.
    """

    depth: float
    replays: int
    accuracy: Estimate
    brier_floor: Estimate
    crossfit_accuracy: Estimate
    accuracy_mc: tuple[float, float]
    brier_mc: tuple[float, float]


@frozen
class ExpectedScore:
    """
    Compare model and oracle expectations on identical mechanical snapshots and resampled future laws.

    Attributes:
        method (str): Fixed observed-input model identity.
        depth (float): Shared physical checkpoint.
        accuracy (Estimate): Expected binary correctness over each snapshot's fresh futures, averaged over fixed seeds.
        brier (Estimate): Expected squared probability error over the same fresh futures.
        excess_brier (Estimate): Model expected Brier minus unbiased full-state variance; finite estimates may be negative.
    """

    method: str
    depth: float
    accuracy: Estimate
    brier: Estimate
    excess_brier: Estimate


@frozen
class ContactScore:
    """
    Aggregate one-draw sensitivity using parent-cluster ratio resampling and explicit eligibility.

    Attributes:
        depth (float): Snapshot checkpoint from which future contact indices start.
        contact (int): One-based changed future pin draw.
        eligible_pairs (int): Pairs reaching that selected draw.
        total_pairs (int): All declared base/intervention pairs, including unreachable targets.
        eligible_parents (int): Parent drops with at least one eligible pair.
        flips (int): Eligible pairs whose landing side changed.
        flip_rate (Estimate): Pooled eligible-pair ratio with whole-parent bootstrap.
        physical_pin_match_rate (float | None): Later common contact indices visiting the same physical pin, or unavailable.
    """

    depth: float
    contact: int
    eligible_pairs: int
    total_pairs: int
    eligible_parents: int
    flips: int
    flip_rate: Estimate
    physical_pin_match_rate: float | None


@frozen
class NoiseOffScore:
    """
    Describe deterministic controls without calling them the live game's predictability limit.

    Attributes:
        depth (float): Shared physical checkpoint.
        parent_drops (int): Independent original launches used by both controls.
        same_state_exact_pairs (int): Same noisy-state pairs with every future turn disabled and identical terminal/contact evidence.
        separate_path_exact_pairs (int): Exact no-nudge continuation pairs on separately generated no-nudge paths.
        accuracy_ceiling (float): Deterministic full-state control value, one.
        brier_floor (float): Deterministic conditional Bernoulli variance, zero.
    """

    depth: float
    parent_drops: int
    same_state_exact_pairs: int
    separate_path_exact_pairs: int
    accuracy_ceiling: float
    brier_floor: float


@frozen
class ConvergenceScore:
    """
    Expose ensemble-budget bias diagnostics from prefixes of the same retained futures.

    Attributes:
        depth (float): Shared physical checkpoint.
        replays (int): Retained ensemble prefix length.
        plugin_accuracy (Estimate): Mean max(p_hat, 1-p_hat) and parent-sampling interval at this prefix size.
        crossfit_accuracy (Estimate): Symmetric split-half observed majority-decision accuracy and parent interval.
        unbiased_brier_floor (Estimate): Unclipped unbiased Bernoulli variance estimate and parent interval.
    """

    depth: float
    replays: int
    plugin_accuracy: Estimate
    crossfit_accuracy: Estimate
    unbiased_brier_floor: Estimate


@frozen
class VelocityScore:
    """
    Diagnose observed derivative errors using true mechanical velocity only after all models freeze.

    Attributes:
        depth (float): Shared physical checkpoint.
        parent_drops (int): Number of matched independent snapshots.
        vx_rmse (Estimate): Horizontal velocity estimate RMSE and whole-parent interval in pixels per second.
        vy_rmse (Estimate): Vertical velocity estimate RMSE and whole-parent interval in pixels per second.
        near_pin_drops (int): Snapshots with a native pin reflection inside the trailing derivative window.
    """

    depth: float
    parent_drops: int
    vx_rmse: Estimate
    vy_rmse: Estimate
    near_pin_drops: int


@frozen
class StudyReport:
    """
    Retain all published summaries with independent raw-evidence and source bindings.

    Attributes:
        version (int): Supported report format, initially one.
        source_revision (str): Exact committed experiment implementation.
        plan_sha256 (str): Pre-fit complete plan digest.
        input_sha256 (str): Original archive dataset fingerprint.
        cache_scope (str): Exact mechanical cache namespace for read-only status queries.
        models (tuple[ModelRun, ...]): Every model frozen before outer-test forecasts.
        files (dict[str, str]): Safe study-relative raw evidence paths mapped to SHA-256.
        partition_scores (tuple[PartitionScore, ...]): Original-outcome validation and outer-test ablations.
        paired_gains (tuple[InputGain, ...]): Paired outer-test differences versus the position-only baseline.
        ceilings (tuple[CeilingScore, ...]): Finite-future full-state ceiling/floor estimates and separate MC envelopes.
        expected_scores (tuple[ExpectedScore, ...]): Model scores under those same resampled futures.
        contacts (tuple[ContactScore, ...]): First/second/third future draw sensitivity with explicit eligibility.
        noise_off (tuple[NoiseOffScore, ...]): Separate deterministic controls.
        convergence (tuple[ConvergenceScore, ...]): Retained-future budget diagnostics without new simulations.
        velocity (tuple[VelocityScore, ...]): True-versus-observed derivative diagnostics, excluded from model inputs.
        noise_off_launch_flips (int): Same-launch noisy/no-nudge side differences among replay parents.
        scope (str): Cohort reuse, conditioning and uncertainty qualifications.
    """

    version: int
    source_revision: str
    plan_sha256: str
    input_sha256: str
    cache_scope: str
    models: tuple[ModelRun, ...]
    files: dict[str, str]
    partition_scores: tuple[PartitionScore, ...]
    paired_gains: tuple[InputGain, ...]
    ceilings: tuple[CeilingScore, ...]
    expected_scores: tuple[ExpectedScore, ...]
    contacts: tuple[ContactScore, ...]
    noise_off: tuple[NoiseOffScore, ...]
    convergence: tuple[ConvergenceScore, ...]
    velocity: tuple[VelocityScore, ...]
    noise_off_launch_flips: int
    scope: str
