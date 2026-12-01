"""
Define source-bound whole-drop inputs, walk-forward policy arms and investor-loss study evidence.
"""

from __future__ import annotations

from typing import Literal

from attrs import frozen

from bouncemarket.learning.tuning.records import PolicyParameters, QuoteRound, ReplayPath, TunerSettings, TuningProposal

__all__ = ["TunerInput", "TunerStudySettings", "StudyArm", "LossSurfacePoint", "TunerStudyReport"]


@frozen
class TunerInput:
    """
    Retain fixed causal forecasts, original receipt clocks and disjoint whole-drop campaigns.

    Attributes:
        format (str): Closed input contract.
        source_kind (Literal["real-replay", "synthetic"]): Real source-bound replay or an explicitly synthetic control.
        model_sha256 (str): Unchanged portable outcome-classifier identity.
        development (tuple[QuoteRound, ...]): Earlier independent ordered capture, with a fresh tuner initialization.
        confirmation (tuple[QuoteRound, ...]): Later independent ordered capture, also initialized from the command.
        inputs_sha256 (dict[str, str]): Portable labels and exact admitted original input bytes.
        forecast_source_sha256 (dict[str, str]): Consumed probability-extraction implementation.
    """

    format: str
    source_kind: Literal["real-replay", "synthetic"]
    model_sha256: str
    development: tuple[QuoteRound, ...]
    confirmation: tuple[QuoteRound, ...]
    inputs_sha256: dict[str, str]
    forecast_source_sha256: dict[str, str]

    def __attrs_post_init__(self) -> None:
        """
        Validate bounded independent campaign ownership without inferring missing observations.

        Returns:
            None: Rejects unsupported provenance, duplicate motion and reversed receipt clocks.

        Raises:
            ValueError: If a campaign, identity or provenance binding is invalid.
        """
        rows = (*self.development, *self.confirmation)
        if (
            self.format != "tuner-input-v1"
            or self.source_kind not in {"real-replay", "synthetic"}
            or not self.model_sha256
            or not 2 <= len(self.development) <= 1000
            or not 2 <= len(self.confirmation) <= 1000
            or len({item.round_id for item in rows}) != len(rows)
            or len({item.motion_sha256 for item in rows}) != len(rows)
            or any(item.model_sha256 != self.model_sha256 for item in rows)
            or any(
                right.quotes[0].seconds < left.quotes[-1].seconds
                for group in (self.development, self.confirmation)
                for left, right in zip(group, group[1:], strict=False)
            )
        ):
            raise ValueError("Tuner inputs require two bounded disjoint chronological campaigns and one fixed forecast revision")


@frozen
class TunerStudySettings:
    """
    Freeze user starting controls, fixed authorization and all algorithm seeds before scoring.

    Attributes:
        start (PolicyParameters): Runtime-command starting filters.
        tuner (TunerSettings): Grouped financial objective and bounded search.
        seeds (tuple[int, ...]): Predeclared neural/probe seeds; first seed owns the primary comparison.
        shares_per_round (int): Fixed per-drop attempt cap for every arm.
        max_shares (int): Fixed cumulative share cap, reset only at a new campaign.
        max_points (float): Fixed cumulative one-point reservation cap.
        minimum_confirmation (int): Required independent later drops for the primary evidence gate.
        bootstrap_samples (int): Bounded paired-drop descriptive bootstrap replicates.
        min_points_per_round (float): Fixed per-drop spending target shared by the active policies.
    """

    start: PolicyParameters
    tuner: TunerSettings
    seeds: tuple[int, ...] = (7, 17, 29)
    shares_per_round: int = 1
    max_shares: int = 512
    max_points: float = 512.0
    minimum_confirmation: int = 20
    bootstrap_samples: int = 2000
    min_points_per_round: float = 0.0

    def __attrs_post_init__(self) -> None:
        """
        Reject an unbounded experiment before any later outcome can influence its settings.

        Returns:
            None: Confirms unique seeds, fixed attempt authorization and bounded resampling.

        Raises:
            ValueError: If experiment settings are invalid.
        """
        import math

        self.start.purchase_policy(self.shares_per_round, min_points_per_round=self.min_points_per_round)
        if (
            not 1 <= len(self.seeds) <= 5
            or len(set(self.seeds)) != len(self.seeds)
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in self.seeds)
            or type(self.max_shares) is not int
            or not 1 <= self.max_shares <= 10000
            or not math.isfinite(self.max_points)
            or not 1 <= self.max_points <= 10000
            or type(self.minimum_confirmation) is not int
            or not 2 <= self.minimum_confirmation <= 1000
            or type(self.bootstrap_samples) is not int
            or not 100 <= self.bootstrap_samples <= 10000
        ):
            raise ValueError("Use unique bounded seeds, fixed study authorization and a finite declared confirmation contract")


@frozen
class StudyArm:
    """
    Keep one cold-start sequential campaign separate from other seeds and methods.

    Attributes:
        phase (Literal["development", "confirmation"]): Independent capture-clock and initialization epoch.
        method (Literal["fixed", "neural", "grid", "cash"]): Fixed controls, neural surrogate, matched non-neural search or abstention.
        seed (int): Explicit initialization/probe seed, never an additional independent drop.
        path (ReplayPath): Precommitted controls and later shadow outcomes.
        proposals (tuple[TuningProposal, ...]): Only past-window fitting and historical holdout gates.
        fit_seconds (tuple[float, ...]): Actual measured completed fit durations, separate from quoted order timing.
        adoptions (int): Parameter changes actually used at a later drop boundary.
    """

    phase: Literal["development", "confirmation"]
    method: Literal["fixed", "neural", "grid", "cash"]
    seed: int
    path: ReplayPath
    proposals: tuple[TuningProposal, ...]
    fit_seconds: tuple[float, ...]
    adoptions: int


@frozen
class LossSurfacePoint:
    """
    Retain a training-only two-control slice of exact and neural-estimated economic loss.

    Attributes:
        min_probability (float): Probability threshold coordinate.
        min_edge (float): Minimum-edge coordinate.
        exact_loss (float | None): Earlier training-prefix shadow loss; absent after ruin.
        predicted_loss (float): Neural estimate restored to the same economic units.
    """

    min_probability: float
    min_edge: float
    exact_loss: float | None
    predicted_loss: float


@frozen
class TunerStudyReport:
    """
    Bind all cold-start campaigns and the primary later comparison to fixed source and input bytes.

    Attributes:
        format (str): Closed report version.
        source_revision (str): Exact clean committed implementation.
        frozen_utc (str): Declared specification time before scoring any study arm.
        settings (TunerStudySettings): Complete experiment including starting points and loss weights.
        input_sha256 (str): Exact retained causal quote input bytes.
        runtime_sha256 (dict[str, str]): Consumed implementation digests.
        runtime_versions (dict[str, str]): Actual CPU interpreter/library versions without local paths.
        arms (tuple[StudyArm, ...]): Every declared campaign/method/seed result.
        paired_gain (float): Primary NN-minus-fixed mean stressed quoted net per later drop.
        paired_interval (tuple[float, float] | None): Descriptive 95% paired-drop bootstrap, conditional on observed paths.
        bounded_gain_interval (tuple[float, float]): Fixed-look conditional-mean gain interval with adaptive controls.
        qualifies (bool): All declared primary gain, growth and observed drawdown gates hold.
        reasons (tuple[str, ...]): Every unmet evidence gate.
        surface (tuple[LossSurfacePoint, ...]): First development fit's training-only loss slice.
        surface_round_ids (tuple[str, ...]): Exact training ownership of the slice.
        data_sha256 (dict[str, str]): Complete numerical artifact inventory, excluding report and figures.
    """

    format: str
    source_revision: str
    frozen_utc: str
    settings: TunerStudySettings
    input_sha256: str
    runtime_sha256: dict[str, str]
    runtime_versions: dict[str, str]
    arms: tuple[StudyArm, ...]
    paired_gain: float
    paired_interval: tuple[float, float] | None
    bounded_gain_interval: tuple[float, float]
    qualifies: bool
    reasons: tuple[str, ...]
    surface: tuple[LossSurfacePoint, ...]
    surface_round_ids: tuple[str, ...]
    data_sha256: dict[str, str]
