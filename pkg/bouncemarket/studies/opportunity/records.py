"""
Define immutable inputs, calibration targets and source-bound opportunity-study results.
"""

from __future__ import annotations

import math
from typing import Literal

from attrs import frozen

__all__ = [
    "OpportunitySettings",
    "PublicQuote",
    "Entry",
    "CalibrationBin",
    "PolicySpec",
    "PolicyArtifact",
    "WealthStep",
    "PolicyResult",
    "PriceCell",
    "PriorityCell",
    "OpportunityReport",
]


@frozen
class OpportunitySettings:
    """
    Freeze whole-drop ownership, causal entry rules and the bounded policy search before any confirmation scoring.

    Attributes:
        calibration_rounds (int): Earliest development drops used only to estimate calibration frequencies.
        selection_rounds (int): Following development drops used only to select the policy.
        minimum_confirmation (int): Minimum later independent drops required for a qualified comparison.
        times (tuple[float, ...]): Separate fixed-entry scenarios; they never become multiple bets in one drop.
        primary_seconds (float): Only entry scenario allowed to select or qualify the policy.
        maximum_delay (float): Maximum announcement delay after the nominal entry, in motion seconds.
        probability_bins (int): Fixed equal-width NN probability strata.
        spatial_columns (int): Coarse calibration columns, separate from the finer price map.
        spatial_rows (int): Coarse calibration rows.
        map_columns (int): Descriptive board-map columns.
        map_rows (int): Descriptive board-map rows.
        minimum_support (int): Independent open-market calibration drops required for a group.
        confidence (float): Pointwise confidence level; simultaneous intervals also divide error across the declared family.
        margins (tuple[float, ...]): Additional execution-cost stress per share, in points.
        exposure_fractions (tuple[float, ...]): Maximum quoted one-share loss as a fraction of current paper cash.
        initial_points (float): Identical initial paper cash for each policy, phase and entry scenario.
        minimum_edge (float): Existing NN edge threshold, also required after uncertainty screening.
        minimum_trades (int): Selection and confirmation trade support required for qualification.
        selection_drawdown_limit (float): Largest permitted observed selection drawdown from the running cash peak.
        seed (int): Explicit bootstrap seed.
        bootstrap_samples (int): Bounded independent-drop bootstrap repetitions.
    """

    calibration_rounds: int = 60
    selection_rounds: int = 30
    minimum_confirmation: int = 20
    times: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
    primary_seconds: float = 3.0
    maximum_delay: float = 0.25
    probability_bins: int = 5
    spatial_columns: int = 2
    spatial_rows: int = 3
    map_columns: int = 8
    map_rows: int = 10
    minimum_support: int = 5
    confidence: float = 0.95
    margins: tuple[float, ...] = (0.0, 0.02)
    exposure_fractions: tuple[float, ...] = (0.1, 0.2)
    initial_points: float = 10.0
    minimum_edge: float = 0.05
    minimum_trades: int = 5
    selection_drawdown_limit: float = 0.2
    seed: int = 7
    bootstrap_samples: int = 2000

    def __attrs_post_init__(self) -> None:
        """
        Validate a finite declared experiment without reading data or selecting a result.

        Returns:
            None: Rejects unsupported sizes, probabilities and policy grids.

        Raises:
            ValueError: If a specification is outside its bounded supported domain.
        """
        counts = (
            self.calibration_rounds,
            self.selection_rounds,
            self.minimum_confirmation,
            self.minimum_support,
            self.minimum_trades,
            self.probability_bins,
            self.spatial_columns,
            self.spatial_rows,
            self.map_columns,
            self.map_rows,
            self.bootstrap_samples,
            self.seed,
        )
        if (
            any(type(value) is not int for value in counts)
            or not 2 <= self.calibration_rounds <= 500
            or not 2 <= self.selection_rounds <= 500
            or not 2 <= self.minimum_confirmation <= 1000
            or not 1 <= self.minimum_support <= self.calibration_rounds
            or not 1 <= self.minimum_trades <= self.selection_rounds
            or not 2 <= self.probability_bins <= 10
            or not 1 <= self.spatial_columns <= 8
            or not 1 <= self.spatial_rows <= 10
            or not 1 <= self.map_columns <= 16
            or not 1 <= self.map_rows <= 20
            or self.times != tuple(sorted(set(self.times)))
            or not 1 <= len(self.times) <= 8
            or any(not math.isfinite(value) or not 0 < value <= 30 for value in self.times)
            or self.primary_seconds not in self.times
            or not math.isfinite(self.maximum_delay)
            or not 0 <= self.maximum_delay <= 1
            or not math.isfinite(self.confidence)
            or not 0.5 < self.confidence < 1
            or not math.isfinite(self.initial_points)
            or not 1 <= self.initial_points <= 1000000
            or not math.isfinite(self.minimum_edge)
            or not 0 < self.minimum_edge < 1
            or not math.isfinite(self.selection_drawdown_limit)
            or not 0 < self.selection_drawdown_limit < 1
            or not self.margins
            or self.margins != tuple(sorted(set(self.margins)))
            or any(not math.isfinite(value) or not 0 <= value <= 0.25 for value in self.margins)
            or not self.exposure_fractions
            or self.exposure_fractions != tuple(sorted(set(self.exposure_fractions)))
            or any(not math.isfinite(value) or not 0 < value <= 1 for value in self.exposure_fractions)
            or 4 * len(self.margins) * len(self.exposure_fractions) > 32
            or not 0 <= self.seed < 2**32
            or not 100 <= self.bootstrap_samples <= 10000
        ):
            raise ValueError("Use bounded whole-drop cohorts, fixed causal cutoffs and at most 32 declared opportunity policies")


@frozen
class PublicQuote:
    """
    Retain only public price/admission fields from one actual stream announcement.

    Attributes:
        round_id (str): Collector-generated independent drop identity.
        frame (int): Actual announced server frame.
        left_price (float): Displayed marginal left price.
        right_price (float): Displayed marginal right price.
        left_cost (float | None): Quoted executable cost of one left share.
        right_cost (float | None): Quoted executable cost of one right share.
        betting_open (bool): Observed server admission status.
    """

    round_id: str
    frame: int
    left_price: float
    right_price: float
    left_cost: float | None
    right_cost: float | None
    betting_open: bool

    def __attrs_post_init__(self) -> None:
        """
        Reject malformed public quotes without coercing truth values or accepting undefined prices.

        Returns:
            None: Validates actual finite unit-payout prices and frame ownership.

        Raises:
            ValueError: If any public field is malformed.
        """
        values = (self.left_price, self.right_price, self.left_cost, self.right_cost)
        if (
            not self.round_id
            or type(self.frame) is not int
            or self.frame < 0
            or type(self.betting_open) is not bool
            or any(
                value is not None and (type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 1)
                for value in values
            )
        ):
            raise ValueError("Public quotes require an actual frame, boolean admission and finite costs between zero and one")


@frozen
class Entry:
    """
    Bind a fixed-entry scenario to its first actual announcement at or after the nominal time.

    Attributes:
        round_id (str): Independent whole-drop identity.
        phase (str): Calibration, selection or confirmation ownership.
        seconds (float): Predeclared nominal entry time.
        frame (int | None): Actual first crossing announcement, absent when no such frame was observed.
        x (float | None): Observed horizontal position at that actual frame.
        y (float | None): Observed vertical position at that actual frame.
        eligible (bool): Actual open admission, executable costs and bounded delay all hold.
        reason (str): Explicit availability or exclusion reason.
        probability_right (float | None): Frozen basic NN replay, without later positions or settlement.
        rounding_lower (float | None): Conditional fixed-NN coordinate-sensitivity lower output.
        rounding_upper (float | None): Corresponding upper output, not model-error coverage.
        left_cost (float | None): Same announcement's left-share cost.
        right_cost (float | None): Same announcement's right-share cost.
        outcome_right (bool): Later settlement, excluded from forecasting and selection predicates.
    """

    round_id: str
    phase: str
    seconds: float
    frame: int | None
    x: float | None
    y: float | None
    eligible: bool
    reason: str
    probability_right: float | None
    rounding_lower: float | None
    rounding_upper: float | None
    left_cost: float | None
    right_cost: float | None
    outcome_right: bool

    def __attrs_post_init__(self) -> None:
        """
        Preserve explicit missing data while rejecting malformed causal or numerical evidence.

        Returns:
            None: Validates stored forecasts, availability and later labels without creating missing values.

        Raises:
            ValueError: If any identity, number, flag or probability ordering is invalid.
        """
        values = (
            self.seconds,
            self.x,
            self.y,
            self.probability_right,
            self.rounding_lower,
            self.rounding_upper,
            self.left_cost,
            self.right_cost,
        )
        probabilities = (self.probability_right, self.rounding_lower, self.rounding_upper, self.left_cost, self.right_cost)
        if (
            not self.round_id
            or self.phase not in {"calibration", "selection", "confirmation"}
            or type(self.eligible) is not bool
            or type(self.outcome_right) is not bool
            or not self.reason
            or self.frame is not None
            and (type(self.frame) is not int or self.frame < 0)
            or any(value is not None and (type(value) not in {float, int} or not math.isfinite(value)) for value in values)
            or any(value is not None and not 0 <= value <= 1 for value in probabilities)
            or self.eligible
            and (self.frame is None or any(value is None for value in values))
            or self.probability_right is not None
            and (
                self.rounding_lower is None
                or self.rounding_upper is None
                or not self.rounding_lower <= self.probability_right <= self.rounding_upper
            )
        ):
            raise ValueError("Opportunity entries require finite actual observations and explicit missing/closed states")


@frozen
class CalibrationBin:
    """
    Estimate a first-crossing cohort frequency from one observation per independent drop and cutoff.

    Attributes:
        key (str): Fixed time, scope and stratum identity.
        seconds (float): Fixed nominal entry time.
        scope (str): Probability or coarse spatial grouping.
        index (int): Declared stratum index.
        drops (int): Independent open-market calibration drops.
        right_wins (int): Observed right outcomes.
        mean_prediction (float | None): Mean frozen NN forecast in this group.
        frequency (float | None): Observed right-outcome frequency.
        lower (float): Pointwise exact Clopper-Pearson lower frequency limit.
        upper (float): Pointwise upper limit.
        simultaneous_lower (float): Lower limit with error divided over the full declared family.
        simultaneous_upper (float): Corresponding family-adjusted upper limit.
    """

    key: str
    seconds: float
    scope: str
    index: int
    drops: int
    right_wins: int
    mean_prediction: float | None
    frequency: float | None
    lower: float
    upper: float
    simultaneous_lower: float
    simultaneous_upper: float


@frozen
class PolicySpec:
    """
    Describe one predeclared paper policy without implying live deployment.

    Attributes:
        key (str): Stable candidate or control identity.
        scope (str): Raw NN control, probability calibration, or spatial calibration.
        confidence (str): Pointwise or simultaneous calibration-frequency limits.
        margin (float): Additional per-share execution-cost reserve used for screening and exposure checks.
        exposure_fraction (float): Largest quoted loss relative to current paper cash.
    """

    key: str
    scope: str
    confidence: str
    margin: float
    exposure_fraction: float


@frozen
class PolicyArtifact:
    """
    Freeze a selected advisory policy and its development-only evidence before confirmation evaluation.

    Attributes:
        format (str): Portable non-executable artifact contract.
        settings (OpportunitySettings): Complete declared ownership and decision contract.
        policy (PolicySpec): Selected screening and exposure choices.
        calibration (tuple[CalibrationBin, ...]): Calibration-only group-frequency estimates.
        model_sha256 (str): Exact unchanged portable NN bytes.
        development_sha256 (str): Canonical calibration/selection entries; confirmation labels cannot alter it.
        source_revision (str): Exact committed implementation used by this experiment.
        frozen_utc (str): Actual freeze time before confirmation policy outcomes are computed.
        selection_eligible (bool): Minimum trade support and selection drawdown gate hold.
        advisory_only (bool): Always true; this artifact does not modify live automation.
    """

    format: str
    settings: OpportunitySettings
    policy: PolicySpec
    calibration: tuple[CalibrationBin, ...]
    model_sha256: str
    development_sha256: str
    source_revision: str
    frozen_utc: str
    selection_eligible: bool
    advisory_only: bool = True


@frozen
class WealthStep:
    """
    Retain one paper decision and later settlement per independent drop.

    Attributes:
        round_id (str): Source identity in actual capture order.
        frame (int | None): Matched entry announcement, absent without a crossing.
        side (Literal["left", "right"] | None): One chosen hypothetical share or abstention.
        cost (float | None): Observed quoted cost, absent for abstention; the reserve is not an observed charge.
        screen_edge (float | None): Chosen screening score minus stressed cost.
        net_points (float): One-point payout minus the observed quote, or zero for abstention.
        won (bool | None): Settled hypothetical outcome, absent for abstention.
        cash (float): Paper cash after this independent drop settles.
        drawdown (float): Fraction below the running paper-cash peak.
    """

    round_id: str
    frame: int | None
    side: Literal["left", "right"] | None
    cost: float | None
    screen_edge: float | None
    net_points: float
    won: bool | None
    cash: float
    drawdown: float


@frozen
class PolicyResult:
    """
    Summarize a complete matched paper path, including all abstaining drops.

    Attributes:
        phase (str): Selection or confirmation ownership.
        seconds (float): Separate nominal entry scenario.
        policy (PolicySpec): Fixed decision and sizing rule.
        rounds (int): Every assigned independent drop, including unavailable entry states.
        eligible (int): Actually open, available matched entries.
        trades (int): Hypothetical one-share purchases.
        wins (int): Winning hypothetical shares.
        spent_points (float): Total observed quoted outlay; the execution reserve only screens decisions.
        net_points (float): Sum of later paper payouts minus outlay.
        mean_per_round (float): Net divided by every assigned drop, including abstentions.
        mean_per_trade (float | None): Net divided by trades, unavailable without trades.
        final_points (float): Ending paper cash.
        log_growth (float | None): Log terminal/start ratio, unavailable after any zero-cash point.
        maximum_drawdown (float): Largest observed decline from the running peak.
        steps (tuple[WealthStep, ...]): Original ordered decisions and settlements.
    """

    phase: str
    seconds: float
    policy: PolicySpec
    rounds: int
    eligible: int
    trades: int
    wins: int
    spent_points: float
    net_points: float
    mean_per_round: float
    mean_per_trade: float | None
    final_points: float
    log_growth: float | None
    maximum_drawdown: float
    steps: tuple[WealthStep, ...]


@frozen
class PriceCell:
    """
    Describe public prices with equal weight per development drop's first visit to a map cell.

    Attributes:
        column (int): Fine map column.
        row (int): Fine map row.
        drops (int): Independent development drops visiting while the market was open.
        left_price (float): Mean displayed marginal left price.
        right_price (float): Mean displayed marginal right price.
        left_cost (float | None): Mean executable left cost, absent without supplied costs.
        right_cost (float | None): Corresponding mean right cost.
        cost_drops (int): Independent visits with both executable costs present.
    """

    column: int
    row: int
    drops: int
    left_price: float
    right_price: float
    left_cost: float | None
    right_cost: float | None
    cost_drops: int


@frozen
class PriorityCell:
    """
    Retain calibration-only local decision sensitivity and explicitly unsupported regions.

    Attributes:
        column (int): Fine board column.
        row (int): Fine board row.
        drops (int): Independent primary-entry calibration drops in this cell.
        supported_drops (int): Entries with enough calibration support under the selected policy.
        mean_raw_edge (float | None): Mean best raw NN edge at observed quotes.
        mean_screen_edge (float | None): Mean best combined screening edge at stressed quotes.
        mean_frequency_width (float | None): Mean selected cohort-frequency interval width.
        mean_rounding_width (float | None): Mean separate NN coordinate-sensitivity width.
        sensitivity (float | None): Frequency-weighted interval/price crossing proxy, not expected information value.
        reason (str): Supported or explicit additional-independent-data requirement.
    """

    column: int
    row: int
    drops: int
    supported_drops: int
    mean_raw_edge: float | None
    mean_screen_edge: float | None
    mean_frequency_width: float | None
    mean_rounding_width: float | None
    sensitivity: float | None
    reason: str


@frozen
class OpportunityReport:
    """
    Bind frozen development choices to a separate later confirmation and descriptive board maps.

    Attributes:
        format (str): Closed report contract version.
        settings (OpportunitySettings): Predeclared experiment.
        source_revision (str): Original committed implementation.
        runtime_sha256 (dict[str, str]): Consumed source files and portable model digests.
        runtime_versions (dict[str, str]): Actual interpreter/library/platform evidence without host paths.
        inputs_sha256 (dict[str, str]): Portable labels bound to exact admitted original input bytes.
        partitions (dict[str, tuple[str, ...]]): Independent ordered whole-drop ownership.
        excluded_partial (int): Incomplete source rounds omitted before cohort assignment.
        entries (tuple[Entry, ...]): Every drop/cutoff, including explicit unavailable states.
        calibration (tuple[CalibrationBin, ...]): Calibration-only frequency limits.
        selection (tuple[PolicyResult, ...]): Complete declared candidate grid at the primary entry.
        confirmation (tuple[PolicyResult, ...]): Frozen chosen policy and matched raw controls at each cutoff.
        selected (PolicySpec): Frozen advisory choice.
        policy_sha256 (str): Exact pre-confirmation artifact bytes.
        selection_eligible (bool): Selection trade-count and drawdown requirements.
        paired_gain (float | None): Mean candidate-minus-current quoted profit per confirmation drop.
        paired_interval (tuple[float, float] | None): Paired drop bootstrap interval, conditional on observed paper decisions.
        bounded_gain_interval (tuple[float, float]): Fixed-look Hoeffding-Azuma interval for mean conditional quoted-profit gain.
        qualifies (bool): Every declared independent comparison gate passes.
        reasons (tuple[str, ...]): Explicit failed gates, including missing support.
        prices (tuple[PriceCell, ...]): Development-only first-visit price map.
        priorities (tuple[PriorityCell, ...]): Calibration-only advisory targeting weights.
        data_sha256 (dict[str, str]): Exported numerical inputs and policy, excluding figures and this self-referential report.
    """

    format: str
    settings: OpportunitySettings
    source_revision: str
    runtime_sha256: dict[str, str]
    runtime_versions: dict[str, str]
    inputs_sha256: dict[str, str]
    partitions: dict[str, tuple[str, ...]]
    excluded_partial: int
    entries: tuple[Entry, ...]
    calibration: tuple[CalibrationBin, ...]
    selection: tuple[PolicyResult, ...]
    confirmation: tuple[PolicyResult, ...]
    selected: PolicySpec
    policy_sha256: str
    selection_eligible: bool
    paired_gain: float | None
    paired_interval: tuple[float, float] | None
    bounded_gain_interval: tuple[float, float]
    qualifies: bool
    reasons: tuple[str, ...]
    prices: tuple[PriceCell, ...]
    priorities: tuple[PriorityCell, ...]
    data_sha256: dict[str, str]
