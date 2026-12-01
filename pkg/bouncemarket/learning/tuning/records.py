"""
Define immutable tuning controls, investor objectives and bounded shadow-evidence contracts.
"""

from __future__ import annotations

import math

from attrs import field, frozen

from bouncemarket.game.purchase import PurchasePolicy

__all__ = [
    "PolicyParameters",
    "ParameterBounds",
    "ObjectiveSettings",
    "SearchSettings",
    "TunerSettings",
    "TuningQuote",
    "QuoteRound",
    "PaperState",
    "PaperStep",
    "PortfolioScore",
    "ReplayPath",
    "SurrogateWeights",
    "TrainingPoint",
    "TuningProposal",
]


@frozen
class PolicyParameters:
    """
    Carry the five tunable filters separately from immutable authorization limits.

    Attributes:
        min_win_probability (float): Minimum modeled probability for the selected side.
        min_edge (float): Minimum modeled probability minus observed one-share quote.
        max_share_price (float): Observed quote ceiling, without constraining a server fill.
        bet_interval (float): Cooldown after purchase completion, in seconds.
        min_bet_points (float): Observed quote floor, no greater than the ceiling.
    """

    min_win_probability: float = 0.0
    min_edge: float = 0.05
    max_share_price: float = 1.0
    bet_interval: float = 0.0
    min_bet_points: float = 0.0

    def __attrs_post_init__(self) -> None:
        """
        Preserve existing buyer domains without accepting nonfinite economic controls.

        Returns:
            None: Validates filters through the buyer's shared immutable contract.

        Raises:
            ValueError: If any filter or edge is invalid.
        """
        self.purchase_policy(1)
        if not math.isfinite(self.min_edge) or not 0 < self.min_edge < 1:
            raise ValueError("A tuning edge must be finite, positive and below one")

    def purchase_policy(self, shares_per_round: int, *, min_points_per_round: float = 0.0) -> PurchasePolicy:
        """
        Compose current filters with the fixed per-drop attempt cap and spending target.

        Args:
            shares_per_round (int): Explicit authorization that the tuner never increases.
            min_points_per_round (float): Fixed caller-owned spending target, outside the tunable control vector.

        Returns:
            PurchasePolicy: Existing buyer controls with this cap and the current filters.
        """
        return PurchasePolicy(
            shares_per_round, self.bet_interval, self.max_share_price, self.min_win_probability, self.min_bet_points, min_points_per_round
        )

    def values(self) -> tuple[float, ...]:
        """
        Return the stable neural input order without reading ambient configuration.

        Returns:
            tuple[float, ...]: Probability, edge, ceiling, interval and floor.
        """
        return (self.min_win_probability, self.min_edge, self.max_share_price, self.bet_interval, self.min_bet_points)


@frozen
class ParameterBounds:
    """
    Bound search around actual starting settings while retaining valid existing price and cooldown inputs.

    Attributes:
        price_ceiling (float): Largest searchable observed quote filter.
        interval_ceiling (float): Largest searchable cooldown in seconds.
    """

    price_ceiling: float
    interval_ceiling: float

    def __attrs_post_init__(self) -> None:
        """
        Reject degenerate or nonfinite coordinate scales.

        Returns:
            None: Requires positive finite scales.

        Raises:
            ValueError: If a scale is invalid.
        """
        if any(not math.isfinite(value) or value <= 0 for value in (self.price_ceiling, self.interval_ceiling)):
            raise ValueError("Tuning bounds require positive finite price and cooldown scales")

    @classmethod
    def from_start(cls, start: PolicyParameters) -> ParameterBounds:
        """
        Include every starting value in a fixed, documented bounded search domain.

        Args:
            start (PolicyParameters): Exact CLI starting settings.

        Returns:
            ParameterBounds: Unit-payout price scale and ten-second cooldown scale, expanded only to retain a larger start.
        """
        return cls(max(1.0, start.max_share_price), max(10.0, start.bet_interval))

    def encode(self, value: PolicyParameters) -> tuple[float, ...]:
        """
        Normalize a valid parameter vector without changing its starting values.

        Args:
            value (PolicyParameters): Parameters contained within this declared domain.

        Returns:
            tuple[float, ...]: Five neural coordinates between zero and one.

        Raises:
            ValueError: If the parameters fall outside the declared domain.
        """
        result = (
            value.min_win_probability,
            value.min_edge,
            value.max_share_price / self.price_ceiling,
            value.bet_interval / self.interval_ceiling,
            value.min_bet_points / self.price_ceiling,
        )
        if any(not 0 <= item <= 1 for item in result):
            raise ValueError("Tuning coordinates must remain inside their original declared bounds")
        return result

    def decode(self, values: tuple[float, ...]) -> PolicyParameters:
        """
        Project a five-coordinate neural proposal onto supported filter domains.

        Args:
            values (tuple[float, ...]): Five finite coordinates in stable parameter order.

        Returns:
            PolicyParameters: Valid filters with floor no greater than ceiling and a strictly positive edge.

        Raises:
            ValueError: If coordinate count or finiteness is invalid.
        """
        if len(values) != 5 or any(not math.isfinite(value) for value in values):
            raise ValueError("A tuning proposal requires exactly five finite coordinates")
        p, edge, price, interval, floor = (min(1.0, max(0.0, value)) for value in values)
        return PolicyParameters(
            p,
            min(math.nextafter(1.0, 0.0), max(math.nextafter(0.0, 1.0), edge)),
            price * self.price_ceiling,
            interval * self.interval_ceiling,
            min(floor, price) * self.price_ceiling,
        )


@frozen
class ObjectiveSettings:
    """
    Declare the investor loss and its explicitly hypothetical execution basis.

    Attributes:
        initial_points (float): Allocated starting shadow capital, distinct from an actual account balance.
        drawdown_weight (float): Weight on squared maximum peak-to-trough fractional drawdown.
        downside_weight (float): Weight on mean squared negative one-drop capital returns.
        cost_reserve (float): Added hypothetical per-share cost, capped at the one-point payout contract.
        completion_delay (float): Hypothetical delay after an entry before its cooldown starts, in seconds.
        maximum_drawdown (float): Largest observed validation drawdown allowed for a proposal.
    """

    initial_points: float = 10.0
    drawdown_weight: float = 0.1
    downside_weight: float = 1.0
    cost_reserve: float = 0.02
    completion_delay: float = 0.05
    maximum_drawdown: float = 0.2

    def __attrs_post_init__(self) -> None:
        """
        Validate finite dimensionless penalties and bounded stated execution stress.

        Returns:
            None: Rejects unsupported capital, penalties and stress assumptions.

        Raises:
            ValueError: If an objective input is invalid.
        """
        if (
            any(
                not math.isfinite(value)
                for value in (
                    self.initial_points,
                    self.drawdown_weight,
                    self.downside_weight,
                    self.cost_reserve,
                    self.completion_delay,
                    self.maximum_drawdown,
                )
            )
            or not 1 <= self.initial_points <= 1000000
            or not 0 <= self.drawdown_weight <= 100
            or not 0 <= self.downside_weight <= 100
            or not 0 <= self.cost_reserve <= 0.25
            or not 0 <= self.completion_delay <= 1
            or not 0 < self.maximum_drawdown < 1
        ):
            raise ValueError("Use finite shadow capital, bounded loss weights and explicit cost/delay stress")


@frozen
class SearchSettings:
    """
    Bound one runtime neural fit and its independent historical validation suffix.

    Attributes:
        window (int): Maximum completed independent drops retained per model revision.
        warmup (int): Completed drops required before the first proposal.
        validation (int): Latest whole drops excluded from surrogate fitting.
        every (int): Completed new drops between proposals.
        probes (int): Maximum exact training evaluations in one fit.
        epochs (int): Bounded surrogate optimizer steps.
        gradient_steps (int): Bounded projected input-search steps.
        trust_radius (float): Largest coordinate movement from the current controls in one proposal.
        seed (int): Explicit reproducibility seed.
    """

    window: int = 40
    warmup: int = 12
    validation: int = 4
    every: int = 4
    probes: int = 32
    epochs: int = 80
    gradient_steps: int = 32
    trust_radius: float = 0.2
    seed: int = 7

    def __attrs_post_init__(self) -> None:
        """
        Reject unbounded work or an empty fitting/validation split.

        Returns:
            None: Confirms bounded numerical workload and independent-drop ownership.

        Raises:
            ValueError: If a workload or split is unsupported.
        """
        counts = (self.window, self.warmup, self.validation, self.every, self.probes, self.epochs, self.gradient_steps, self.seed)
        if (
            any(type(value) is not int for value in counts)
            or not 8 <= self.window <= 128
            or not 6 <= self.warmup <= self.window
            or not 2 <= self.validation <= self.warmup - 4
            or not 1 <= self.every <= 64
            or not 16 <= self.probes <= 128
            or not 1 <= self.epochs <= 500
            or not 1 <= self.gradient_steps <= 128
            or not math.isfinite(self.trust_radius)
            or not 0 < self.trust_radius <= 0.5
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError("Use a bounded neural search with separate training and validation drops")


@frozen
class TunerSettings:
    """
    Group economic responsibility separately from optimizer workload.

    Attributes:
        objective (ObjectiveSettings): Financial loss and hypothetical execution assumptions.
        search (SearchSettings): Bounded fitting and proposal cadence.
    """

    objective: ObjectiveSettings = field(factory=ObjectiveSettings)
    search: SearchSettings = field(factory=SearchSettings)


@frozen
class TuningQuote:
    """
    Retain one causal public announcement without player or account payloads.

    Attributes:
        frame (int): Actual announced frame within its independent drop.
        seconds (float): Capture-relative receipt time, not motion time.
        left_probability (float): Issued modeled left win probability.
        right_probability (float): Issued modeled right win probability.
        left_cost (float | None): Original executable left quote, absent when unavailable.
        right_cost (float | None): Original executable right quote.
        betting_open (bool): Actual public admission state.
    """

    frame: int
    seconds: float
    left_probability: float
    right_probability: float
    left_cost: float | None
    right_cost: float | None
    betting_open: bool

    def __attrs_post_init__(self) -> None:
        """
        Reject malformed probabilities, clocks and public quote fields without coercion.

        Returns:
            None: Preserves explicit missing costs and actual boolean admission.

        Raises:
            ValueError: If any public field is malformed.
        """
        if (
            type(self.frame) is not int
            or self.frame < 0
            or not math.isfinite(self.seconds)
            or self.seconds < 0
            or type(self.betting_open) is not bool
            or any(
                value is not None and (not math.isfinite(value) or not 0 <= value <= 1)
                for value in (
                    self.left_probability,
                    self.right_probability,
                    self.left_cost,
                    self.right_cost,
                )
            )
        ):
            raise ValueError("Tuning quotes require actual frames, finite receipt times and unit-payout probabilities/costs")


@frozen
class QuoteRound:
    """
    Bind complete independent motion to causal quotes and a later settlement.

    Attributes:
        round_id (str): Collector-generated independent drop identity.
        motion_sha256 (str): Canonical source-motion digest, excluding its label.
        model_sha256 (str): One frozen issuing forecast revision for this drop.
        quotes (tuple[TuningQuote, ...]): Original chronological announcements.
        outcome_right (bool): Later result, unavailable to the actual entry predicates.
    """

    round_id: str
    motion_sha256: str
    model_sha256: str
    quotes: tuple[TuningQuote, ...]
    outcome_right: bool

    def __attrs_post_init__(self) -> None:
        """
        Require one bounded chronological model-scoped drop.

        Returns:
            None: Confirms source identity, chronology and explicit settlement.

        Raises:
            ValueError: If ownership, chronology or bounds are invalid.
        """
        if (
            not self.round_id
            or not self.motion_sha256
            or not self.model_sha256
            or not 1 <= len(self.quotes) <= 2048
            or type(self.outcome_right) is not bool
            or any(
                right.frame < left.frame or right.seconds < left.seconds for left, right in zip(self.quotes, self.quotes[1:], strict=False)
            )
        ):
            raise ValueError("Tuning history requires a bounded chronological independent drop with one model revision")


@frozen
class PaperState:
    """
    Own sequential shadow capital, run reservations and completion-time cooldown.

    Attributes:
        cash (float): Available capital after earlier settlements.
        peak (float): Largest settled shadow capital.
        reserved (int): Cumulative one-point attempt reservations, never replenished by wins.
        last_finished (float | None): Previous hypothetical purchase completion time in this capture.
        ruined (bool): Whether capital reached zero; later paper purchases remain disabled.
    """

    cash: float
    peak: float
    reserved: int = 0
    last_finished: float | None = None
    ruined: bool = False


@frozen
class PaperStep:
    """
    Retain one precommitted control vector and its later independent-drop settlement.

    Attributes:
        round_id (str): Independent observed drop.
        parameters (PolicyParameters): Controls fixed before this drop's first announcement.
        trades (int): Hypothetical single-share entries on fresh frames.
        spent (float): Stressed hypothetical costs.
        payout (int): Winning one-point payouts.
        net (float): Payout minus stressed costs.
        cash (float): Capital after settlement.
        drawdown (float): Fraction below the running settled peak.
        return_fraction (float): Net divided by capital entering this drop.
    """

    round_id: str
    parameters: PolicyParameters
    trades: int
    spent: float
    payout: int
    net: float
    cash: float
    drawdown: float
    return_fraction: float


@frozen
class PortfolioScore:
    """
    Separate investor utility, capital return and return on spent points.

    Attributes:
        rounds (int): All assigned independent drops, including abstentions.
        trades (int): Hypothetical single-share purchases.
        spent (float): Complete stressed quoted outlay.
        net (float): Sum of settled hypothetical gains/losses.
        capital_roi (float): Net divided by declared starting capital.
        return_on_cost (float | None): Net divided by positive outlay; absent for zero outlay.
        mean_log_growth (float | None): Mean log wealth ratio, absent after ruin.
        maximum_drawdown (float): Largest observed peak-to-trough fractional loss.
        downside_mean (float): Mean squared negative one-drop capital return.
        loss (float | None): Negative mean log growth plus declared risk penalties, absent after ruin.
        ruined (bool): Whether capital reached zero at any observed point.
        minimum_spending_shortfall (float): Sum of each drop's unmet spending target, without credit for excess spending elsewhere.
    """

    rounds: int
    trades: int
    spent: float
    net: float
    capital_roi: float
    return_on_cost: float | None
    mean_log_growth: float | None
    maximum_drawdown: float
    downside_mean: float
    loss: float | None
    ruined: bool
    minimum_spending_shortfall: float = 0.0


@frozen
class ReplayPath:
    """
    Retain a full shadow path and its final owned state.

    Attributes:
        score (PortfolioScore): Investor objective with both return denominators.
        steps (tuple[PaperStep, ...]): One entry per assigned independent drop.
        state (PaperState): Final reservations, capital and cooldown.
    """

    score: PortfolioScore
    steps: tuple[PaperStep, ...]
    state: PaperState


@frozen
class SurrogateWeights:
    """
    Export non-executable CPU neural parameters without serializing a Python object.

    Attributes:
        hidden_weights (tuple[tuple[float, ...], ...]): Five-input, sixteen-unit hidden weights.
        hidden_bias (tuple[float, ...]): Hidden offsets.
        output_weights (tuple[float, ...]): Scalar loss readout.
        output_bias (float): Scalar output offset.
    """

    hidden_weights: tuple[tuple[float, ...], ...]
    hidden_bias: tuple[float, ...]
    output_weights: tuple[float, ...]
    output_bias: float

    def __attrs_post_init__(self) -> None:
        """
        Require the finite portable five-sixteen-one numerical contract.

        Returns:
            None: Validates every parameter shape and numerical value.

        Raises:
            ValueError: If a dimension or parameter is invalid.
        """
        if (
            len(self.hidden_weights) != 16
            or any(len(row) != 5 for row in self.hidden_weights)
            or len(self.hidden_bias) != 16
            or len(self.output_weights) != 16
            or any(
                not math.isfinite(value)
                for value in (
                    *(value for row in self.hidden_weights for value in row),
                    *self.hidden_bias,
                    *self.output_weights,
                    self.output_bias,
                )
            )
        ):
            raise ValueError("Portable surrogate weights must be finite and match the five-sixteen-one architecture")


@frozen
class TrainingPoint:
    """
    Bind one sampled control vector to an exact training-prefix economic score.

    Attributes:
        parameters (PolicyParameters): Bounded sampled controls.
        score (PortfolioScore): Exact chronological shadow replay, without validation labels.
    """

    parameters: PolicyParameters
    score: PortfolioScore


@frozen
class TuningProposal:
    """
    Freeze one bounded neural proposal and its separately checked historical validation evidence.

    Attributes:
        generation (int): Monotonic runtime request identity.
        model_sha256 (str): Forecast revision used by every admitted drop.
        round_ids (tuple[str, ...]): Exact chronological training and validation ownership.
        validation_ids (tuple[str, ...]): Held-out historical suffix, excluded from surrogate fitting.
        incumbent (PolicyParameters): Current controls at request time.
        proposed (PolicyParameters): Best candidate considered before the adoption gate.
        selected (PolicyParameters): Candidate or unchanged incumbent.
        reference (PortfolioScore): Incumbent's exact validation score.
        validation (PortfolioScore): Candidate's exact validation score.
        accepted (bool): Strict validation-loss improvement, the drawdown limit and nonincreasing spending shortfall all hold.
        reason (str): Explicit acceptance or abstention explanation.
        training (tuple[TrainingPoint, ...]): Every exact training probe and score.
        weights (SurrogateWeights | None): Learned secondary network, absent for the non-neural search control.
        fit_mse (float | None): Final standardized regression loss, absent for the non-neural control.
        target_center (float | None): Training-only target mean used to restore economic loss units.
        target_scale (float | None): Training-only target scale, bounded away from zero.
        min_points_per_round (float): Immutable spending target used by every probe and validation replay.
    """

    generation: int
    model_sha256: str
    round_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    incumbent: PolicyParameters
    proposed: PolicyParameters
    selected: PolicyParameters
    reference: PortfolioScore
    validation: PortfolioScore
    accepted: bool
    reason: str
    training: tuple[TrainingPoint, ...]
    weights: SurrogateWeights | None
    fit_mse: float | None
    target_center: float | None
    target_scale: float | None
    min_points_per_round: float = 0.0
