"""
Define scored forecasts, matched cohorts, and empirical Brier reports.
"""

from __future__ import annotations

import math

from attrs import frozen

from bouncemarket.studies.uncertainty import SamplingInterval

__all__ = [
    "ScoredForecast",
    "ForecastSeries",
    "BrierComponents",
    "BrierPoint",
    "BrierCurve",
    "BrierStudy",
    "BrierPointIntervals",
    "BrierCurveIntervals",
    "BrierReport",
]


@frozen
class ScoredForecast:
    """
    Bind one issued probability to its independent drop and eventual binary result.

    Attributes:
        round_id (str): Collector-owned identity, distinct from a player credential.
        frame (int): Last observed frame admitted to this forecast.
        seconds (float): Observed motion time since launch, in seconds.
        probability_right (float): Original unrounded probability of landing right.
        outcome (int): Published result, one for right and zero for left.
    """

    round_id: str
    frame: int
    seconds: float
    probability_right: float
    outcome: int

    def __attrs_post_init__(self) -> None:
        """
        Reject coercible nonnumbers and unsupported forecast coordinates.

        Returns:
            None: All fields satisfy the binary scoring contract.

        Raises:
            ValueError: If the identity, frame, time, probability, or result is invalid.
        """
        if (
            not isinstance(self.round_id, str)
            or not 1 <= len(self.round_id) <= 256
            or type(self.frame) is not int
            or self.frame < 0
            or type(self.seconds) not in (int, float)
            or not math.isfinite(self.seconds)
            or self.seconds < 0
            or type(self.probability_right) not in (int, float)
            or not math.isfinite(self.probability_right)
            or not 0 <= self.probability_right <= 1
            or type(self.outcome) is not int
            or self.outcome not in (0, 1)
        ):
            raise ValueError("Use a nonempty round identity, finite nonnegative coordinates, and actual binary forecast numbers")


@frozen
class ForecastSeries:
    """
    Keep one fixed method's forecasts and their evaluation provenance together.

    Attributes:
        label (str): Short method name used consistently across the three panels.
        forecasts (tuple[ScoredForecast, ...]): Settled forecasts; repeated prefixes remain within their original drop.
        mode (str): Whether the probabilities were committed online or replayed retrospectively.
    """

    label: str
    forecasts: tuple[ScoredForecast, ...]
    mode: str


@frozen
class BrierComponents:
    """
    Retain the exact empirical Murphy decomposition and its sample support.

    Attributes:
        rounds (int): Independent outcomes, with one forecast per drop.
        probability_groups (int): Distinct issued or explicitly rounded probabilities.
        singleton_groups (int): Probability groups supported by only one outcome.
        reliability (float): Weighted squared calibration error; smaller is better.
        resolution (float): Between-group outcome variance; larger reduces the score.
        uncertainty (float): Outcome base rate multiplied by one minus that rate.
        brier_score (float): Score of the probabilities actually decomposed.
        raw_brier_score (float): Score of the original probabilities before optional rounding.
    """

    rounds: int
    probability_groups: int
    singleton_groups: int
    reliability: float
    resolution: float
    uncertainty: float
    brier_score: float
    raw_brier_score: float


@frozen
class BrierPoint:
    """
    Retain one matched-time cross section without counting prefixes as new drops.

    Attributes:
        seconds (float): Shared observed motion-time cutoff after launch.
        components (BrierComponents): Exact terms for the common drop cohort.
        selected_frames (tuple[int, ...]): Actual forecast frames in the study's round order.
        maximum_age_seconds (float): Largest elapsed gap from a selected forecast to this cutoff.
        forecasts (tuple[ScoredForecast, ...]): Actual one-per-drop selected predictions; empty for legacy reports without this evidence.
    """

    seconds: float
    components: BrierComponents
    selected_frames: tuple[int, ...]
    maximum_age_seconds: float
    forecasts: tuple[ScoredForecast, ...] = ()


@frozen
class BrierCurve:
    """
    Preserve a method's measurements and immutable forecast-content binding.

    Attributes:
        label (str): Method label.
        mode (str): Online commitment or retrospective replay provenance.
        forecast_sha256 (str): Digest of canonical scored forecast records.
        points (tuple[BrierPoint, ...]): Shared-time empirical decompositions.
    """

    label: str
    mode: str
    forecast_sha256: str
    points: tuple[BrierPoint, ...]


@frozen
class BrierStudy:
    """
    Own the common cohort, alignment rule, and every method's decomposition.

    Attributes:
        round_ids (tuple[str, ...]): Same ordered independent drops used by every method and time point.
        probability_decimals (int | None): None preserves issued probabilities; otherwise decomposes rounded probabilities.
        time_step (float): Requested spacing between shared motion-time checkpoints.
        curves (tuple[BrierCurve, ...]): Per-method measurements with identical cutoffs and labels.
        missing_reason (str | None): Explanation for an empty shared cohort or time interval.
    """

    round_ids: tuple[str, ...]
    probability_decimals: int | None
    time_step: float
    curves: tuple[BrierCurve, ...]
    missing_reason: str | None = None


@frozen
class BrierPointIntervals:
    """
    Retain separately computed sampling intervals for the empirical decomposition terms at one cutoff.

    Attributes:
        seconds (float): Shared observed motion-time cutoff.
        reliability (SamplingInterval): Independent-drop 95 percent bootstrap interval for empirical reliability.
        resolution (SamplingInterval): Corresponding resolution interval.
        uncertainty (SamplingInterval): Corresponding outcome-mix interval.
        brier_score (SamplingInterval): Corresponding decomposed Brier interval.
    """

    seconds: float
    reliability: SamplingInterval
    resolution: SamplingInterval
    uncertainty: SamplingInterval
    brier_score: SamplingInterval


@frozen
class BrierCurveIntervals:
    """
    Bind a method label to pointwise independent-drop sampling evidence.

    Attributes:
        label (str): Original fixed-method label.
        points (tuple[BrierPointIntervals, ...]): Frame-aligned sampling intervals, with missing evidence explicit.
    """

    label: str
    points: tuple[BrierPointIntervals, ...]


@frozen
class BrierReport:
    """
    Bind the named measurements to their mathematical and artifact provenance.

    Attributes:
        study (BrierStudy): Matched empirical measurements and actual frame selections.
        identity (str): Sign convention used for reconstruction.
        grouping (str): Exact issued-probability or explicitly rounded scoring rule.
        alignment (str): Causal fixed-cohort time selection rule.
        interpretation (str): Small-sample and singleton-group interpretation limits.
        reference (str): Primary methodological reference.
        source_sha256 (tuple[str, ...]): Input report/model bytes or canonical dataset fingerprints.
        renderer_inputs (dict[str, str]): Named source/helper/palette digests.
        artifacts (dict[str, str]): Generated image names and their byte digests.
        sampling_intervals (tuple[BrierCurveIntervals, ...]): Pointwise independent-drop bootstrap evidence, absent in legacy reports.
    """

    study: BrierStudy
    identity: str
    grouping: str
    alignment: str
    interpretation: str
    reference: str
    source_sha256: tuple[str, ...]
    renderer_inputs: dict[str, str]
    artifacts: dict[str, str]
    sampling_intervals: tuple[BrierCurveIntervals, ...] = ()
