"""
Declare replayable launch-boundary settings and independent-drop evidence.
"""

from __future__ import annotations

import math
from typing import Literal

from attrs import frozen

from bouncemarket.physics.server.mesh_records import MeshForecast, MeshReadout
from bouncemarket.studies.necessity.records import SourceBinding

__all__ = [
    "BoundarySettings",
    "BoundaryObservation",
    "BoundaryMetric",
    "BoundaryGain",
    "LaunchSample",
    "LaunchMap",
    "Sensitivity",
    "BoundaryReport",
]


@frozen
class BoundarySettings:
    """
    Predeclare the primary comparison, runtime grid and illustration selection.

    Attributes:
        times (tuple[float, ...]): Increasing causal cutoff seconds; each budget has its own continuing posterior.
        budgets (tuple[float, ...]): Increasing cooperative per-update runtime allowances in seconds.
        primary_seconds (float): Sole primary observation cutoff.
        primary_budget (float): Sole primary runtime comparison.
        slack_seconds (float): Small declared quantum and summary allowance, included in close eligibility.
        total_seconds (float): Maximum complete numerical study duration.
        map_seconds (float): Prefix used to filter diagnostic launches independently of test outcomes.
        map_points (int): Evenly spaced diagnostic probes, including both bracketing endpoints.
        map_levels (int): Maximum initial view plus nested opposite-side zooms.
        map_drops (int): First validation drops in retained order, selected without test outcomes.
        seed (int): Explicit independent-drop bootstrap seed.
    """

    times: tuple[float, ...] = (0.5, 1.0, 2.0)
    budgets: tuple[float, ...] = (0.025, 0.1, 0.25)
    primary_seconds: float = 1.0
    primary_budget: float = 0.1
    slack_seconds: float = 0.005
    total_seconds: float = 300.0
    map_seconds: float = 0.5
    map_points: int = 65
    map_levels: int = 4
    map_drops: int = 3
    seed: int = 7

    def __attrs_post_init__(self) -> None:
        """
        Reject unbounded grids and a primary comparison absent from the declared experiment.

        Returns:
            None: Validates all choices before reading outcomes or executing simulations.

        Raises:
            ValueError: If settings exceed the supported finite domain.
        """
        if (
            not 1 <= len(self.times) <= 8
            or not 1 <= len(self.budgets) <= 5
            or tuple(sorted(set(self.times))) != self.times
            or tuple(sorted(set(self.budgets))) != self.budgets
            or any(not math.isfinite(value) or not 0 < value <= 30 for value in self.times)
            or any(not math.isfinite(value) or not 0.001 <= value <= 1 for value in self.budgets)
            or self.primary_seconds not in self.times
            or self.primary_budget not in self.budgets
            or not math.isfinite(self.slack_seconds)
            or not 0 <= self.slack_seconds <= 0.05
            or not math.isfinite(self.total_seconds)
            or not 1 <= self.total_seconds <= 3600
            or not math.isfinite(self.map_seconds)
            or not 0 <= self.map_seconds <= 10
            or not 9 <= self.map_points <= 257
            or not 1 <= self.map_levels <= 6
            or not 1 <= self.map_drops <= 15
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError("Use bounded ordered cutoff/runtime grids, an included primary comparison and bounded diagnostic settings")


@frozen
class BoundaryObservation:
    """
    Retain both readouts from exactly the same computed posterior.

    Attributes:
        round_id (str): Independent retained test identity.
        seconds (float): Predeclared causal cutoff.
        budget (float): Per-update compute allowance.
        policy (Literal["uniform", "boundary"]): Work-selection strategy.
        eligible (bool): Cutoff plus budget and allowance precedes the modeled close.
        on_time (bool): Measured complete update fits the allowance and modeled close.
        elapsed (float): Measured update plus readout time; zero when ineligible.
        forecast (MeshForecast | None): Conditional formal interval evidence, absent when ineligible.
        readout (MeshReadout | None): Point quadrature including unfinished mass, absent when ineligible.
        outcome (Literal["left", "right"]): Later retained settlement, excluded from predictor inputs.
    """

    round_id: str
    seconds: float
    budget: float
    policy: Literal["uniform", "boundary"]
    eligible: bool
    on_time: bool
    elapsed: float
    forecast: MeshForecast | None
    readout: MeshReadout | None
    outcome: Literal["left", "right"]


@frozen
class BoundaryMetric:
    """
    Score every eligible drop with predeclared neutral fallback for unavailable or late forecasts.

    Attributes:
        method (str): Factorial method key.
        seconds (float): Causal cutoff.
        budget (float): Per-update runtime allowance.
        eligible (int): Independent common eligible drops.
        available (int): On-time nonmissing sampled readouts.
        brier (float | None): Mean Brier on all eligible drops, using neutral fallback.
        available_brier (float | None): Descriptive score on that arm's available subset.
        mean_elapsed (float | None): Mean actual integration plus readout seconds.
        mean_formal_unknown (float | None): Mean unresolved formal interval mass.
        mean_sample_unknown (float | None): Mean unresolved compatible point quadrature.
        mean_starts (float | None): Mean simulated starts, including unfinished ones.
    """

    method: str
    seconds: float
    budget: float
    eligible: int
    available: int
    brier: float | None
    available_brier: float | None
    mean_elapsed: float | None
    mean_formal_unknown: float | None
    mean_sample_unknown: float | None
    mean_starts: float | None


@frozen
class BoundaryGain:
    """
    Preserve paired independent-drop Brier improvements with uncertainty.

    Attributes:
        candidate (str): Strategy whose smaller Brier is counted as a positive gain.
        reference (str): Paired control at the same cutoff and allowance.
        seconds (float): Shared causal cutoff.
        budget (float): Shared compute allowance.
        drops (int): Independent common eligible observations, including neutral fallback.
        gain (float | None): Mean reference-minus-candidate Brier.
        interval (tuple[float, float] | None): Seeded independent-drop percentile 95% bootstrap interval.
    """

    candidate: str
    reference: str
    seconds: float
    budget: float
    drops: int
    gain: float | None
    interval: tuple[float, float] | None


@frozen
class LaunchSample:
    """
    Retain one actual sampled point without assigning its label to unprobed intervals.

    Attributes:
        key (int): Exact 53-bit generator output.
        start_x (float): Canonical source-precision launch.
        prior_mass (float): Midpoint-delimited generator stratum relative to the original rounded-launch bin.
        matching (bool): Whether every admitted rounded prefix position matches.
        outcome (Literal["left", "right"] | None): Simulated terminal side or explicit unlanded state.
        contacts (tuple[tuple[int, str], ...]): Ordered native-step and collider signature.
    """

    key: int
    start_x: float
    prior_mass: float
    matching: bool
    outcome: Literal["left", "right"] | None
    contacts: tuple[tuple[int, str], ...]


@frozen
class LaunchMap:
    """
    Bind one nested initial-x view to its original prior and visible-prefix filter.

    Attributes:
        round_id (str): Validation identity, never a selected test example.
        level (int): Zero-based zoom depth.
        frame (int): Last observed frame used for consistency.
        lower (int): Inclusive original-prior key boundary.
        upper (int): Exclusive original-prior key boundary.
        original_count (int): Complete generator support for the first rounded frame.
        samples (tuple[LaunchSample, ...]): Endpoint-preserving grid with original-prior quadrature;
            missing and contradicted outcomes remain explicit.
    """

    round_id: str
    level: int
    frame: int
    lower: int
    upper: int
    original_count: int
    samples: tuple[LaunchSample, ...]


@frozen
class Sensitivity:
    """
    Measure finite-time separation for a sampled neighboring opposite-side pair.

    Attributes:
        round_id (str): Validation illustration identity.
        left_start (float): Smaller canonical starting x.
        right_start (float): Larger canonical starting x.
        separation (tuple[float, ...]): Euclidean separation at common published frames before either landing.
        first_contact_difference (float | None): Seconds at the first different collider/step signature, if present.
    """

    round_id: str
    left_start: float
    right_start: float
    separation: tuple[float, ...]
    first_contact_difference: float | None


@frozen
class BoundaryReport:
    """
    Retain all inputs and measurements needed for simulation-free rendering.

    Attributes:
        settings (BoundarySettings): Choices fixed before replay.
        created_utc (str): Actual study recording time.
        source_revision (str): Committed implementation used for measurement.
        source_digests (dict[str, str]): Exact package-source and numerical-contract bindings.
        runtime (dict[str, str]): Non-sensitive interpreter and platform evidence.
        cohort_report_sha256 (str): Exact earlier partition report reused retrospectively.
        sources (tuple[SourceBinding, ...]): Copied whole-drop validation/test identities and digests.
        observations (tuple[BoundaryObservation, ...]): All policies, cutoffs and runtime allowances.
        metrics (tuple[BoundaryMetric, ...]): Complete four-arm probability scores.
        gains (tuple[BoundaryGain, ...]): Matched primary and exploratory effects.
        maps (tuple[LaunchMap, ...]): Nested diagnostic samples from validation only.
        sensitivity (tuple[Sensitivity, ...]): Actual finite-time distances for neighboring opposite sides.
        conclusion (str): Bounded interpretation of the primary comparison.
    """

    settings: BoundarySettings
    created_utc: str
    source_revision: str
    source_digests: dict[str, str]
    runtime: dict[str, str]
    cohort_report_sha256: str
    sources: tuple[SourceBinding, ...]
    observations: tuple[BoundaryObservation, ...]
    metrics: tuple[BoundaryMetric, ...]
    gains: tuple[BoundaryGain, ...]
    maps: tuple[LaunchMap, ...]
    sensitivity: tuple[Sensitivity, ...]
    conclusion: str
