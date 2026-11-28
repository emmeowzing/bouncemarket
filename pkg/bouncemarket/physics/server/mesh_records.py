"""
Describe adaptive starting-position budgets and probability-mass evidence.
"""

from __future__ import annotations

from typing import Literal

from attrs import frozen

__all__ = [
    "MeshConfig",
    "WeightedLanding",
    "NextContactEstimate",
    "MeshForecast",
    "MeshCellView",
    "MeshParticlePath",
    "MeshProbe",
    "MeshReadout",
]


@frozen
class MeshProbe:
    """
    Preserve point quadrature separately from rigorous interval support.

    Attributes:
        start_x (float): Canonical launch position.
        prior_mass (float): Cell quadrature weight relative to the original rounded-launch prior.
        status (Literal["matching", "partial", "rejected"]): Agreement with all, only computed, or contradicted visible frames.
        outcome (Literal["left", "right"] | None): Simulated terminal side, absent for unfinished or exhausted paths.
        matched_frames (int): Number of exactly matching initial visible frames.
    """

    start_x: float
    prior_mass: float
    status: Literal["matching", "partial", "rejected"]
    outcome: Literal["left", "right"] | None
    matched_frames: int


@frozen
class MeshReadout:
    """
    Compare a single supported path with a prior-weighted finite quadrature.

    Attributes:
        single_right (float | None): Side of the lowest-x fully matching landed probe; None without one.
        mass_right (float | None): Midpoint including unfinished compatible quadrature as unknown mass.
        unresolved_mass (float): Unknown share of compatible quadrature, not the formal interval bound.
        compatible_prior_mass (float): Original prior weight retained by compatible point quadrature.
        probes (tuple[MeshProbe, ...]): Every active-cell probe, including contradicted and unfinished evidence.
    """

    single_right: float | None
    mass_right: float | None
    unresolved_mass: float
    compatible_prior_mass: float
    probes: tuple[MeshProbe, ...]


@frozen
class MeshCellView:
    """
    Expose one retained launch interval without granting mutable mesh access.

    Attributes:
        lower_x (float): Inclusive canonical launch-position boundary.
        upper_x (float): Inclusive canonical launch-position boundary.
        mass (float): Share of remaining possible generator outputs, not an asserted posterior density.
        depth (int): Binary subdivision depth.
        side (Literal["left", "right"] | None): Uniform supported terminal conclusion, otherwise unresolved.
        consistent_probes (int): Sampled starts agreeing with the visible prefix.
    """

    lower_x: float
    upper_x: float
    mass: float
    depth: int
    side: Literal["left", "right"] | None
    consistent_probes: int


@frozen
class MeshParticlePath:
    """
    Retain a sampled conditional trajectory for explicitly approximate spatial views.

    Attributes:
        start_x (float): Canonical launch position of this point simulation.
        weight (float): Normalized quadrature weight among matching probes, not a certified probability bound.
        positions (tuple[tuple[float, float], ...]): Rounded frame positions from the fixed solver.
        floor_x (float | None): Exact terminal center x, absent when the horizon did not land.
    """

    start_x: float
    weight: float
    positions: tuple[tuple[float, float], ...]
    floor_x: float | None


@frozen
class MeshConfig:
    """
    Freeze work and precision choices before evaluating a drop.

    Attributes:
        initial_cells (int): Equal-width cells covering the first rounded starting-x bin.
        new_points_per_update (int): Maximum newly simulated starts per announced cutoff.
        max_points (int): Maximum cached point trajectories within one independent drop.
        max_cells (int): Maximum simultaneously retained feasible intervals.
        max_depth (int): Maximum binary subdivision depth after initial partitioning.
        horizon (int): Fixed maximum published frames per point or interval trace.
        refinement (Literal["hybrid", "uniform", "boundary"]): Original heuristic, widest-cell control, or sampled side-boundary search.
    """

    initial_cells: int = 4
    new_points_per_update: int = 16
    max_points: int = 4096
    max_cells: int = 2048
    max_depth: int = 48
    horizon: int = 1800
    refinement: Literal["hybrid", "uniform", "boundary"] = "hybrid"

    def __attrs_post_init__(self) -> None:
        """
        Reject budgets that cannot initialize or bound the adaptive search.

        Returns:
            None: Validates the deterministic work budget.

        Raises:
            ValueError: If a budget or precision limit is invalid.
        """
        if (
            not 1 <= self.initial_cells <= 64
            or not max(4, 3 * self.initial_cells) <= self.new_points_per_update <= 1024
            or not self.new_points_per_update <= self.max_points <= 65536
            or not self.initial_cells <= self.max_cells <= 32768
            or not 1 <= self.max_depth <= 60
            or not 1 <= self.horizon <= 10000
            or self.refinement not in ("hybrid", "uniform", "boundary")
        ):
            raise ValueError("Use bounded positive mesh budgets with at least three initial probes per cell")


@frozen
class WeightedLanding:
    """
    Retain sampled landing clusters rather than averaging incompatible trajectories.

    Attributes:
        x (float): Last published rounded x in one candidate trajectory.
        weight (float): Normalized adaptive quadrature weight among consistent landed probes.
        outcome (Literal["left", "right"]): Candidate terminal side.
    """

    x: float
    weight: float
    outcome: Literal["left", "right"]


@frozen
class NextContactEstimate:
    """
    Summarize a sampled next-contact component with its own time range.

    Attributes:
        collider (str): Ordered pin, side wall, divider, or terminal floor.
        weight (float): Normalized quadrature mass among consistent landed probes.
        earliest_seconds (float): Earliest sampled contact after the observed cutoff.
        latest_seconds (float): Latest sampled contact after the observed cutoff.
    """

    collider: str
    weight: float
    earliest_seconds: float
    latest_seconds: float


@frozen
class MeshForecast:
    """
    Separate interval-supported probability bounds from sampled landing diagnostics.

    Bounds are conditional on the pinned arithmetic, supplied geometry, uniform
    53-bit uniform generator prior, and fixed gravity/restitution. They do not certify
    that the deployed server uses those assumptions.

    Attributes:
        frame (int): Last observed frame used for consistency filtering.
        probability_right (float | None): Midpoint of the conditional probability bounds; None for inconsistent support.
        probability_right_lower (float | None): Minimum right mass allowing unresolved cells to be left or inconsistent.
        probability_right_upper (float | None): Maximum right mass allowing unresolved cells to be right or inconsistent.
        sampled_right_fraction (float | None): Quadrature diagnostic, not an interval uniformity certificate.
        unresolved_mass (float): Fraction of remaining possible mass without a uniform valid terminal conclusion.
        rejected_prior_mass (float): Initial support fraction excluded by interval or canonical-start evidence.
        active_cells (int): Feasible cells remaining after this update.
        simulated_starts (int): Distinct canonical point paths given native work, including unfinished paths in timed mode.
        consistent_starts (int): Distinct sampled starts matching every visible rounded position.
        new_starts (int): Point simulations consumed by this update.
        landing_distribution (tuple[WeightedLanding, ...]): Conditional sampled clusters, with unresolved mass separate.
        next_contacts (tuple[NextContactEstimate, ...]): Sampled first future-contact components.
        status (str): Bounded support or inconsistency description.
        prior_support_size (int): Exact generator-output count matching the first rounded observation.
        remaining_support_size (int): Generator outputs not excluded by supported prefix contradictions.
    """

    frame: int
    probability_right: float | None
    probability_right_lower: float | None
    probability_right_upper: float | None
    sampled_right_fraction: float | None
    unresolved_mass: float
    rejected_prior_mass: float
    active_cells: int
    simulated_starts: int
    consistent_starts: int
    new_starts: int
    landing_distribution: tuple[WeightedLanding, ...]
    next_contacts: tuple[NextContactEstimate, ...]
    status: str
    prior_support_size: int
    remaining_support_size: int
