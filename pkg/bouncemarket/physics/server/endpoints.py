"""
Compare a finer launch quadrature with causal current-state endpoint simulations under explicit finite-state assumptions.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from attrs import frozen

from bouncemarket.physics.calibration.contact_alignment import AxisState, feasible_axis_states
from bouncemarket.physics.server.hypotheses import _polygon_sample, _radical_inverse
from bouncemarket.physics.server.mesh_records import MeshParticlePath, WeightedLanding
from bouncemarket.physics.server.prior import LaunchPrior
from bouncemarket.physics.server.records import ServerParameters, ServerState
from bouncemarket.physics.server.solver import ServerRollout, simulate_server

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["EndpointForecast", "current_state_endpoints", "sample_launch_paths"]

_PARAMETERS = ServerParameters()


@frozen
class EndpointForecast:
    """
    Retain a finite current-state endpoint quadrature separately from full-history launch support.

    Attributes:
        frame (int): Last causal measured frame admitted.
        state_method (Literal["free-flight", "contact-sensitive"]): Joint free-flight polygons or a broader finite-frame velocity box.
        samples (int): Equal-weight current-state samples actually attempted.
        landings (tuple[WeightedLanding, ...]): Terminal endpoints with weight one divided by attempted samples.
        unresolved_mass (float): Unlanded or numerically unsupported finite-sample share.
        probability_right (float): Right endpoint share plus half the unresolved finite mass, for approximate display only.
        status (str): Explicit prior, timing and physical-model limits.
    """

    frame: int
    state_method: Literal["free-flight", "contact-sensitive"]
    samples: int
    landings: tuple[WeightedLanding, ...]
    unresolved_mass: float
    probability_right: float
    status: str

    def __attrs_post_init__(self) -> None:
        """
        Require finite equal-weight endpoint evidence with explicit unresolved mass.

        Returns:
            None: Rejects invented probability mass and malformed saved snapshots.

        Raises:
            ValueError: If the causal cutoff, sampling domain or endpoint accounting is inconsistent.
        """
        if (
            type(self.frame) is not int
            or self.frame < 2
            or self.state_method not in {"free-flight", "contact-sensitive"}
            or type(self.samples) is not int
            or not 4 <= self.samples <= 64
            or len(self.landings) > self.samples
            or not math.isfinite(self.unresolved_mass)
            or not 0 <= self.unresolved_mass <= 1
            or not math.isfinite(self.probability_right)
            or not 0 <= self.probability_right <= 1
            or not self.status
            or any(
                not math.isfinite(item.x)
                or not math.isfinite(item.weight)
                or not math.isclose(item.weight, 1 / self.samples, abs_tol=1e-12)
                or item.outcome not in {"left", "right"}
                for item in self.landings
            )
            or not math.isclose(self.unresolved_mass, (self.samples - len(self.landings)) / self.samples, abs_tol=1e-12)
            or not math.isclose(
                self.probability_right,
                math.fsum(item.weight for item in self.landings if item.outcome == "right") + self.unresolved_mass / 2,
                abs_tol=1e-12,
            )
        ):
            raise ValueError("Endpoint evidence requires a causal cutoff and conserved finite-sample mass")


def _axis(values: tuple[float, float, float], gravity: float, quantization: float) -> tuple[tuple[AxisState, ...], bool]:
    """
    Preserve correlated free-flight state support or retain explicit kinematic contact sensitivity.

    Args:
        values (tuple[float, float, float]): Last three rounded coordinates, oldest first.
        gravity (float): Constant native acceleration on this axis.
        quantization (float): Full measured-coordinate rounding step.

    Returns:
        tuple[tuple[AxisState, ...], bool]: State polygon and whether the three observations support uninterrupted free flight.
            The contact-sensitive rectangle is a sampled sensitivity assumption, not an enclosure of every possible impact.
    """
    polygon = feasible_axis_states(values, acceleration=gravity, quantization=quantization)
    if polygon:
        return polygon, True
    radius = quantization / 2
    estimates = (
        (3 * values[2] - 4 * values[1] + values[0]) * 30 - gravity / 480,
        (values[2] - values[1]) * 60 + gravity * (1 / 120 - 1 / 480),
        (values[1] - values[0]) * 60 + gravity * (1 / 40 - 1 / 480),
    )
    velocity_radius = 2 * quantization * 60
    lower, upper = min(estimates) - velocity_radius, max(estimates) + velocity_radius
    return tuple(AxisState(values[2] + sign * radius, speed) for sign, speed in ((-1, lower), (1, lower), (1, upper), (-1, upper))), False


def current_state_endpoints(
    trajectory: Trajectory,
    frame: int,
    parameters: ServerParameters = _PARAMETERS,
    *,
    samples: int = 16,
    horizon: int = 1800,
    quantization: float = 0.1,
) -> EndpointForecast:
    """
    Simulate separate future endpoints from the latest measured position/velocity sensitivity, without future observations.

    Args:
        trajectory (Trajectory): Caller-owned 60 Hz motion, possibly containing later evaluation truth.
        frame (int): Last causal cutoff with three consecutive measured positions.
        parameters (ServerParameters): Explicit fixed native physical assumptions.
        samples (int): Four through 64 deterministic joint state samples.
        horizon (int): One through ten thousand future 60 Hz frames per sample.
        quantization (float): Full coordinate-rounding step.

    Returns:
        EndpointForecast: Approximate finite endpoint likelihood, with unfinished mass and contact-sensitive velocity assumptions
            explicit. It is not a full-history posterior, a continuous enclosure or a calibrated probability.

    Raises:
        ValueError: If cadence, source frames, sample/horizon bounds or measurement assumptions are unsupported.
    """
    if (
        trajectory.fps != 60
        or type(frame) is not int
        or type(samples) is not int
        or not 4 <= samples <= 64
        or type(horizon) is not int
        or not 1 <= horizon <= 10000
        or not math.isfinite(quantization)
        or not 0 < quantization <= 1
    ):
        raise ValueError("Current-state endpoints need 60 Hz observations and bounded explicit sampling assumptions")
    positions = {sample.frame: sample for sample in trajectory.samples if frame - 2 <= sample.frame <= frame}
    if frame < 2 or set(positions) != {frame - 2, frame - 1, frame}:
        raise ValueError("Current-state endpoints require three consecutive causal observations")
    xs, free_x = _axis((positions[frame - 2].x, positions[frame - 1].x, positions[frame].x), 0, quantization)
    ys, free_y = _axis((positions[frame - 2].y, positions[frame - 1].y, positions[frame].y), parameters.gravity, quantization)
    landings = []
    for index in range(1, samples + 1):
        x = _polygon_sample(xs, _radical_inverse(index, 2), _radical_inverse(index, 3))
        y = _polygon_sample(ys, _radical_inverse(index, 5), _radical_inverse(index, 7))
        state = ServerState(
            min(trajectory.board.width, max(0.0, x.position)),
            min(trajectory.board.height - trajectory.board.ball_r, max(-trajectory.board.ball_r, y.position)),
            x.velocity,
            y.velocity,
        )
        try:
            rollout = ServerRollout.from_state(trajectory.board, state, parameters, frames=horizon)
            rollout.advance(horizon * 4)
        except ValueError:
            # A singular candidate or unsupported finite velocity remains unknown mass, never an invented landing.
            continue
        trace = rollout.trace()
        if trace.landed and trace.floor_x is not None and trace.outcome is not None:
            landings.append(WeightedLanding(trace.floor_x, 1 / samples, trace.outcome))
    unresolved = (samples - len(landings)) / samples
    right = math.fsum(item.weight for item in landings if item.outcome == "right") + unresolved / 2
    method: Literal["free-flight", "contact-sensitive"] = "free-flight" if free_x and free_y else "contact-sensitive"
    return EndpointForecast(
        frame,
        method,
        samples,
        tuple(landings),
        unresolved,
        right,
        "Current-state finite endpoint samples under fixed physics; recent contact timing and hidden physical state remain uncertain",
    )


def sample_launch_paths(
    trajectory: Trajectory,
    parameters: ServerParameters = _PARAMETERS,
    *,
    samples: int = 2048,
    horizon: int = 1800,
) -> tuple[MeshParticlePath, ...]:
    """
    Refine the initial launch grid with exact prior-stratum weights and only the first three measured positions.

    Args:
        trajectory (Trajectory): Stored 60 Hz source; only frames zero through two condition these frozen paths.
        parameters (ServerParameters): Explicit native physical law.
        samples (int): Sixteen through 4096 deterministic prior strata.
        horizon (int): Bounded complete future simulation horizon per launch.

    Returns:
        tuple[MeshParticlePath, ...]: Finer independent frozen paths, conditioned only on initial observations and normalized
            over admitted finite quadrature; unlanded paths retain no invented terminal position.

    Raises:
        ValueError: If the source prefix, sample count or horizon is invalid.
    """
    if (
        trajectory.fps != 60
        or type(samples) is not int
        or not 16 <= samples <= 4096
        or type(horizon) is not int
        or not 1 <= horizon <= 10000
    ):
        raise ValueError("A launch grid needs bounded strata and native 60 Hz observations")
    prefix = trajectory.samples[:3]
    if len(prefix) != 3 or tuple(item.frame for item in prefix) != (0, 1, 2):
        raise ValueError("The frozen launch grid needs its first three consecutive observations")
    prior = LaunchPrior(trajectory.board.width)
    lower, upper = prior.condition(prefix[0].x)
    paths = []
    for index in range(samples):
        left, right = lower + (upper - lower) * index // samples, lower + (upper - lower) * (index + 1) // samples
        if right <= left:
            continue
        trace = simulate_server(trajectory.board, prior.start((left + right - 1) // 2), parameters, frames=horizon)
        positions = tuple((round(state.x, 1), round(state.y, 1)) for state in trace.states)
        if len(positions) < 3 or any(positions[index] != (sample.x, sample.y) for index, sample in enumerate(prefix)):
            continue
        paths.append(MeshParticlePath(trace.start_x, (right - left) / (upper - lower), positions, trace.floor_x))
    total = math.fsum(path.weight for path in paths)
    return tuple(MeshParticlePath(path.start_x, path.weight / total, path.positions, path.floor_x) for path in paths) if total else ()
