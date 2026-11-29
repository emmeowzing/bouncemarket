"""
Bind equal-budget launch-boundary strategies without fitting or acquiring observations.
"""

from __future__ import annotations

import hashlib
import math
import time
from importlib.resources import files
from typing import TYPE_CHECKING, Literal

from attrs import define, field, frozen

from bouncemarket.physics.server.mesh import AdaptiveStartMesh
from bouncemarket.physics.server.mesh_records import MeshConfig
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["BoundaryStrategy", "boundary_strategies", "boundary_method", "strategy_mesh"]


@frozen
class BoundaryStrategy:
    """
    Freeze the unfitted search and probability-readout factorial before testing.

    Attributes:
        refinement (Literal["uniform", "boundary"]): Widest-cell or outcome-boundary refinement.
        readout (Literal["single", "mass"]): Single-path ablation or prior-mass quadrature.
        budget_seconds (float): Cooperative per-update runtime allowance shared by every strategy.
    """

    refinement: Literal["uniform", "boundary"]
    readout: Literal["single", "mass"]
    budget_seconds: float = 0.1

    def __attrs_post_init__(self) -> None:
        """
        Reject unsupported strategies and unbounded inference allowances.

        Returns:
            None: Validates settings without creating simulation state.

        Raises:
            ValueError: If a strategy or compute allowance is invalid.
        """
        if (
            self.refinement not in ("uniform", "boundary")
            or self.readout not in ("single", "mass")
            or not math.isfinite(self.budget_seconds)
            or not 0.001 <= self.budget_seconds <= 1.0
        ):
            raise ValueError("Use a supported boundary strategy and a one-to-1000-ms forecast allowance")

    @property
    def key(self) -> str:
        """
        Identify one factorial arm independently of its retained budget binding.

        Returns:
            str: Stable categorical method key.
        """
        return f"{self.refinement}-{self.readout}"


def boundary_strategies() -> tuple[BoundaryStrategy, ...]:
    """
    Declare all four zero-weight strategy controls in stable order.

    Returns:
        tuple[BoundaryStrategy, ...]: Equal 100-ms uniform/boundary and single/mass controls.
    """
    return tuple(BoundaryStrategy(policy, readout) for policy in ("uniform", "boundary") for readout in ("single", "mass"))


def strategy_mesh(trajectory: Trajectory, strategy: BoundaryStrategy) -> AdaptiveStartMesh:
    """
    Initialize the same fixed solver and numerical limits for every strategy.

    Args:
        trajectory (Trajectory): Caller-owned geometry for one independent drop.
        strategy (BoundaryStrategy): Frozen work-selection policy; readout does not affect integration.

    Returns:
        AdaptiveStartMesh: Empty owned posterior, with no simulation or observation acquisition yet.
    """
    return AdaptiveStartMesh(
        trajectory.board,
        config=MeshConfig(initial_cells=1, new_points_per_update=256, max_points=256, max_cells=48, refinement=strategy.refinement),
    )


@define
class _BoundaryPredictor:
    """
    Own independent timed posteriors and preserve neutral fallbacks explicitly.

    Attributes:
        strategy (BoundaryStrategy): Frozen compute and readout contract.
        meshes (dict[str, AdaptiveStartMesh]): Round-owned mutable posteriors.
    """

    strategy: BoundaryStrategy
    meshes: dict[str, AdaptiveStartMesh] = field(factory=dict)

    def release(self, round_id: str) -> None:
        """
        Release settled or abandoned round state idempotently.

        Args:
            round_id (str): Independent collector identity.

        Returns:
            None: Removes only the selected owned posterior.
        """
        self.meshes.pop(round_id, None)

    def __call__(self, trajectory: Trajectory, frame: int) -> ForecastValue:
        """
        Score only the announced prefix within the fixed cooperative allowance.

        Args:
            trajectory (Trajectory): Current snapshot; future samples and outcome are ignored.
            frame (int): Last admitted observation.

        Returns:
            ForecastValue: Approximate quadrature, single-path control, or explicit abstention with formal bounds.
        """
        mesh = self.meshes.setdefault(trajectory.round_id, strategy_mesh(trajectory, self.strategy))
        try:
            forecast = mesh.update(trajectory, frame, budget_seconds=self.strategy.budget_seconds, clock=time.perf_counter)
        except ValueError:
            return ForecastValue(None, "Prefix is outside the fixed launch-boundary model contract")
        evidence = mesh.readout()
        probability = evidence.mass_right if self.strategy.readout == "mass" else evidence.single_right
        return ForecastValue(probability, "No compatible sampled landing support" if probability is None else "", forecast)


def boundary_method(strategy: BoundaryStrategy) -> ForecastMethod:
    """
    Bind a categorical strategy and its exact implementation before later live testing.

    Args:
        strategy (BoundaryStrategy): Explicit equal-budget search and readout choices.

    Returns:
        ForecastMethod: Unfitted fixed-solver method with round-cache ownership and conditional uncertainty metadata.
    """
    digest = hashlib.sha256()
    for name in ("records.py", "solver.py", "prior.py", "bounds.py", "contact.py", "enclosure.py", "mesh.py", "mesh_records.py"):
        digest.update(files("bouncemarket").joinpath("physics/server", name).read_bytes())
    digest.update(files("bouncemarket").joinpath("studies/live/boundary.py").read_bytes())
    predictor = _BoundaryPredictor(strategy)
    return ForecastMethod(
        strategy.key,
        predictor,
        (),
        (),
        "not-fitted",
        digest.hexdigest(),
        f"Zero-weight published solver; {strategy.refinement} refinement and {strategy.readout} readout, "
        f"{strategy.budget_seconds:g}s per update; sampled quadrature is approximate, formal interval uncertainty retained separately",
        predictor.release,
    )
