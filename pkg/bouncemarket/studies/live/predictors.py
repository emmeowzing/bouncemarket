"""
Bind fixed neural, physical, and neutral forecasts to their training evidence.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

from attrs import define, field, frozen

from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, motion_fingerprint
from bouncemarket.learning.inference import predict_probability
from bouncemarket.physics.calibration.serialization import load_calibration
from bouncemarket.physics.engine import trace_ball
from bouncemarket.physics.observations import prefix_state

if TYPE_CHECKING:
    from bouncemarket.learning.lineage import LineageSnapshot
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.physics.parameters import PhysicsParameters
    from bouncemarket.physics.server.hypotheses import HypothesisForecast
    from bouncemarket.physics.server.mesh import AdaptiveStartMesh
    from bouncemarket.physics.server.mesh_records import MeshForecast
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["ForecastValue", "ForecastMethod", "neural_method", "physical_method", "constant_method", "server_method"]


@frozen
class ForecastValue:
    """
    Preserve an unavailable physical landing rather than inventing a probability.

    Attributes:
        probability_right (float | None): Finite issued probability, or None for an explicit abstention.
        unavailable_reason (str): Bounded explanation required only for an abstention.
        mesh (MeshForecast | None): Conditional server bounds and unresolved mass, when applicable.
        hypotheses (HypothesisForecast | None): Finite native state-support diagnostics, distinct from rigorous launch intervals.
        lower (float | None): Operational conditional lower right share when supplied by the selected method.
        upper (float | None): Matching operational upper share; neither is a held-out calibration interval.
    """

    probability_right: float | None
    unavailable_reason: str = ""
    mesh: MeshForecast | None = None
    hypotheses: HypothesisForecast | None = None
    lower: float | None = None
    upper: float | None = None

    def __attrs_post_init__(self) -> None:
        """
        Validate the forecast or explicit missing-evidence contract.

        Returns:
            None: Rejects invalid probabilities and contradictory availability fields.

        Raises:
            ValueError: If a probability or abstention is malformed.
        """
        probability = self.probability_right
        if (
            probability is not None
            and (type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1)
            or (probability is None) != bool(self.unavailable_reason)
            or len(self.unavailable_reason) > 160
            or (self.lower is None) != (self.upper is None)
            or self.lower is not None
            and self.upper is not None
            and (
                not math.isfinite(self.lower)
                or not math.isfinite(self.upper)
                or not 0 <= self.lower <= self.upper <= 1
                or probability is not None
                and not self.lower <= probability <= self.upper
            )
        ):
            raise ValueError("Use a finite zero-to-one probability or an explicit bounded abstention")


@frozen
class ForecastMethod:
    """
    Carry one immutable forecast binding into a shared live capture.

    Attributes:
        key (str): Safe unique artifact-directory component and method label.
        predict (Callable[[Trajectory, int], ForecastValue]): Fixed causal prefix predictor with no network or training effects.
        training_ids (tuple[str, ...]): Exact examples used to fit this method.
        training_fingerprints (tuple[str, ...]): Canonical motion bindings for overlap exclusion.
        training_contract (str): Version of the retained motion-binding contract.
        source_sha256 (str): Exact saved model or calibration digest; empty for the fixed neutral baseline.
        description (str): Meaning and material uncertainty of this method's output.
        release_round (Callable[[str], None] | None): Optional idempotent release of round-owned inference caches.
        position_model (PathClassifier | None): Resident position-only weights exposed for read-only projected inference.
    """

    key: str
    predict: Callable[[Trajectory, int], ForecastValue] = field(repr=False)
    training_ids: tuple[str, ...]
    training_fingerprints: tuple[str, ...]
    training_contract: str
    source_sha256: str
    description: str
    release_round: Callable[[str], None] | None = field(default=None, repr=False)
    position_model: PathClassifier | None = field(default=None, repr=False)

    def __attrs_post_init__(self) -> None:
        """
        Keep method names within one output-directory boundary.

        Returns:
            None: Validates the artifact key before opening any output.

        Raises:
            ValueError: If the method key is unsafe or unbounded.
        """
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,59}", self.key):
            raise ValueError("Use a bounded method key without paths or punctuation")


@frozen
class _NeuralPredictor:
    """
    Adapt a previously trained CPU classifier to the common forecast contract.

    Attributes:
        model (PathClassifier): Fixed model with causal feature metadata.
    """

    model: PathClassifier

    def __call__(self, trajectory: Trajectory, frame: int) -> ForecastValue:
        """
        Evaluate only the announced measured prefix.

        Args:
            trajectory (Trajectory): Current public snapshot, which remains caller-owned.
            frame (int): Last frame admitted to this forecast.

        Returns:
            ForecastValue: CPU neural probability without rounding.
        """
        return ForecastValue(predict_probability(self.model, trajectory, frame))


@frozen
class _PhysicalPredictor:
    """
    Project one deterministic candidate trace without pretending to calibrate its uncertainty.

    Attributes:
        parameters (PhysicsParameters): Frozen coefficients fitted before live evaluation.
        horizon (int): Maximum future simulation frames.
    """

    parameters: PhysicsParameters
    horizon: int

    def __call__(self, trajectory: Trajectory, frame: int) -> ForecastValue:
        """
        Issue a conditional deterministic side or an explicit horizon abstention.

        Args:
            trajectory (Trajectory): Current public snapshot with its own board geometry.
            frame (int): Last measured frame admitted to the physical initial state.

        Returns:
            ForecastValue: Zero/one conditional side, or no prediction if the trace does not land.
        """
        try:
            trace = trace_ball(trajectory.board, prefix_state(trajectory, frame), self.parameters, frames=self.horizon, fps=trajectory.fps)
        except ValueError:
            return ForecastValue(None, "Candidate state exceeds the physical integrator's supported numerical budget")
        if not trace.landed:
            return ForecastValue(None, "Candidate trace did not land within the fixed horizon")
        return ForecastValue(float(trace.states[-1].x >= trajectory.board.width / 2))


def neural_method(path: Path | None, *, key: str, lineage: LineageSnapshot | None = None) -> ForecastMethod:
    """
    Load a safe fixed CPU model or native-contact artifact and preserve its exact development exclusions.

    Args:
        path (Path | None): Previously saved neural or hybrid JSON model; None selects the packaged portable default.
        key (str): Safe unique method label.
        lineage (LineageSnapshot | None): Optional already verified online prefix supplied by its live owner.

    Returns:
        ForecastMethod: Causal fixed forecast binding with its source digest and round-owned lifecycle.
    """
    if path is not None:
        from bouncemarket.studies.hybrid.predictor import hybrid_method, is_hybrid_artifact

        if is_hybrid_artifact(path):
            return hybrid_method(path, key=key)
    model, training_ids = load_model(path, lineage=lineage)
    return ForecastMethod(
        key,
        _NeuralPredictor(model),
        training_ids,
        model.training_fingerprints,
        model.training_fingerprint_contract,
        hashlib.sha256(
            path.read_bytes() if path is not None else files("bouncemarket").joinpath("assets/default-model.json").read_bytes()
        ).hexdigest(),
        "Fixed CPU neural probability; no fitting or model selection during the live sample",
        position_model=model if model.specification.kind == "position" else None,
    )


def physical_method(path: Path, rounds: tuple[Trajectory, ...], *, horizon: int = 1800) -> ForecastMethod:
    """
    Bind candidate physical coefficients and their original fitting examples.

    Args:
        path (Path): Existing bounded calibration JSON.
        rounds (tuple[Trajectory, ...]): Development records providing the calibration's motion bindings.
        horizon (int): Fixed bounded future frame budget.

    Returns:
        ForecastMethod: Deterministic conditional-side method with explicit uncertainty limits.

    Raises:
        ValueError: If the horizon or original calibration training records are unavailable.
    """
    calibration = load_calibration(path)
    selected = tuple(item for item in rounds if item.round_id in calibration.training_rounds)
    if not 1 <= horizon <= 10000 or {item.round_id for item in selected} != set(calibration.training_rounds):
        raise ValueError("Use a bounded physical horizon and every original calibration training record")
    return ForecastMethod(
        "physics",
        _PhysicalPredictor(calibration.parameters, horizon),
        calibration.training_rounds,
        tuple(motion_fingerprint(item) for item in selected),
        MOTION_FINGERPRINT_CONTRACT,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        "Zero/one side conditional on candidate physics; hidden forces, material and solver uncertainty are uncalibrated",
    )


def _constant_probability(trajectory: Trajectory, frame: int) -> ForecastValue:
    """
    Supply the neutral reference at the same observation boundaries as fitted methods.

    Args:
        trajectory (Trajectory): Unused shared public snapshot.
        frame (int): Unused shared cutoff, retained for interface consistency.

    Returns:
        ForecastValue: Constant one-half right probability.
    """
    return ForecastValue(0.5)


def constant_method() -> ForecastMethod:
    """
    Construct the fixed neutral baseline without reading data or fitting a model.

    Returns:
        ForecastMethod: Half-probability baseline; ties select right in categorical scoring.
    """
    return ForecastMethod("constant-half", _constant_probability, (), (), "not-fitted", "", "Constant P(right)=0.50 reference")


@define
class _ServerPredictor:
    """
    Refine one independent launch posterior for each live round.

    Attributes:
        meshes (dict[str, AdaptiveStartMesh]): Round-owned caches, never shared across drops.
    """

    meshes: dict[str, AdaptiveStartMesh] = field(factory=dict)

    def release(self, round_id: str) -> None:
        """
        Release a finished or abandoned round's owned mesh without changing other posteriors.

        Args:
            round_id (str): Collector identity whose predictions are already retained in the audit.

        Returns:
            None: Repeated release is safe and does not mutate retained forecast evidence.
        """
        self.meshes.pop(round_id, None)

    def __call__(self, trajectory: Trajectory, frame: int) -> ForecastValue:
        """
        Keep conservative conditional bounds separate from sampled landing clusters.

        Args:
            trajectory (Trajectory): Current snapshot; future positions and settlement are ignored.
            frame (int): Announced causal cutoff.

        Returns:
            ForecastValue: Bounds midpoint or explicit inconsistent-prefix abstention, with full diagnostics.
        """
        from bouncemarket.physics.server.mesh import AdaptiveStartMesh
        from bouncemarket.physics.server.mesh_records import MeshConfig

        if trajectory.round_id not in self.meshes:
            self.meshes[trajectory.round_id] = AdaptiveStartMesh(trajectory.board, config=MeshConfig(max_points=512))
        try:
            forecast = self.meshes[trajectory.round_id].update(trajectory, frame)
        except ValueError:
            return ForecastValue(None, "Observed launch prefix is outside the fixed solver's supported input contract")
        reason = "Visible prefix contradicts every retained fixed-solver start" if forecast.probability_right is None else ""
        return ForecastValue(forecast.probability_right, reason, forecast)


def server_method() -> ForecastMethod:
    """
    Bind the pinned solver, uniform launch prior, and bounded adaptive search.

    Returns:
        ForecastMethod: Conditional server forecast; source agreement does not establish deployed-parameter agreement.
    """
    from bouncemarket.physics.server.records import SOURCE_REVISION

    source = hashlib.sha256()
    for name in ("records.py", "solver.py", "prior.py", "bounds.py", "contact.py", "enclosure.py", "mesh.py", "mesh_records.py"):
        source.update(files("bouncemarket").joinpath("physics/server", name).read_bytes())
    predictor = _ServerPredictor()
    return ForecastMethod(
        "server-mesh",
        predictor,
        (),
        (),
        "not-fitted",
        source.hexdigest(),
        f"Bounds conditional on solver source {SOURCE_REVISION}, 240 Hz, gravity 400, restitution 0.85 and uniform 53-bit launch prior; "
        "midpoints are decisions under unresolved mass, not calibrated point probabilities",
        release_round=predictor.release,
    )
