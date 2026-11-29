"""
Reconstruct isolated contacts from rounded positions with native timing and separate physical-state hypotheses.
"""

from __future__ import annotations

import math
from itertools import product
from typing import TYPE_CHECKING, Literal

from attrs import frozen

from bouncemarket.physics.calibration.contact_alignment import AxisState, feasible_axis_states
from bouncemarket.physics.calibration.impacts import infer_impacts
from bouncemarket.physics.server.records import ServerContact, ServerParameters, ServerState, ServerTrace
from bouncemarket.physics.server.solver import ServerRollout

if TYPE_CHECKING:
    from bouncemarket.game.board import Board
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["ContactHypothesis", "ContactWindow", "window_hypotheses", "measure_contacts"]


@frozen
class ContactHypothesis:
    """
    Retain one native contact branch and its affine response to restitution.

    Attributes:
        state (ServerState): Candidate joint position and velocity at the last precontact frame.
        contact_step (int): Native step relative to that state, retaining subframe timing.
        normal_angle (float): Native contact normal, in clockwise board radians.
        incoming (float): Native incoming normal speed after the gravity kick, in pixels per second.
        tangent (float): Signed native incoming tangent speed, in pixels per second.
        intercept (tuple[float, ...]): Flattened postcontact x/y positions extrapolated to zero restitution.
        slope (tuple[float, ...]): Corresponding position change per restitution unit.
        restitution (float): Least-squares passive coefficient for this branch, used only as a diagnostic.
        lower (float | None): Restitution lower bound satisfying every rounded post-position box on this branch.
        upper (float | None): Matching upper bound; both absent when no coefficient satisfies all boxes.
        position_mse (float): Squared pixel discrepancy outside the coordinate boxes at the diagnostic coefficient.
    """

    state: ServerState
    contact_step: int
    normal_angle: float
    incoming: float
    tangent: float
    intercept: tuple[float, ...]
    slope: tuple[float, ...]
    restitution: float
    lower: float | None
    upper: float | None
    position_mse: float


@frozen
class ContactWindow:
    """
    Keep a measured window and alternative reconstructions without averaging their paths.

    Attributes:
        round_id (str): Independent source-drop identity.
        frame (int): Last free-flight observation used to initialize native hypotheses.
        collider (str): Geometric audit identity, excluded from learned inputs.
        material (Literal["pin", "wall"]): Coarse contact class.
        target (tuple[float, ...]): Flattened measured postcontact positions at offsets two, three and four frames.
        quantization (float): Full coordinate-rounding step in pixels.
        hypotheses (tuple[ContactHypothesis, ...]): Distinct supported affine branches, ordered by reconstruction error.
        attempted (int): Number of finite initial-state candidates actually checked.
        status (str): Explicit reconstruction, mismatch or unavailable evidence.
    """

    round_id: str
    frame: int
    collider: str
    material: Literal["pin", "wall"]
    target: tuple[float, ...]
    quantization: float
    hypotheses: tuple[ContactHypothesis, ...]
    attempted: int
    status: str


def _axis_candidates(vertices: tuple[AxisState, ...]) -> tuple[AxisState, ...]:
    """
    Sample a feasible polygon at its centroid and vertices while preserving each position/velocity pair.

    Args:
        vertices (tuple[AxisState, ...]): Convex feasible observation polygon.

    Returns:
        tuple[AxisState, ...]: Bounded deterministic candidates, empty for inconsistent free flight.
    """
    if not vertices:
        return ()
    center = AxisState(
        math.fsum(item.position for item in vertices) / len(vertices),
        math.fsum(item.velocity for item in vertices) / len(vertices),
    )
    return tuple(dict.fromkeys((center, *vertices)))


def _trial(board: Board, state: ServerState, restitution: float) -> ServerTrace:
    """
    Run a short native contact window without launch rounding or caller-owned mutation.

    Args:
        board (Board): Exact observed geometry.
        state (ServerState): One physically correlated initial-state candidate.
        restitution (float): Explicit passive trial coefficient.

    Returns:
        ServerTrace: Five frames of native states and complete ordered contact evidence.
    """
    rollout = ServerRollout.from_state(board, state, ServerParameters(restitution=restitution), frames=17, sample_hz=240)
    rollout.advance(17)
    return rollout.trace()


def _branch(trace: ServerTrace, collider: str) -> ServerContact | None:
    """
    Admit one isolated native collision before the first postcontact comparison frame.

    Args:
        trace (ServerTrace): Owned short-window native result.
        collider (str): Expected geometric contact identity.

    Returns:
        ServerContact | None: The single supported collision, absent for repeated, wrong or late contacts.
    """
    if len(trace.states) != 17 or len(trace.contacts) != 1:
        return None
    contact = trace.contacts[0]
    return contact if contact.collider == collider and 1 <= contact.step <= 8 else None


def _affine_clearance(board: Board, low: ServerTrace, high: ServerTrace, contact: ServerContact) -> bool:
    """
    Reject branches whose interpolated restitution response could introduce an additional native contact.

    Args:
        board (Board): Fixed physical collision geometry.
        low (ServerTrace): Isolated native trace at restitution 0.7.
        high (ServerTrace): Matching isolated trace at restitution 1.0.
        contact (ServerContact): Same first native collision at both endpoint coefficients.

    Returns:
        bool: True when every postcontact affine position segment clears all colliders within a small numerical tolerance.
            This branch guard is separate from a formal outward-rounded continuous-state enclosure.
    """
    length = math.hypot(board.height, board.wall_slant)
    radius = board.ball_r + board.pin_r
    for left, right in zip(low.states[contact.step :], high.states[contact.step :], strict=True):
        for state in (left, right):
            distances = (
                (state.x * board.height - state.y * board.wall_slant) / length,
                ((board.width - state.x) * board.height - state.y * board.wall_slant) / length,
            )
            if min(distances) < board.ball_r - 1e-9:
                return False
        xmin, xmax = sorted((left.x, right.x))
        if (
            max(left.y, right.y) > board.last_row_y
            and xmin < board.width / 2 + board.ball_r - 1e-9
            and xmax > board.width / 2 - board.ball_r + 1e-9
        ):
            return False
        dx, dy = right.x - left.x, right.y - left.y
        square = dx * dx + dy * dy
        for x, y in board.pins:
            fraction = max(0.0, min(1.0, ((x - left.x) * dx + (y - left.y) * dy) / square)) if square else 0.0
            if math.hypot(left.x + fraction * dx - x, left.y + fraction * dy - y) < radius - 1e-9:
                return False
    return True


def window_hypotheses(trajectory: Trajectory, frame: int, collider: str, *, quantization: float = 0.1) -> ContactWindow:
    """
    Fit restitution against native postcontact positions while retaining finite initial-state and timing alternatives.

    Args:
        trajectory (Trajectory): Caller-owned contiguous 60 Hz measured path.
        frame (int): Last precontact frame; three observations through this frame must support free flight.
        collider (str): Candidate geometry identity, never a network input.
        quantization (float): Full coordinate-rounding step in pixels.

    Returns:
        ContactWindow: Explicit finite-hypothesis reconstruction or an unavailable/mismatch diagnostic. Bounds are
            conditional on each sampled state and an unchanged isolated branch, not continuous-state coverage.

    Raises:
        ValueError: If cadence, frames or rounding assumptions violate this short-window contract.
    """
    if (
        trajectory.fps != 60
        or not 2 <= frame < len(trajectory.samples) - 4
        or any(sample.frame != index for index, sample in enumerate(trajectory.samples))
        or not math.isfinite(quantization)
        or not 0 < quantization <= 1
    ):
        raise ValueError(
            "Contact reconstruction requires contiguous 60 Hz positions, three preframes, four postframes and bounded rounding"
        )
    samples = trajectory.samples
    xs = _axis_candidates(feasible_axis_states((samples[frame - 2].x, samples[frame - 1].x, samples[frame].x), quantization=quantization))
    ys = _axis_candidates(
        feasible_axis_states((samples[frame - 2].y, samples[frame - 1].y, samples[frame].y), acceleration=400, quantization=quantization)
    )
    target = tuple(value for index in (frame + 2, frame + 3, frame + 4) for value in (samples[index].x, samples[index].y))
    radius = quantization / 2 + 1e-9
    hypotheses = []
    attempted = 0

    # A branch remains affine only while restitution does not change contact identity, timing or introduce another contact.
    for x, y in product(xs, ys):
        state = ServerState(x.position, y.position, x.velocity, y.velocity)
        attempted += 1
        low, mid, high = (_trial(trajectory.board, state, value) for value in (0.7, 0.85, 1.0))
        contact = _branch(mid, collider)
        if contact is None or _branch(low, collider) != contact or _branch(high, collider) != contact:
            continue
        if not _affine_clearance(trajectory.board, low, high, contact):
            continue
        positions = [
            tuple(value for index in (8, 12, 16) for value in (trace.states[index].x, trace.states[index].y)) for trace in (low, mid, high)
        ]
        if any(abs(b - (a + c) / 2) > 1e-8 for a, b, c in zip(*positions, strict=True)):
            continue
        slope = tuple((c - a) / 0.3 for a, c in zip(positions[0], positions[2], strict=True))
        intercept = tuple(a - 0.7 * b for a, b in zip(positions[0], slope, strict=True))
        denominator = math.fsum(value * value for value in slope)
        if denominator <= 1e-12:
            continue
        restitution = max(0.7, min(1.0, math.fsum(b * (t - a) for a, b, t in zip(intercept, slope, target, strict=True)) / denominator))
        lower, upper = 0.7, 1.0
        residuals = []
        for a, b, t in zip(intercept, slope, target, strict=True):
            residuals.append(max(0.0, abs(a + b * restitution - t) - radius) ** 2)
            if abs(b) <= 1e-12:
                if abs(a - t) > radius:
                    lower, upper = 1.0, 0.0
            else:
                ends = sorted(((t - radius - a) / b, (t + radius - a) / b))
                lower, upper = max(lower, ends[0]), min(upper, ends[1])
        native = mid.states[contact.step - 1]
        nx, ny = math.cos(contact.normal_angle), math.sin(contact.normal_angle)
        incoming = -(native.vx * nx + (native.vy + 400 / 240) * ny)
        tangent = -native.vx * ny + (native.vy + 400 / 240) * nx
        if not 20 <= incoming <= 800 or abs(tangent) > 800:
            continue
        hypotheses.append(
            ContactHypothesis(
                state,
                contact.step,
                contact.normal_angle,
                incoming,
                tangent,
                intercept,
                slope,
                restitution,
                lower if lower <= upper else None,
                upper if lower <= upper else None,
                math.fsum(residuals) / len(residuals),
            )
        )
    hypotheses.sort(key=lambda item: (item.position_mse, item.contact_step, item.state.x, item.state.y, item.state.vx, item.state.vy))
    status = "No isolated affine native branch supports the sampled precontact states"
    if hypotheses:
        status = (
            "At least one sampled native branch reconstructs every post-position rounding box"
            if any(item.lower is not None for item in hypotheses)
            else "Sampled branches have residual position mismatch beyond coordinate rounding"
        )
    return ContactWindow(
        trajectory.round_id,
        frame,
        collider,
        "pin" if collider.startswith("pin:") else "wall",
        target,
        quantization,
        tuple(hypotheses),
        attempted,
        status,
    )


def measure_contacts(rounds: tuple[Trajectory, ...], *, quantization: float = 0.1) -> tuple[ContactWindow, ...]:
    """
    Inspect retained contact candidates with separate timing alternatives and explicit failed reconstructions.

    Args:
        rounds (tuple[Trajectory, ...]): Whole-drop partition selected before measurement extraction.
        quantization (float): Full position-rounding step, shared across the study.

    Returns:
        tuple[ContactWindow, ...]: Every isolated candidate's best supported precontact alignment or unavailable evidence.
    """
    windows = []
    for trajectory in rounds:
        impacts = infer_impacts(trajectory)
        for impact in impacts:
            if not 4 <= impact.frame < len(trajectory.samples) - 5:
                continue
            if any(other is not impact and abs(other.frame - impact.frame) <= 4 for other in impacts):
                continue
            candidates = tuple(
                window_hypotheses(trajectory, impact.frame + shift, impact.collider, quantization=quantization) for shift in (-2, -1, 0)
            )
            windows.append(
                min(candidates, key=lambda item: (min((value.position_mse for value in item.hypotheses), default=math.inf), item.frame))
            )
    return tuple(windows)
