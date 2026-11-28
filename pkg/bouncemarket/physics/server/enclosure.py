"""
Stop at ambiguous branches instead of declaring an entire start interval uniform from samples.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from attrs import define, frozen

from bouncemarket.physics.server.bounds import Bounds
from bouncemarket.physics.server.records import ServerParameters
from bouncemarket.physics.server.solver import _pin_candidates, canonical_start

if TYPE_CHECKING:
    from bouncemarket.game.board import Board

__all__ = ["CellEnvelope", "enclose_start"]


@frozen
class CellEnvelope:
    """
    Retain only conclusions supported by unambiguous interval branches.

    Attributes:
        positions (tuple[tuple[Bounds, Bounds], ...]): Published-frame x/y enclosures up to the first ambiguous branch.
        landed (bool): Whether every enclosed start reached the floor without a branch ambiguity.
        outcome (Literal["left", "right"] | None): Uniform terminal side when enclosed, otherwise None.
        ambiguous_step (int | None): First uncertain 240 Hz branch, or None when no branch was ambiguous.
        reason (str): Bounded ambiguity or horizon explanation.
    """

    positions: tuple[tuple[Bounds, Bounds], ...]
    landed: bool
    outcome: Literal["left", "right"] | None
    ambiguous_step: int | None
    reason: str


@define
class _BoxState:
    """
    Own interval integration state within one enclosure attempt.

    Attributes:
        x (Bounds): Horizontal position enclosure.
        y (Bounds): Downward position enclosure.
        vx (Bounds): Horizontal velocity enclosure.
        vy (Bounds): Downward velocity enclosure.
    """

    x: Bounds
    y: Bounds
    vx: Bounds
    vy: Bounds


def _normal_reflection(state: _BoxState, nx: Bounds, ny: Bounds, restitution: float) -> bool:
    """
    Apply a reflection only when its incoming-speed branch is uniform.

    Args:
        state (_BoxState): Enclosure-owned state.
        nx (Bounds): Horizontal normal enclosure.
        ny (Bounds): Downward normal enclosure.
        restitution (float): Fixed retained normal fraction.

    Returns:
        bool: False when incoming versus outgoing motion is ambiguous.
    """
    incoming = -(state.vx * nx + state.vy * ny)
    if incoming.lower > 0:
        change = Bounds.point(1 + restitution) * incoming
        state.vx = state.vx + change * nx
        state.vy = state.vy + change * ny
    elif incoming.upper > 0:
        return False
    return True


def _walls(state: _BoxState, board: Board, restitution: float) -> bool:
    """
    Enclose both pre-correction wall distances and their ordered responses.

    Args:
        state (_BoxState): Current interval state.
        board (Board): Explicit wall geometry.
        restitution (float): Fixed retained normal fraction.

    Returns:
        bool: False when a wall predicate or reflection is ambiguous.
    """
    length = math.sqrt(board.wall_slant**2 + board.height**2)
    width, height, slant, divisor = map(Bounds.point, (board.width, board.height, board.wall_slant, length))
    normal_y = Bounds.point(-board.wall_slant / length)
    distances = (
        (state.x * height - state.y * slant) / divisor,
        ((width - state.x) * height - state.y * slant) / divisor,
    )
    for normal_x, distance in zip((board.height / length, -board.height / length), distances, strict=True):
        if distance.lower >= board.ball_r:
            continue
        if distance.upper >= board.ball_r:
            return False
        correction = Bounds.point(board.ball_r) - distance
        normal = Bounds.point(normal_x)
        state.x = state.x + normal * correction
        state.y = state.y + normal_y * correction
        if not _normal_reflection(state, normal, normal_y, restitution):
            return False
    return True


def _divider(state: _BoxState, board: Board, restitution: float) -> bool:
    """
    Preserve uncertainty at the divider's height, side, and contact boundaries.

    Args:
        state (_BoxState): Current interval state.
        board (Board): Explicit divider geometry.
        restitution (float): Fixed retained horizontal fraction.

    Returns:
        bool: False when any divider predicate is ambiguous.
    """
    middle = board.width / 2
    distance = (state.x - Bounds.point(middle)).absolute()
    if state.y.upper <= board.last_row_y or distance.lower >= board.ball_r:
        return True
    if state.y.lower <= board.last_row_y or distance.upper >= board.ball_r:
        return False
    if state.x.lower > middle:
        side = 1.0
    elif state.x.upper <= middle:
        side = -1.0
    else:
        return False
    state.x = Bounds.point(middle + side * board.ball_r)
    state.vx = Bounds.point(side) * state.vx.absolute() * Bounds.point(restitution)
    return True


def _pins(state: _BoxState, board: Board, rows: tuple[float, ...], groups: dict[float, tuple[int, ...]], restitution: float) -> bool:
    """
    Enclose ordered circle contacts, stopping before uncertain or singular normals.

    Args:
        state (_BoxState): Current interval state.
        board (Board): Original ordered pin geometry.
        rows (tuple[float, ...]): Sorted pin heights.
        groups (dict[float, tuple[int, ...]]): Original indices grouped by height.
        restitution (float): Fixed retained normal fraction.

    Returns:
        bool: False when a collision predicate, normal, or reflection is ambiguous.
    """
    radius = board.ball_r + board.pin_r
    pending = _pin_candidates(board, rows, groups, state.y.lower, upper=state.y.upper)
    last = -1
    while pending:
        index = pending.pop(0)
        if index <= last:
            continue
        last = index
        pin_x, pin_y = map(Bounds.point, board.pins[index])
        dx, dy = state.x - pin_x, state.y - pin_y
        squared = dx.square() + dy.square()
        distance = Bounds(max(0.0, squared.lower), squared.upper).sqrt()
        if distance.lower >= radius:
            continue
        if distance.upper >= radius or distance.lower <= 0:
            return False
        nx, ny = dx / distance, dy / distance
        state.x = pin_x + nx * Bounds.point(radius)
        state.y = pin_y + ny * Bounds.point(radius)
        if not _normal_reflection(state, nx, ny, restitution):
            return False
        pending = [item for item in _pin_candidates(board, rows, groups, state.y.lower, upper=state.y.upper) if item > last]
    return True


def enclose_start(board: Board, lower: float, upper: float, parameters: ServerParameters, *, frames: int = 1800) -> CellEnvelope:
    """
    Enclose a continuous starting-x cell under fixed source-compatible assumptions.

    Each arithmetic operation is rounded outward. An undecidable collision branch
    ends this attempt and leaves the entire cell unresolved for later refinement.
    Sample agreement is never used as a uniformity certificate.

    Args:
        board (Board): Observed geometry and original pin order.
        lower (float): Inclusive initial-x cell boundary before source precision.
        upper (float): Inclusive initial-x cell boundary before source precision.
        parameters (ServerParameters): Fixed gravity and restitution.
        frames (int): Bounded future frame horizon.

    Returns:
        CellEnvelope: Frame enclosures and only unambiguous terminal conclusions.

    Raises:
        ValueError: If the initial cell or workload is invalid.
    """
    if not 0 <= lower <= upper <= board.width or not 1 <= frames <= 10000:
        raise ValueError("Use an ordered in-board initial interval and a bounded frame horizon")
    zero = Bounds.point(0.0)
    state = _BoxState(Bounds(canonical_start(lower), canonical_start(upper)), zero, zero, zero)
    dt = Bounds.point(1 / 240)
    acceleration = Bounds.point(parameters.gravity) * dt
    positions: list[tuple[Bounds, Bounds]] = []
    groups: dict[float, tuple[int, ...]] = {}
    for index, (_, y) in enumerate(board.pins):
        groups[y] = (*groups.get(y, ()), index)
    rows = tuple(sorted(groups))
    floor = board.height - board.ball_r

    # Ambiguous branches keep their prior mass. They are not silently replaced by a midpoint trajectory.
    for step in range(frames * 4):
        if state.y.lower >= floor:
            side: Literal["left", "right"] | None = None
            if state.x.upper < board.width / 2:
                side = "left"
            elif state.x.lower >= board.width / 2:
                side = "right"
            return CellEnvelope(tuple(positions), True, side, None if side is not None else step, "" if side else "Terminal side overlaps")
        if state.y.upper >= floor:
            return CellEnvelope(tuple(positions), False, None, step, "Floor-crossing step overlaps")
        if step % 4 == 0:
            positions.append((state.x, state.y))
        state.vy = state.vy + acceleration
        state.x = state.x + state.vx * dt
        state.y = state.y + state.vy * dt
        if not _walls(state, board, parameters.restitution):
            return CellEnvelope(tuple(positions), False, None, step + 1, "Wall contact or reflection overlaps")
        if not _divider(state, board, parameters.restitution):
            return CellEnvelope(tuple(positions), False, None, step + 1, "Divider branch overlaps")
        if not _pins(state, board, rows, groups, parameters.restitution):
            return CellEnvelope(tuple(positions), False, None, step + 1, "Pin contact or reflection overlaps")
    return CellEnvelope(tuple(positions), False, None, None, "Fixed horizon exhausted")
