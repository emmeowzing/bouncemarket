"""
Stop at ambiguous branches instead of declaring an entire start interval uniform from samples.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from attrs import define, field, frozen, setters

from bouncemarket.physics.server.bounds import Bounds
from bouncemarket.physics.server.records import ServerParameters
from bouncemarket.physics.server.solver import _pin_candidates, canonical_start

if TYPE_CHECKING:
    from bouncemarket.game.board import Board
    from bouncemarket.physics.server.contact import ContactCorrection

__all__ = ["CellEnvelope", "EnclosureRollout", "enclose_start"]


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


def _normal_reflection(
    state: _BoxState,
    nx: Bounds,
    ny: Bounds,
    restitution: float,
    correction: ContactCorrection | None,
    material: Literal["pin", "wall"],
) -> bool:
    """
    Apply a reflection only when its incoming-speed branch is uniform.

    Args:
        state (_BoxState): Enclosure-owned state.
        nx (Bounds): Horizontal normal enclosure.
        ny (Bounds): Downward normal enclosure.
        restitution (float): Fixed retained normal fraction.
        correction (ContactCorrection | None): Shared residual with its own interval implementation.
        material (Literal["pin", "wall"]): Coarse contact class, never an individual pin.

    Returns:
        bool: False when incoming versus outgoing motion is ambiguous.
    """
    incoming = -(state.vx * nx + state.vy * ny)
    if incoming.lower > 0:
        factor = Bounds.point(1 + restitution)
        if correction is not None and not correction.identity:
            factor = Bounds.point(1.0) + correction.enclosure(incoming, -state.vx * ny + state.vy * nx, material, restitution)
        change = factor * incoming
        state.vx = state.vx + change * nx
        state.vy = state.vy + change * ny
    elif incoming.upper > 0:
        return False
    return True


def _walls(state: _BoxState, board: Board, restitution: float, correction: ContactCorrection | None) -> bool:
    """
    Enclose both pre-correction wall distances and their ordered responses.

    Args:
        state (_BoxState): Current interval state.
        board (Board): Explicit wall geometry.
        restitution (float): Fixed retained normal fraction.
        correction (ContactCorrection | None): Optional shared contact residual.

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
        penetration = Bounds.point(board.ball_r) - distance
        normal = Bounds.point(normal_x)
        state.x = state.x + normal * penetration
        state.y = state.y + normal_y * penetration
        if not _normal_reflection(state, normal, normal_y, restitution, correction, "wall"):
            return False
    return True


def _divider(state: _BoxState, board: Board, restitution: float, correction: ContactCorrection | None) -> bool:
    """
    Preserve uncertainty at the divider's height, side, and contact boundaries.

    Args:
        state (_BoxState): Current interval state.
        board (Board): Explicit divider geometry.
        restitution (float): Fixed retained horizontal fraction.
        correction (ContactCorrection | None): Optional coarse wall correction, shared across divider contacts.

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
    coefficient = Bounds.point(restitution)
    if correction is not None and not correction.identity:
        coefficient = correction.enclosure(state.vx.absolute(), state.vy, "wall", restitution)
    state.vx = Bounds.point(side) * state.vx.absolute() * coefficient
    return True


def _pins(
    state: _BoxState,
    board: Board,
    rows: tuple[float, ...],
    groups: dict[float, tuple[int, ...]],
    restitution: float,
    correction: ContactCorrection | None,
) -> bool:
    """
    Enclose ordered circle contacts, stopping before uncertain or singular normals.

    Args:
        state (_BoxState): Current interval state.
        board (Board): Original ordered pin geometry.
        rows (tuple[float, ...]): Sorted pin heights.
        groups (dict[float, tuple[int, ...]]): Original indices grouped by height.
        restitution (float): Fixed retained normal fraction.
        correction (ContactCorrection | None): Optional shared local-speed residual.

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
        if not _normal_reflection(state, nx, ny, restitution, correction, "pin"):
            return False
        pending = [item for item in _pin_candidates(board, rows, groups, state.y.lower, upper=state.y.upper) if item > last]
    return True


@define
class EnclosureRollout:
    """
    Retain a partial interval path across bounded compute quanta without losing its probability mass.

    Attributes:
        board (Board): Observed geometry and original pin order.
        lower (float): Inclusive initial-x cell boundary before source precision.
        upper (float): Inclusive initial-x cell boundary before source precision.
        parameters (ServerParameters): Fixed gravity and restitution.
        frames (int): Bounded future frame horizon.
        correction (ContactCorrection | None): Optional shared residual, enclosed through the same arithmetic graph.
    """

    board: Board = field(on_setattr=setters.frozen)
    lower: float = field(on_setattr=setters.frozen)
    upper: float = field(on_setattr=setters.frozen)
    parameters: ServerParameters = field(on_setattr=setters.frozen)
    frames: int = field(default=1800, on_setattr=setters.frozen)
    correction: ContactCorrection | None = field(default=None, on_setattr=setters.frozen)
    _state: _BoxState = field(init=False, repr=False)
    _positions: list[tuple[Bounds, Bounds]] = field(factory=list, init=False, repr=False)
    _groups: dict[float, tuple[int, ...]] = field(factory=dict, init=False, repr=False)
    _rows: tuple[float, ...] = field(default=(), init=False, repr=False)
    _step: int = field(default=0, init=False)
    _finished: bool = field(default=False, init=False)
    _landed: bool = field(default=False, init=False)
    _outcome: Literal["left", "right"] | None = field(default=None, init=False)
    _ambiguous: int | None = field(default=None, init=False)
    _reason: str = field(default="Computation pending; interval mass retained", init=False)

    def __attrs_post_init__(self) -> None:
        """
        Construct one owned interval state after validating its finite horizon.

        Returns:
            None: Starts at rest without simulating ahead of the caller's budget.

        Raises:
            ValueError: If the initial interval or workload is invalid.
        """
        if not 0 <= self.lower <= self.upper <= self.board.width or not 1 <= self.frames <= 10000:
            raise ValueError("Use an ordered in-board initial interval and a bounded frame horizon")
        zero = Bounds.point(0.0)
        self._state = _BoxState(Bounds(canonical_start(self.lower), canonical_start(self.upper)), zero, zero, zero)
        for index, (_, y) in enumerate(self.board.pins):
            self._groups[y] = (*self._groups.get(y, ()), index)
        self._rows = tuple(sorted(self._groups))

    @property
    def finished(self) -> bool:
        """
        Query terminal, ambiguous or horizon-exhausted interval ownership.

        Returns:
            bool: True when more work cannot strengthen this unchanged cell.
        """
        return self._finished

    def advance(self, steps: int) -> None:
        """
        Enclose at most one bounded quantum, stopping at an undecidable physical branch.

        Args:
            steps (int): One through forty thousand native interval steps.

        Returns:
            None: Preserves partial positions and leaves ambiguous mass unresolved.

        Raises:
            ValueError: If the quantum is invalid.
        """
        if type(steps) is not int or not 1 <= steps <= 40000:
            raise ValueError("Use one through forty thousand interval steps per quantum")
        board, state = self.board, self._state
        dt = Bounds.point(1 / 240)
        acceleration = Bounds.point(self.parameters.gravity) * dt
        floor = board.height - board.ball_r
        for _ in range(steps):
            if self._finished:
                break
            if state.y.lower >= floor:
                self._landed, self._finished = True, True
                if state.x.upper < board.width / 2:
                    self._outcome = "left"
                elif state.x.lower >= board.width / 2:
                    self._outcome = "right"
                self._ambiguous = None if self._outcome is not None else self._step
                self._reason = "" if self._outcome is not None else "Terminal side overlaps"
                break
            if state.y.upper >= floor:
                self._finished, self._ambiguous, self._reason = True, self._step, "Floor-crossing step overlaps"
                break
            if self._step % 4 == 0:
                self._positions.append((state.x, state.y))
            state.vy = state.vy + acceleration
            state.x = state.x + state.vx * dt
            state.y = state.y + state.vy * dt
            self._step += 1

            # An overlapping branch ends this enclosure; its entire cell remains available for adaptive splitting.
            if not _walls(state, board, self.parameters.restitution, self.correction):
                self._finished, self._ambiguous, self._reason = True, self._step, "Wall contact or reflection overlaps"
            elif not _divider(state, board, self.parameters.restitution, self.correction):
                self._finished, self._ambiguous, self._reason = True, self._step, "Divider branch overlaps"
            elif not _pins(state, board, self._rows, self._groups, self.parameters.restitution, self.correction):
                self._finished, self._ambiguous, self._reason = True, self._step, "Pin contact or reflection overlaps"
            elif self._step >= self.frames * 4:
                self._finished, self._reason = True, "Fixed horizon exhausted"

    def result(self) -> CellEnvelope:
        """
        Freeze current enclosures without waiting for a complete path.

        Returns:
            CellEnvelope: Partial, ambiguous or absorbing interval evidence with no invented terminal side.
        """
        return CellEnvelope(tuple(self._positions), self._landed, self._outcome, self._ambiguous, self._reason)


def enclose_start(
    board: Board,
    lower: float,
    upper: float,
    parameters: ServerParameters,
    *,
    frames: int = 1800,
    correction: ContactCorrection | None = None,
) -> CellEnvelope:
    """
    Complete the bounded interval rollout using the same resumable implementation.

    Invalid intervals or horizons propagate ValueError. An ambiguous physical
    branch instead returns explicit unresolved evidence.

    Args:
        board (Board): Explicit geometry and original pin order.
        lower (float): Inclusive initial-x cell boundary before source precision.
        upper (float): Inclusive initial-x cell boundary before source precision.
        parameters (ServerParameters): Fixed gravity and restitution.
        frames (int): Bounded future frame horizon.
        correction (ContactCorrection | None): Optional shared contact residual with interval propagation.

    Returns:
        CellEnvelope: Supported positions and unambiguous terminal conclusions only.
    """
    rollout = EnclosureRollout(board, lower, upper, parameters, frames, correction)
    rollout.advance(frames * 4)
    return rollout.result()
