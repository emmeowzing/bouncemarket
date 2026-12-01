"""
Independently implement the published arithmetic order for bounded local comparisons.

The deterministic reference and later pin-nudge source are pinned separately in records.py.
This module does not import or redistribute the upstream server application.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING, Literal

from attrs import define, field, setters

from bouncemarket.physics.server.records import ServerContact, ServerParameters, ServerState, ServerTrace

if TYPE_CHECKING:
    from bouncemarket.game.board import Board
    from bouncemarket.physics.server.contact import ContactCorrection

__all__ = ["simulate_server", "canonical_start", "ServerRollout"]

_STEP_SECONDS = 1 / 240
_STEPS_PER_FRAME = 4
_DEFAULT_PARAMETERS = ServerParameters()


def canonical_start(value: float) -> float:
    """
    Apply the published round-start precision before simulating any motion.

    Args:
        value (float): Finite initial horizontal position.

    Returns:
        float: The same fifteen-significant-digit value retained by the server.
    """
    return float(f"{value:.15g}")


@define
class _State:
    """
    Own the four mutable integration values within one simulation.

    Attributes:
        x (float): Horizontal position.
        y (float): Downward position.
        vx (float): Horizontal velocity.
        vy (float): Downward velocity.
    """

    x: float
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0


def _reflect(
    state: _State,
    nx: float,
    ny: float,
    restitution: float,
    correction: ContactCorrection | None,
    material: Literal["pin", "wall"],
) -> bool:
    """
    Reflect only incoming normal speed using the reference multiplication order.

    Args:
        state (_State): Simulation-owned mutable translational values.
        nx (float): Horizontal unit-normal component.
        ny (float): Downward unit-normal component.
        restitution (float): Retained normal speed fraction.
        correction (ContactCorrection | None): Shared local correction, absent for the exact published control.
        material (Literal["pin", "wall"]): Coarse material class, never an individual pin identity.

    Returns:
        bool: True when incoming velocity was reflected; changes only the owned state's velocity.
    """
    incoming = -(state.vx * nx + state.vy * ny)
    if incoming > 0:
        if correction is not None:
            restitution = correction.coefficient(incoming, -state.vx * ny + state.vy * nx, material, restitution)
        state.vx += (1 + restitution) * incoming * nx
        state.vy += (1 + restitution) * incoming * ny
        return True
    return False


def _pin_candidates(
    board: Board, rows: tuple[float, ...], groups: dict[float, tuple[int, ...]], y: float, *, upper: float | None = None
) -> list[int]:
    """
    Select a conservative vertical broad phase while preserving original pin order.

    Args:
        board (Board): Explicit pin and ball geometry.
        rows (tuple[float, ...]): Sorted distinct pin heights.
        groups (dict[float, tuple[int, ...]]): Original pin indices grouped by height.
        y (float): Current center height after earlier corrections.
        upper (float | None): Optional upper center height when enclosing an initial interval.

    Returns:
        list[int]: Ordered superset of pins that can contact this position.
    """
    radius = board.ball_r + board.pin_r
    high = y if upper is None else upper
    margin = 8 * math.ulp(max(abs(y), abs(high), radius, 1.0))
    selected = rows[bisect_left(rows, y - radius - margin) : bisect_right(rows, high + radius + margin)]
    return sorted(index for row in selected for index in groups[row])


@define
class ServerRollout:
    """
    Advance one independent published-step path in bounded quanta, retaining an absorbing landing.

    Attributes:
        board (Board): Observed board geometry in pixels and original pin order.
        start_x (float): Finite launch position; source precision is applied once.
        parameters (ServerParameters): Explicit gravity and normal restitution.
        frames (int): Maximum retained frames, between one and ten thousand.
        sample_hz (int): Retained state rate, 60, 120 or native 240 Hz; integration remains exactly 240 Hz.
        correction (ContactCorrection | None): Optional shared restitution residual; None retains zero learned weights.
        initial_state (ServerState | None): Explicit observed-state continuation; None retains the canonical resting launch.
        nudge (float): Upstream pin-direction standard deviation in radians; zero retains the deterministic control.
        seed (int): Explicit seed for this path's independent pin-direction generator.
        states (list[ServerState]): Cursor-owned samples, excluding the terminal crossing.
        contacts (list[ServerContact]): Cursor-owned contact audit in source order.
        close_frame (int | None): First modeled close time at the retained sample cadence.
    """

    board: Board = field(on_setattr=setters.frozen)
    start_x: float = field(on_setattr=setters.frozen)
    parameters: ServerParameters = field(factory=ServerParameters, on_setattr=setters.frozen)
    frames: int = field(default=10000, on_setattr=setters.frozen)
    sample_hz: int = field(default=60, on_setattr=setters.frozen)
    correction: ContactCorrection | None = field(default=None, on_setattr=setters.frozen)
    initial_state: ServerState | None = field(default=None, kw_only=True, on_setattr=setters.frozen)
    nudge: float = field(default=0.0, kw_only=True, on_setattr=setters.frozen)
    seed: int = field(default=0, kw_only=True, on_setattr=setters.frozen)
    states: list[ServerState] = field(factory=list, init=False)
    contacts: list[ServerContact] = field(factory=list, init=False)
    close_frame: int | None = field(default=None, init=False)
    _state: _State = field(init=False, repr=False)
    _groups: dict[float, tuple[int, ...]] = field(factory=dict, init=False, repr=False)
    _rows: tuple[float, ...] = field(default=(), init=False, repr=False)
    _step: int = field(default=0, init=False)
    _length: float = field(init=False, repr=False)
    _turns: random.Random | None = field(default=None, init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        """
        Validate explicit inputs and construct only this path's integration state.

        Returns:
            None: Applies source precision once and retains original pin ordering.

        Raises:
            ValueError: If launch, cadence or horizon is outside the supported domain.
        """
        if (
            type(self.frames) is not int
            or not 1 <= self.frames <= 10000
            or not math.isfinite(self.start_x)
            or not 0 <= self.start_x <= self.board.width
            or self.sample_hz not in {60, 120, 240}
            or not math.isfinite(self.nudge)
            or not 0 <= self.nudge <= 1
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**64
        ):
            raise ValueError("Use a finite in-board launch and one-to-ten-thousand frames")
        if self.initial_state is None:
            self._state = _State(canonical_start(self.start_x))
        else:
            state = self.initial_state
            if (
                not all(math.isfinite(value) for value in (state.x, state.y, state.vx, state.vy))
                or state.x != self.start_x
                or not -self.board.ball_r <= state.y <= self.board.height
                or max(abs(state.vx), abs(state.vy)) > 10000
            ):
                raise ValueError("A continuation requires finite bounded position/velocity and its matching initial x")
            self._state = _State(state.x, state.y, state.vx, state.vy)
        self._length = math.sqrt(self.board.wall_slant**2 + self.board.height**2)
        self._turns = random.Random(self.seed) if self.nudge else None
        for index, (_, y) in enumerate(self.board.pins):
            self._groups[y] = (*self._groups.get(y, ()), index)
        self._rows = tuple(sorted(self._groups))

    @classmethod
    def from_state(
        cls,
        board: Board,
        state: ServerState,
        parameters: ServerParameters = _DEFAULT_PARAMETERS,
        *,
        frames: int = 10000,
        sample_hz: int = 60,
        correction: ContactCorrection | None = None,
    ) -> ServerRollout:
        """
        Continue an explicit physical state with the same native arithmetic, contact order and bounded integration ownership.

        Args:
            board (Board): Fixed observed geometry and source pin order.
            state (ServerState): Caller-owned exact candidate state; its existing precision is retained.
            parameters (ServerParameters): Explicit gravity and reference restitution.
            frames (int): Local continuation horizon, one through ten thousand retained frames.
            sample_hz (int): Retained state rate, 60, 120 or 240 Hz.
            correction (ContactCorrection | None): Optional passive contact law, fixed before continuation.

        Returns:
            ServerRollout: New independently owned cursor with native steps and contact times relative to this state.
        """
        return cls(board, state.x, parameters, frames, sample_hz, correction, initial_state=state)

    @property
    def native_steps(self) -> int:
        """
        Read consumed integration work without copying retained states or contacts.

        Returns:
            int: Number of native 240 Hz steps completed by this cursor.
        """
        return self._step

    @property
    def current_state(self) -> ServerState:
        """
        Copy the current integration state without advancing or exposing mutable ownership.

        Returns:
            ServerState: Immutable position and velocity at the last completed native step.
        """
        return ServerState(self._state.x, self._state.y, self._state.vx, self._state.vy)

    @property
    def finished(self) -> bool:
        """
        Detect a landed or horizon-exhausted path without advancing it.

        Returns:
            bool: True only when no subsequent quantum may change this trajectory.
        """
        return self._state.y >= self.board.height - self.board.ball_r or self._step >= self.frames * (240 // self.sample_hz)

    def advance(self, steps: int) -> None:
        """
        Perform at most the requested number of native steps without resetting a partial path.

        Args:
            steps (int): Positive deterministic quantum, at most forty thousand native steps.

        Returns:
            None: Updates only owned state; advancing an absorbing landing is a no-op.

        Raises:
            ValueError: If the quantum is invalid or a contact normal is singular.
        """
        if type(steps) is not int or not 1 <= steps <= 40000:
            raise ValueError("Use one through forty thousand native steps per rollout quantum")
        board, state = self.board, self._state
        nx, ny = board.height / self._length, -board.wall_slant / self._length
        radius = board.ball_r + board.pin_r
        sample_steps = 240 // self.sample_hz
        for _ in range(steps):
            if self.finished:
                break
            step = self._step
            if step % _STEPS_PER_FRAME == 0 and self.close_frame is None and round(state.y, 1) > board.last_row_y:
                self.close_frame = max(0, (step // _STEPS_PER_FRAME - 12) * self.sample_hz // 60)
            if step % sample_steps == 0:
                self.states.append(ServerState(state.x, state.y, state.vx, state.vy))
            state.vy += self.parameters.gravity * _STEP_SECONDS
            state.x += state.vx * _STEP_SECONDS
            state.y += state.vy * _STEP_SECONDS
            self._step += 1

            # Preserve the published arithmetic and contact order, including both pre-correction wall distances.
            distances = (
                (state.x * board.height - state.y * board.wall_slant) / self._length,
                ((board.width - state.x) * board.height - state.y * board.wall_slant) / self._length,
            )
            for normal_x, distance, name in ((nx, distances[0], "wall:left"), (-nx, distances[1], "wall:right")):
                if distance < board.ball_r:
                    state.x += normal_x * (board.ball_r - distance)
                    state.y += ny * (board.ball_r - distance)
                    _reflect(state, normal_x, ny, self.parameters.restitution, self.correction, "wall")
                    self.contacts.append(ServerContact(step + 1, name, math.atan2(ny, normal_x)))

            if state.y > board.last_row_y and abs(state.x - board.width / 2) < board.ball_r:
                side = 1 if state.x > board.width / 2 else -1
                restitution = self.parameters.restitution
                if self.correction is not None:
                    restitution = self.correction.coefficient(abs(state.vx), state.vy, "wall", restitution)
                state.x = board.width / 2 + side * board.ball_r
                state.vx = side * abs(state.vx) * restitution
                self.contacts.append(ServerContact(step + 1, "divider", 0.0 if side > 0 else math.pi))

            # A correction can expose a later pin; preserve source order without revisiting an earlier index.
            pending = _pin_candidates(board, self._rows, self._groups, state.y)
            last = -1
            while pending:
                index = pending.pop(0)
                if index <= last:
                    continue
                last = index
                pin_x, pin_y = board.pins[index]
                dx, dy = state.x - pin_x, state.y - pin_y
                distance = math.sqrt(dx * dx + dy * dy)
                if distance >= radius:
                    continue
                if distance == 0:
                    raise ValueError("A candidate passes exactly through a pin center; its contact normal is undefined")
                normal_x, normal_y = dx / distance, dy / distance
                state.x = pin_x + normal_x * radius
                state.y = pin_y + normal_y * radius
                reflected = _reflect(state, normal_x, normal_y, self.parameters.restitution, self.correction, "pin")

                # Match the upstream seeded half-angle arithmetic and consume draws only on incoming pin impacts.
                if reflected and self._turns is not None:
                    reach = self.nudge * math.sqrt(3) / 2
                    tangent = (2 * self._turns.random() - 1) * reach
                    cosine, sine = (1 - tangent * tangent) / (1 + tangent * tangent), 2 * tangent / (1 + tangent * tangent)
                    state.vx, state.vy = state.vx * cosine - state.vy * sine, state.vx * sine + state.vy * cosine
                self.contacts.append(ServerContact(step + 1, f"pin:{index}", math.atan2(normal_y, normal_x)))
                pending = [candidate for candidate in _pin_candidates(board, self._rows, self._groups, state.y) if candidate > last]

    def trace(self) -> ServerTrace:
        """
        Freeze the current path without advancing or averaging any alternatives.

        Returns:
            ServerTrace: Partial or absorbing terminal evidence for this start alone.
        """
        landed = self._state.y >= self.board.height - self.board.ball_r
        outcome: Literal["left", "right"] | None = None if not landed else "left" if self._state.x < self.board.width / 2 else "right"
        return ServerTrace(
            canonical_start(self.start_x) if self.initial_state is None else self.start_x,
            tuple(self.states),
            tuple(self.contacts),
            landed,
            self._state.x if landed else None,
            outcome,
            self.close_frame,
            self._step,
        )


def simulate_server(
    board: Board,
    start_x: float,
    parameters: ServerParameters = _DEFAULT_PARAMETERS,
    *,
    frames: int = 10000,
    sample_hz: int = 60,
    correction: ContactCorrection | None = None,
) -> ServerTrace:
    """
    Complete a bounded resting launch using the same resumable native-step implementation.

    Invalid launches, horizons and singular contact normals propagate ValueError
    without returning a completed trace.

    Args:
        board (Board): Explicit observed geometry and original pin order.
        start_x (float): Finite launch position; source precision is applied once.
        parameters (ServerParameters): Fixed gravity and normal restitution.
        frames (int): Maximum retained frames, one through ten thousand.
        sample_hz (int): Retained sample rate, 60, 120 or native 240 Hz.
        correction (ContactCorrection | None): Shared contact residual, absent for the zero-weight published control.

    Returns:
        ServerTrace: Independent candidate motion, contacts and explicit terminal status.
    """
    rollout = ServerRollout(board, start_x, parameters, frames, sample_hz, correction)
    rollout.advance(frames * (240 // sample_hz))
    return rollout.trace()
