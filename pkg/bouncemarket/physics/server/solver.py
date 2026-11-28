"""
Independently implement the published arithmetic order for bounded local comparisons.

The reference is Minh-Anh/bouncemarket app.py at the pinned revision in records.py.
This module does not import or redistribute the upstream server application.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from typing import TYPE_CHECKING, Literal

from attrs import define

from bouncemarket.physics.server.records import ServerContact, ServerParameters, ServerState, ServerTrace

if TYPE_CHECKING:
    from bouncemarket.game.board import Board

__all__ = ["simulate_server", "canonical_start"]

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


def _reflect(state: _State, nx: float, ny: float, restitution: float) -> None:
    """
    Reflect only incoming normal speed using the reference multiplication order.

    Args:
        state (_State): Simulation-owned mutable translational values.
        nx (float): Horizontal unit-normal component.
        ny (float): Downward unit-normal component.
        restitution (float): Retained normal speed fraction.

    Returns:
        None: Changes velocity only when it points into the contact.
    """
    incoming = -(state.vx * nx + state.vy * ny)
    if incoming > 0:
        state.vx += (1 + restitution) * incoming * nx
        state.vy += (1 + restitution) * incoming * ny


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


def simulate_server(
    board: Board, start_x: float, parameters: ServerParameters = _DEFAULT_PARAMETERS, *, frames: int = 10000, sample_hz: int = 60
) -> ServerTrace:
    """
    Simulate a resting launch with fixed 240 Hz updates and four steps per published frame.

    Args:
        board (Board): Observed board geometry in pixels and original pin order.
        start_x (float): Finite launch position; source precision is applied once.
        parameters (ServerParameters): Explicit gravity and normal restitution.
        frames (int): Maximum retained frames, between one and ten thousand.
        sample_hz (int): Retained state rate, 60, 120 or native 240 Hz; integration remains exactly 240 Hz.

    Returns:
        ServerTrace: Candidate motion, contacts, close frame, and an explicit terminal status.

    Raises:
        ValueError: If inputs are invalid or the exact contact normal is undefined.
    """
    if (
        type(frames) is not int
        or not 1 <= frames <= 10000
        or not math.isfinite(start_x)
        or not 0 <= start_x <= board.width
        or sample_hz not in {60, 120, 240}
    ):
        raise ValueError("Use a finite in-board launch and one-to-ten-thousand frames")
    initial = canonical_start(start_x)
    state = _State(initial)
    length = math.sqrt(board.wall_slant**2 + board.height**2)
    nx, ny = board.height / length, -board.wall_slant / length
    radius = board.ball_r + board.pin_r
    groups: dict[float, tuple[int, ...]] = {}
    for index, (_, y) in enumerate(board.pins):
        groups[y] = (*groups.get(y, ()), index)
    rows = tuple(sorted(groups))
    states: list[ServerState] = []
    contacts: list[ServerContact] = []
    close_frame: int | None = None
    steps_done = 0

    # Preserve operation and contact order. Extra contact records never feed back into integration.
    sample_steps = 240 // sample_hz
    for step in range(frames * sample_steps):
        if state.y >= board.height - board.ball_r:
            break
        if step % _STEPS_PER_FRAME == 0 and close_frame is None and round(state.y, 1) > board.last_row_y:
            close_frame = max(0, (step // _STEPS_PER_FRAME - 12) * sample_hz // 60)
        if step % sample_steps == 0:
            states.append(ServerState(state.x, state.y, state.vx, state.vy))
        state.vy += parameters.gravity * _STEP_SECONDS
        state.x += state.vx * _STEP_SECONDS
        state.y += state.vy * _STEP_SECONDS
        steps_done = step + 1

        # Both wall distances are evaluated before either wall correction in the reference solver.
        distances = (
            (state.x * board.height - state.y * board.wall_slant) / length,
            ((board.width - state.x) * board.height - state.y * board.wall_slant) / length,
        )
        for normal_x, distance, name in ((nx, distances[0], "wall:left"), (-nx, distances[1], "wall:right")):
            if distance < board.ball_r:
                state.x += normal_x * (board.ball_r - distance)
                state.y += ny * (board.ball_r - distance)
                _reflect(state, normal_x, ny, parameters.restitution)
                contacts.append(ServerContact(step + 1, name, math.atan2(ny, normal_x)))

        if state.y > board.last_row_y and abs(state.x - board.width / 2) < board.ball_r:
            side = 1 if state.x > board.width / 2 else -1
            state.x = board.width / 2 + side * board.ball_r
            state.vx = side * abs(state.vx) * parameters.restitution
            contacts.append(ServerContact(step + 1, "divider", 0.0 if side > 0 else math.pi))

        # A correction can expose a later pin. Re-query after contact and never revisit an earlier index.
        pending = _pin_candidates(board, rows, groups, state.y)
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
            _reflect(state, normal_x, normal_y, parameters.restitution)
            contacts.append(ServerContact(step + 1, f"pin:{index}", math.atan2(normal_y, normal_x)))
            pending = [candidate for candidate in _pin_candidates(board, rows, groups, state.y) if candidate > last]

    landed = state.y >= board.height - board.ball_r
    outcome: Literal["left", "right"] | None = None if not landed else "left" if state.x < board.width / 2 else "right"
    return ServerTrace(initial, tuple(states), tuple(contacts), landed, state.x if landed else None, outcome, close_frame, steps_done)
