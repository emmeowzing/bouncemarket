"""
Resume the hash-pinned upstream mechanical solver with explicitly supplied future pin draws.
"""

from __future__ import annotations

import ast
import math
import random
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from attrs import frozen
from bouncemarket.trajectories.serialization import record_converter

from bouncemarket_collector.exceptions import ReplayError
from bouncemarket_collector.generation import GeneratedLaunch, GenerationSettings
from bouncemarket_collector.upstream import SourceLock, load_engine, verify_source

if TYPE_CHECKING:
    from cattrs import Converter

__all__ = [
    "PhysicsState",
    "PinContact",
    "SimulationTrace",
    "RandomDraws",
    "PerturbedDraws",
    "simulate_state",
    "simulate_launch",
    "verify_launch",
    "state_at_frame",
    "continuation_draws",
]


class RandomDraws(Protocol):
    """
    Supply one uniform future draw per actual stochastic pin reflection.
    """

    def random(self) -> float:
        """
        Return the next caller-owned draw.

        Returns:
            float: Uniform input in the half-open interval [0, 1).
        """
        ...


@frozen
class PhysicsState:
    """
    Retain the complete mechanical state at the start of a native integration step.

    Attributes:
        x (float): Unrounded horizontal position in pixels.
        y (float): Unrounded downward position in pixels.
        vx (float): Horizontal velocity in pixels per second.
        vy (float): Downward velocity in pixels per second.
        step (int): Number of completed 240 Hz integration steps.
    """

    x: float
    y: float
    vx: float
    vy: float
    step: int

    def __attrs_post_init__(self) -> None:
        """
        Reject nonfinite states and invalid integration phases.

        Returns:
            None: Validates the immutable state without reading board or random state.

        Raises:
            ReplayError: If a state cannot be represented by the supported replay contract.
        """
        if any(not math.isfinite(value) for value in (self.x, self.y, self.vx, self.vy)) or type(self.step) is not int or self.step < 0:
            raise ReplayError("Use finite mechanical coordinates/velocities and a nonnegative native step")


@frozen
class PinContact:
    """
    Identify an actual pin reflection before its optional random turn.

    Attributes:
        step (int): Completed native step containing the reflection.
        pin_index (int): Zero-based identity in the pinned upstream pin order.
    """

    step: int
    pin_index: int


@frozen
class SimulationTrace:
    """
    Retain native frame states and mechanical termination without adding an observed endpoint.

    Attributes:
        frames (tuple[tuple[float, float, float, float], ...]): Unrounded x/y/vx/vy at native served-frame phases, or empty if omitted.
        outcome (Literal["left", "right"]): Upstream landing side after the native floor crossing.
        terminal (PhysicsState): Actual mechanical state after termination, separate from served observations.
        contacts (tuple[PinContact, ...]): Ordered pin reflections; wall/divider contacts consume no random draws.
        first_frame_step (int): Initial phase used to interpret retained frame times.
    """

    frames: tuple[tuple[float, float, float, float], ...]
    outcome: Literal["left", "right"]
    terminal: PhysicsState
    contacts: tuple[PinContact, ...]
    first_frame_step: int


class PerturbedDraws:
    """
    Replace one draw while preserving every other uniform by future contact index.
    """

    def __init__(self, seed: int, contact: int, replacement: float) -> None:
        """
        Own the matched base generator and one explicit intervention.

        Args:
            seed (int): Explicit base future-stream seed.
            contact (int): One-based future pin-reflection draw to replace.
            replacement (float): Independently selected uniform value in [0, 1).

        Raises:
            ReplayError: If the intervention index or replacement is invalid.
        """
        if type(contact) is not int or contact < 1 or not math.isfinite(replacement) or not 0 <= replacement < 1:
            raise ReplayError("Use a positive contact index and a finite replacement uniform in [0, 1)")
        self._generator = random.Random(seed)
        self._contact = contact
        self._replacement = replacement
        self._index = 0

    def random(self) -> float:
        """
        Advance the base stream even when replacing the selected draw.

        Returns:
            float: Intervention value at one index and the unchanged base draw elsewhere.
        """
        self._index += 1
        value = self._generator.random()
        return self._replacement if self._index == self._contact else value


class _CheckedDraws:
    """
    Validate caller-owned uniforms at the native stochastic boundary.
    """

    def __init__(self, source: RandomDraws) -> None:
        """
        Retain the caller's explicit stream without consuming it.

        Args:
            source (RandomDraws): Caller-owned future uniforms.

        """
        self._source = source

    def random(self) -> float:
        """
        Require the uniform domain before the solver uses a draw.

        Returns:
            float: Original finite uniform without changing its value.

        Raises:
            ReplayError: If a supplied stream leaves [0, 1).
        """
        value = self._source.random()
        if not math.isfinite(value) or not 0 <= value < 1:
            raise ReplayError("Future pin draws must be finite uniforms in [0, 1)")
        return value


def _target(statement: ast.stmt, names: tuple[str, ...]) -> bool:
    """
    Recognize a reviewed top-level assignment without matching source text.

    Args:
        statement (ast.stmt): One statement in the pinned upstream routine.
        names (tuple[str, ...]): Exact ordered target names.

    Returns:
        bool: Whether a single simple or tuple assignment has exactly those targets.
    """
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return False
    target = statement.targets[0]
    values = target.elts if isinstance(target, ast.Tuple) else [target]
    return (
        all(isinstance(value, ast.Name) for value in values) and tuple(value.id for value in values if isinstance(value, ast.Name)) == names
    )


def _slot(index: int) -> ast.Subscript:
    """
    Read one field from the explicit native initial-state tuple.

    Args:
        index (int): Zero-based mechanical-state field.

    Returns:
        ast.Subscript: Load expression without any ambient state.
    """
    return ast.Subscript(ast.Name("_replay_initial", ast.Load()), ast.Constant(index), ast.Load())


def _instrument(function: ast.FunctionDef) -> ast.FunctionDef:
    """
    Add state initialization, observation controls, contact receipts and a bounded stop to reviewed native arithmetic.

    Args:
        function (ast.FunctionDef): Freshly parsed upstream simulate_drop definition.

    Returns:
        ast.FunctionDef: Private resumable function; existing physics expressions and their order are preserved.

    Raises:
        ReplayError: If the pinned routine no longer has the expected structural contract.
    """
    if [argument.arg for argument in function.args.args] != ["start_x", "gravity", "bounce", "nudge", "nudge_seed"]:
        raise ReplayError("Pinned solver signature differs from the reviewed replay contract")
    replacements: dict[tuple[str, ...], ast.expr] = {
        ("turns",): ast.Name("_replay_draws", ast.Load()),
        ("x", "y"): ast.Tuple([_slot(0), _slot(1)], ast.Load()),
    }
    replacements[("vx", "vy")] = ast.Tuple([_slot(2), _slot(3)], ast.Load())
    replacements[("step",)] = _slot(4)
    for names, value in replacements.items():
        selected = [statement for statement in function.body if _target(statement, names)]
        if len(selected) != 1 or not isinstance(selected[0], ast.Assign):
            raise ReplayError("Pinned solver initialization differs from the reviewed replay contract")
        selected[0].value = value

    # Frame retention has no effect on arithmetic, while replay budgets bound a malformed or stalled path.
    loops = [statement for statement in function.body if isinstance(statement, ast.While)]
    if len(loops) != 1 or not isinstance(loops[0].body[0], ast.If):
        raise ReplayError("Pinned solver loop differs from the reviewed replay contract")
    loop = loops[0]
    frame_branch = loop.body[0]
    if not isinstance(frame_branch, ast.If):
        raise ReplayError("Pinned solver frame phase is unavailable")
    frame_branch.test = ast.BoolOp(ast.And(), [ast.Name("_replay_frames", ast.Load()), frame_branch.test])
    loop.body.insert(
        0,
        ast.If(
            ast.Compare(ast.Name("step", ast.Load()), [ast.GtE()], [ast.Name("_replay_limit", ast.Load())]),
            [
                ast.Raise(
                    ast.Call(
                        ast.Name("_ReplayError", ast.Load()), [ast.Constant("Native replay exhausted its integration-step budget")], []
                    ),
                    None,
                )
            ],
            [],
        ),
    )
    function.body.insert(function.body.index(loop), ast.Assign([ast.Name("_replay_contacts", ast.Store())], ast.List([], ast.Load())))

    # Count exactly the positive-speed pin reflections that own upstream random draws, including noise-off controls.
    pin_loops = [
        node for node in ast.walk(loop) if isinstance(node, ast.For) and isinstance(node.iter, ast.Name) and node.iter.id == "PINS"
    ]
    if len(pin_loops) != 1:
        raise ReplayError("Pinned solver pin iteration differs from the reviewed replay contract")
    pin_loop = pin_loops[0]
    pin_loop.target = ast.Tuple([ast.Name("_replay_pin", ast.Store()), pin_loop.target], ast.Store())
    pin_loop.iter = ast.Call(ast.Name("enumerate", ast.Load()), [ast.Name("PINS", ast.Load())], [])
    turning = [
        node for node in ast.walk(pin_loop) if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "turns"
    ]
    parents = [node for node in ast.walk(pin_loop) if isinstance(node, ast.If) and turning and turning[0] in node.body]
    if len(turning) != 1 or len(parents) != 1:
        raise ReplayError("Pinned solver stochastic contact branch differs from the reviewed replay contract")
    parents[0].body.insert(
        parents[0].body.index(turning[0]),
        ast.Expr(
            ast.Call(
                ast.Attribute(ast.Name("_replay_contacts", ast.Load()), "append", ast.Load()),
                [ast.Tuple([ast.Name("step", ast.Load()), ast.Name("_replay_pin", ast.Load())], ast.Load())],
                [],
            )
        ),
    )
    returned = function.body[-1]
    if (
        not isinstance(returned, ast.Return)
        or not isinstance(returned.value, ast.Tuple)
        or [node.id for node in returned.value.elts if isinstance(node, ast.Name)] != ["states", "bucket"]
    ):
        raise ReplayError("Pinned solver result differs from the reviewed replay contract")
    returned.value = ast.Tuple(
        [
            ast.Name("states", ast.Load()),
            ast.Name("bucket", ast.Load()),
            ast.Tuple([ast.Name(name, ast.Load()) for name in ("x", "y", "vx", "vy", "step")], ast.Load()),
            ast.Name("_replay_contacts", ast.Load()),
        ],
        ast.Load(),
    )
    function.name = "_resume_drop"
    function.args.args.extend(
        ast.arg(name, annotation=None, type_comment=None)
        for name in ("_replay_initial", "_replay_draws", "_replay_frames", "_replay_limit")
    )
    function.args.defaults = []
    return function


@cache
def _native(source: Path, definition: SourceLock) -> Callable[..., object]:
    """
    Compile a private instrumented function from verified runtime source.

    Args:
        source (Path): Existing ignored source cache.
        definition (SourceLock): Explicit reviewed source identities.

    Returns:
        Callable[..., object]: Private dynamic boundary; its outputs are strictly structured by the caller.

    Raises:
        ReplayError: If the expected simulation definition is unavailable.
    """
    verify_source(source, definition=definition)
    engine = load_engine(source, definition)
    if (
        definition.physics_hz <= 0
        or definition.served_hz <= 0
        or definition.physics_hz % definition.served_hz != 0
        or getattr(engine, "STEPS_PER_FRAME", None) != definition.physics_hz // definition.served_hz
        or getattr(engine, "DT", None) != 1 / definition.physics_hz
    ):
        raise ReplayError("Native cadence differs from the explicit source lock")
    parsed = ast.parse((source / "physics.py").read_bytes())
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name == "simulate_drop"]
    if len(functions) != 1:
        raise ReplayError("Pinned source must contain one simulate_drop definition")
    module = ast.fix_missing_locations(ast.Module([_instrument(functions[0])], type_ignores=[]))
    scope: dict[str, object] = dict(engine.__dict__)
    scope["_ReplayError"] = ReplayError
    exec(compile(module, f"<pinned-upstream-replay-{definition.revision}>", "exec"), scope)
    candidate = scope["_resume_drop"]
    if not callable(candidate):
        raise ReplayError("Instrumented native replay is not callable")
    return candidate


@cache
def _converter() -> Converter:
    """
    Own one strict conversion setup per replay process.

    Returns:
        Converter: Strict immutable-result boundary without decoded-payload caching.
    """
    return record_converter()


def simulate_state(
    source: Path,
    definition: SourceLock,
    settings: GenerationSettings,
    state: PhysicsState,
    draws: RandomDraws | None,
    *,
    retain_frames: bool = True,
    step_limit: int = 50000,
) -> SimulationTrace:
    """
    Resume native mechanical state with explicitly owned future randomness.

    Args:
        source (Path): Verified ignored upstream cache.
        definition (SourceLock): Explicit pinned solver/board contract.
        settings (GenerationSettings): Fixed gravity, restitution and pin-turn scale.
        state (PhysicsState): Complete mechanical state before a native step; no secret PRNG state is inferred.
        draws (RandomDraws | None): Fresh or coupled uniform stream, or None for no future turns.
        retain_frames (bool): Whether to retain native full-precision served-frame states.
        step_limit (int): Absolute native integration-step bound, at most 1000000.

    Returns:
        SimulationTrace: Original upstream side, terminal state, optional frames and exact reflected-pin identities.

    Raises:
        ReplayError: If phase/budget/source/state/result violates the supported contract.
    """
    if type(step_limit) is not int or not state.step < step_limit <= 1000000:
        raise ReplayError("Use an integration budget above the snapshot step and at most 1000000")
    if definition.served_hz <= 0 or definition.physics_hz <= 0 or definition.physics_hz % definition.served_hz:
        raise ReplayError("Use a positive integral native-to-served cadence")
    stride = definition.physics_hz // definition.served_hz
    if state.step % stride != 0:
        raise ReplayError("Retained snapshots must start on the native served-frame phase")
    initial = (state.x, state.y, state.vx, state.vy, state.step)
    returned = _native(source, definition)(
        state.x,
        settings.gravity,
        settings.bounce,
        settings.nudge,
        None,
        initial,
        _CheckedDraws(draws) if settings.nudge and draws is not None else None,
        retain_frames,
        step_limit,
    )
    frames, outcome, terminal, contacts = _converter().structure(
        returned,
        tuple[
            tuple[tuple[float, float, float, float], ...],
            Literal["left", "right"],
            tuple[float, float, float, float, int],
            tuple[tuple[int, int], ...],
        ],
    )
    if (
        any(not math.isfinite(value) for frame in frames for value in frame)
        or any(step <= state.step or pin < 0 for step, pin in contacts)
        or terminal[4] < state.step
    ):
        raise ReplayError("Native replay returned invalid frame, contact or termination evidence")
    return SimulationTrace(frames, outcome, PhysicsState(*terminal), tuple(PinContact(*contact) for contact in contacts), state.step)


def simulate_launch(source: Path, definition: SourceLock, settings: GenerationSettings, launch: GeneratedLaunch) -> SimulationTrace:
    """
    Run the instrumented solver from the exact archived launch inputs.

    Args:
        source (Path): Verified ignored upstream cache.
        definition (SourceLock): Explicit pinned source contract.
        settings (GenerationSettings): Fixed physical settings.
        launch (GeneratedLaunch): Exact deterministic local launch and turn seed.

    Returns:
        SimulationTrace: Native original-seed full-state path without altered physics arithmetic.
    """
    draws = random.Random(launch.nudge_seed) if settings.nudge else None
    return simulate_state(source, definition, settings, PhysicsState(launch.start_x, 0.0, 0.0, 0.0, 0), draws)


def verify_launch(source: Path, definition: SourceLock, settings: GenerationSettings, launch: GeneratedLaunch) -> SimulationTrace:
    """
    Compare every original full-state frame with the resumable adapter before using a launch.

    Args:
        source (Path): Verified ignored upstream source.
        definition (SourceLock): Explicit pinned board/solver contract.
        settings (GenerationSettings): Identical physical inputs for both executions.
        launch (GeneratedLaunch): Exact local original launch and pin-turn seed.

    Returns:
        SimulationTrace: Adapter trace whose full native frames and outcome equal the untouched upstream routine.

    Raises:
        ReplayError: If the native function is missing or arithmetic/observation results differ.
    """
    verify_source(source, definition=definition)
    function: object = getattr(load_engine(source, definition), "simulate_drop", None)
    if not callable(function):
        raise ReplayError("Original pinned simulate_drop is unavailable")
    raw: object = function(launch.start_x, settings.gravity, settings.bounce, settings.nudge, launch.nudge_seed)
    expected = _converter().structure(raw, tuple[tuple[tuple[float, float, float, float], ...], Literal["left", "right"]])
    observed = simulate_launch(source, definition, settings, launch)
    if (observed.frames, observed.outcome) != expected:
        raise ReplayError("Resumable adapter differs from original upstream full-state frames or outcome")
    return observed


def state_at_frame(trace: SimulationTrace, index: int, definition: SourceLock) -> PhysicsState:
    """
    Bind a stored full-state frame to its exact native integration phase.

    Args:
        trace (SimulationTrace): Trace retaining its native served-frame states.
        index (int): Zero-based retained frame index.
        definition (SourceLock): Cadence contract used by the solver.

    Returns:
        PhysicsState: Exact pre-step x/y/vx/vy and completed-step count.

    Raises:
        ReplayError: If the requested frame is absent.
    """
    if type(index) is not int or not 0 <= index < len(trace.frames):
        raise ReplayError("Snapshot frame is absent from the retained native trace")
    return PhysicsState(*trace.frames[index], trace.first_frame_step + index * (definition.physics_hz // definition.served_hz))


def continuation_draws(trace: SimulationTrace, state: PhysicsState, seed: int) -> random.Random:
    """
    Reconstruct the original future stream for an exact continuation acceptance check.

    Args:
        trace (SimulationTrace): Original-seed full trace and pin-reflection receipts.
        state (PhysicsState): Snapshot at a retained frame boundary in that trace.
        seed (int): Original local synthetic turn seed, excluded from predictive model inputs.

    Returns:
        random.Random: Caller-owned generator advanced past all reflections preceding the snapshot.
    """
    generator = random.Random(seed)
    for contact in trace.contacts:
        if contact.step <= state.step:
            generator.random()
    return generator
