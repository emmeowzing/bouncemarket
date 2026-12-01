"""
Project bounded stochastic continuations from measured prefixes without admitting buffered future positions.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections.abc import Callable

from attrs import frozen

from bouncemarket.physics.observations import prefix_state
from bouncemarket.physics.server.records import ServerState
from bouncemarket.physics.server.solver import ServerRollout
from bouncemarket.trajectories.records import Sample, Trajectory

__all__ = ["ProjectionSettings", "OpenMarketPath", "OpportunityProjection", "project_market_paths"]


@frozen
class ProjectionSettings:
    """
    Bound conditional physical work independently of purchase authorization.

    Attributes:
        members (int): Equally weighted continuation hypotheses, one through 64.
        horizon_frames (int): Maximum continuation samples per member, 24 through 1800.
        native_steps (int): Shared 240 Hz integration budget, 64 through 100000.
        seconds (float): Shared wall-clock budget in seconds, above zero and at most one.
        seed (int): Explicit reproducible sampling seed, below 2**32.
    """

    members: int = 8
    horizon_frames: int = 360
    native_steps: int = 4096
    seconds: float = 0.02
    seed: int = 19

    def __attrs_post_init__(self) -> None:
        """
        Reject unbounded work before constructing any physical cursor.

        Returns:
            None: Validates the supported finite projection domain.

        Raises:
            ValueError: If an integration or sampling limit is invalid.
        """
        if (
            type(self.members) is not int
            or not 1 <= self.members <= 64
            or type(self.horizon_frames) is not int
            or not 24 <= self.horizon_frames <= 1800
            or type(self.native_steps) is not int
            or not 64 <= self.native_steps <= 100000
            or not math.isfinite(self.seconds)
            or not 0 < self.seconds <= 1
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError("Use bounded members, horizon, native steps, positive seconds and a nonnegative 32-bit seed")


@frozen
class OpenMarketPath:
    """
    Retain only modeled observations that precede the upstream market-close boundary.

    Attributes:
        states (tuple[ServerState, ...]): Future samples after the current observation, excluding the close frame and later states.
        closed (bool): Whether this hypothesis reached a known market-close boundary; false preserves an unresolved tail.
        close_after_frames (int | None): Relative close frame under this hypothesis, absent before crossing is established.
        unavailable_reason (str): Numerical failure for this member, with its unresolved weight retained.
    """

    states: tuple[ServerState, ...]
    closed: bool
    close_after_frames: int | None
    unavailable_reason: str = ""


@frozen
class OpportunityProjection:
    """
    Account for every requested hypothesis and its actual bounded physical work.

    Attributes:
        paths (tuple[OpenMarketPath, ...]): All equal-weight members, including empty or unresolved members.
        native_steps (int): Total integration steps actually performed across members.
        elapsed_seconds (float): Observed projection duration from the injected monotonic clock.
    """

    paths: tuple[OpenMarketPath, ...]
    native_steps: int
    elapsed_seconds: float


def project_market_paths(
    trajectory: Trajectory,
    frame: int,
    settings: ProjectionSettings,
    *,
    seed: int,
    clock: Callable[[], float],
) -> OpportunityProjection:
    """
    Continue quantization-jittered three-position states with independent upstream pin nudges.

    Args:
        trajectory (Trajectory): Caller-owned record; settlement, arrivals and samples after frame are never used.
        frame (int): Exact measured cutoff with at least three consecutive observed positions.
        settings (ProjectionSettings): Shared work and horizon limits.
        seed (int): Explicit seed for local independent generators, below 2**64.
        clock (Callable[[], float]): Injected monotonic clock used only for the bounded orchestration budget.

    Returns:
        OpportunityProjection: Conditional hypotheses under uniform tenth-pixel measurement jitter and 0.003-radian pin noise.

    Raises:
        ValueError: If the measured prefix, cadence, seed or clock is unsupported.
    """
    end = bisect_right(trajectory.samples, frame, key=lambda sample: sample.frame)
    samples = trajectory.samples[max(0, end - 3) : end]
    if (
        len(samples) != 3
        or samples[-1].frame != frame
        or any(right.frame != left.frame + 1 for left, right in zip(samples, samples[1:], strict=False))
        or trajectory.fps != 60
        or type(seed) is not int
        or not 0 <= seed < 2**64
    ):
        raise ValueError("Timing projections require three consecutive measured positions at the public 60 Hz cadence and a 64-bit seed")
    started = clock()
    if not math.isfinite(started):
        raise ValueError("The projection clock must return finite monotonic seconds")
    generator = random.Random(seed)
    cursors: list[ServerRollout | None] = []
    failures: list[str] = []
    board = trajectory.board

    # Perturb measured positions before differentiating so position and velocity uncertainty stay coupled.
    for _ in range(settings.members):
        observed = tuple(
            Sample(
                sample.frame,
                min(board.width, max(0.0, sample.x + generator.uniform(-0.05, 0.05))),
                min(board.height, max(-board.ball_r, sample.y + generator.uniform(-0.05, 0.05))),
            )
            for sample in samples
        )
        prefix = Trajectory("timing-prefix", trajectory.source, board, observed, fps=trajectory.fps, incomplete_reason="Causal prefix")
        state = prefix_state(prefix, frame)
        try:
            constructed = ServerRollout(
                board,
                state.x,
                frames=settings.horizon_frames,
                sample_hz=int(trajectory.fps),
                initial_state=ServerState(state.x, state.y, state.vx, state.vy),
                nudge=0.003,
                seed=generator.getrandbits(64),
            )
        except ValueError as error:
            cursors.append(None)
            failures.append(str(error))
        else:
            cursors.append(constructed)
            failures.append("")

    # Give every member one bounded quantum before revisiting it; unfinished paths never disappear from the ensemble.
    work = 0
    elapsed = clock() - started
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("The projection clock must advance monotonically with finite elapsed seconds")
    while work < settings.native_steps and elapsed < settings.seconds:
        advanced = False
        for index, cursor in enumerate(cursors):
            if cursor is None or failures[index] or cursor.finished or cursor.close_frame is not None:
                continue
            before = cursor.native_steps
            try:
                cursor.advance(min(64, settings.native_steps - work))
            except ValueError as error:
                failures[index] = str(error)
            work += cursor.native_steps - before
            advanced = True
            elapsed = clock() - started
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("The projection clock must advance monotonically with finite elapsed seconds")
            if work >= settings.native_steps or elapsed >= settings.seconds:
                break
        if not advanced:
            break

    paths = []
    for cursor, failure in zip(cursors, failures, strict=True):
        if cursor is None or failure:
            paths.append(OpenMarketPath((), False, None, failure))
            continue
        # Upstream closes 12 published 60 Hz frames before the last-row crossing. Hide that tail even on partial paths.
        close = cursor.close_frame
        limit = close if close is not None else max(0, len(cursor.states) - int(trajectory.fps / 5))
        paths.append(OpenMarketPath(tuple(cursor.states[1:limit]), close is not None, close))
    elapsed = clock() - started
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("The projection clock must advance monotonically with finite elapsed seconds")
    return OpportunityProjection(tuple(paths), work, elapsed)
