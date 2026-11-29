"""
Refine separate native-step state hypotheses with causal observations and an explicit finite sampling prior.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

from attrs import define, field, frozen

from bouncemarket.physics.calibration.contact_alignment import AxisState, feasible_axis_states
from bouncemarket.physics.server.records import ServerState
from bouncemarket.physics.server.solver import ServerRollout

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.game.board import Board
    from bouncemarket.physics.server.contact import ContactCorrection
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["HypothesisSettings", "HypothesisForecast", "SequentialHypotheses"]


@frozen
class HypothesisSettings:
    """
    Declare bounded native simulation and observational conditioning choices.

    Attributes:
        candidates (int): Equal-weight deterministic state samples, including unfinished samples in unknown mass.
        history_frames (int): Maximum retained native history; an expired window starts a new explicitly identified state prior.
        horizon (int): Maximum 60 Hz frames per independent native continuation.
        quantization (float): Full measured-coordinate rounding step in pixels.
        tolerance (float): Extra position-model discrepancy allowance per coordinate in pixels, distinct from rounding.
        quantum (int): Native steps per cooperative scheduling quantum.
        anchor_strategy (Literal["earliest", "latest"]): Free-flight triple chosen within each newly declared state prior.
        recover_on_empty (bool): Replace exhausted finite support using a newer anchor, explicitly discarding the earlier prior.
    """

    candidates: int = 64
    history_frames: int = 30
    horizon: int = 1800
    quantization: float = 0.1
    tolerance: float = 0.2
    quantum: int = 32
    anchor_strategy: Literal["earliest", "latest"] = "earliest"
    recover_on_empty: bool = False

    def __attrs_post_init__(self) -> None:
        """
        Reject ambiguous clocks, oversized work and invalid measurement assumptions.

        Returns:
            None: Validates all explicit finite-support choices.

        Raises:
            ValueError: If any budget or coordinate allowance is unsupported.
        """
        if (
            type(self.candidates) is not int
            or not 4 <= self.candidates <= 1024
            or type(self.history_frames) is not int
            or not 3 <= self.history_frames <= 7200
            or type(self.horizon) is not int
            or not 1 <= self.horizon <= 10000
            or not math.isfinite(self.quantization)
            or not 0 < self.quantization <= 1
            or not math.isfinite(self.tolerance)
            or not 0 <= self.tolerance <= 2
            or type(self.quantum) is not int
            or not 1 <= self.quantum <= 240
            or self.anchor_strategy not in {"earliest", "latest"}
            or type(self.recover_on_empty) is not bool
        ):
            raise ValueError("Use bounded finite hypotheses, native work, history and explicit measurement allowances")


@frozen
class HypothesisForecast:
    """
    Preserve a finite-hypothesis forecast without claiming a continuous physical enclosure.

    Attributes:
        frame (int): Last causal observation admitted.
        anchor_frame (int | None): Initial state's frame, absent without a supported free-flight anchor.
        probability_right (float | None): Midpoint allocating unresolved finite sample mass equally; absent without support.
        lower (float | None): Right-side share if every unfinished finite hypothesis resolves left.
        upper (float | None): Right-side share if every unfinished finite hypothesis resolves right.
        unresolved_mass (float): Compatible finite-hypothesis share not yet landed and verified through the prefix.
        compatible (int): Non-rejected hypotheses, including unfinished ones.
        rejected (int): Hypotheses contradicted by at least one permitted observed coordinate.
        landed (int): Compatible hypotheses with a terminal side and complete prefix agreement.
        native_steps (int): Actual native steps consumed by this update.
        elapsed_seconds (float): Full update duration on the explicit caller clock.
        deadline_met (bool): Cooperative deadline including a five-millisecond quantum allowance.
        status (str): Support and approximation limits, without inferring deployment equivalence.
        reanchors (int): Number of explicit rolling-history prior replacements, never an assertion of full-launch consistency.
    """

    frame: int
    anchor_frame: int | None
    probability_right: float | None
    lower: float | None
    upper: float | None
    unresolved_mass: float
    compatible: int
    rejected: int
    landed: int
    native_steps: int
    elapsed_seconds: float
    deadline_met: bool
    status: str
    reanchors: int = 0


def _radical_inverse(index: int, base: int) -> float:
    """
    Generate one deterministic low-discrepancy unit coordinate without random or ambient state.

    Args:
        index (int): Positive sample index.
        base (int): Fixed integer radix.

    Returns:
        float: Unit-interval coordinate for the declared finite quadrature.
    """
    result, factor = 0.0, 1.0 / base
    while index:
        index, digit = divmod(index, base)
        result += digit * factor
        factor /= base
    return result


def _polygon_sample(vertices: tuple[AxisState, ...], first: float, second: float) -> AxisState:
    """
    Sample polygon area through a triangle fan while retaining position/velocity correlation.

    Args:
        vertices (tuple[AxisState, ...]): Nonempty convex polygon in position/velocity coordinates.
        first (float): Unit coordinate choosing area and the first barycentric coordinate.
        second (float): Independent unit barycentric coordinate.

    Returns:
        AxisState: Deterministic point inside the polygon; degenerate regions use their vertex centroid.
    """
    origin = vertices[0]
    triangles = []
    for left, right in zip(vertices[1:-1], vertices[2:], strict=True):
        area = abs(
            (left.position - origin.position) * (right.velocity - origin.velocity)
            - (right.position - origin.position) * (left.velocity - origin.velocity)
        )
        triangles.append((left, right, area))
    total = math.fsum(item[2] for item in triangles)
    if total <= 1e-20:
        return AxisState(
            math.fsum(item.position for item in vertices) / len(vertices), math.fsum(item.velocity for item in vertices) / len(vertices)
        )
    target = first * total
    before = 0.0
    for left, right, area in triangles:
        if area > 0 and target <= before + area:
            root = math.sqrt(max(0.0, min(1.0, (target - before) / area)))
            a, b, c = 1 - root, root * (1 - second), root * second
            return AxisState(
                a * origin.position + b * left.position + c * right.position, a * origin.velocity + b * left.velocity + c * right.velocity
            )
        before += area
    return vertices[-1]


@define
class _Hypothesis:
    """
    Own one independent candidate rollout and its monotonic contradiction state.

    Attributes:
        rollout (ServerRollout): Candidate-owned native integration and retained states.
        checked (int): Number of already checked observed relative frames.
        rejected (bool): Absorbing measured-prefix contradiction.
    """

    rollout: ServerRollout
    checked: int = 0
    rejected: bool = False


@define
class SequentialHypotheses:
    """
    Own a causal finite state prior for one drop, progressively pruning contradictions and advancing separate futures.

    Attributes:
        board (Board): Immutable geometry binding.
        settings (HypothesisSettings): Explicit finite support, observational history and native work choices.
        correction (ContactCorrection | None): Frozen passive contact law, never fitted during inference.
        round_id (str): Bound on first observation; another drop requires another instance.
        anchor_frame (int | None): Selected supported three-frame free-flight state for the current explicitly declared prior.
    """

    board: Board
    settings: HypothesisSettings = field(factory=HypothesisSettings)
    correction: ContactCorrection | None = None
    round_id: str = field(default="", init=False)
    anchor_frame: int | None = field(default=None, init=False)
    _hypotheses: list[_Hypothesis] = field(factory=list, init=False, repr=False)
    _observed: tuple[tuple[float, float], ...] = field(default=(), init=False, repr=False)
    _cache: HypothesisForecast | None = field(default=None, init=False, repr=False)
    _cursor: int = field(default=0, init=False, repr=False)
    _reanchors: int = field(default=0, init=False, repr=False)
    _minimum_anchor: int = field(default=2, init=False, repr=False)

    def _initialize(self, trajectory: Trajectory, frame: int) -> None:
        """
        Construct a finite uniform-area state prior at the explicitly selected supported free-flight anchor.

        Args:
            trajectory (Trajectory): Causal positions, never settlement or future motion.
            frame (int): Last admitted observation.

        Returns:
            None: Owns separate native continuations or leaves unavailable evidence explicit.
        """
        samples = trajectory.samples
        first = max(self._minimum_anchor, frame - self.settings.history_frames + 2)
        anchors = range(first, frame + 1) if self.settings.anchor_strategy == "earliest" else range(frame, first - 1, -1)
        for anchor in anchors:
            xs = feasible_axis_states(
                (samples[anchor - 2].x, samples[anchor - 1].x, samples[anchor].x), quantization=self.settings.quantization
            )
            ys = feasible_axis_states(
                (samples[anchor - 2].y, samples[anchor - 1].y, samples[anchor].y), acceleration=400, quantization=self.settings.quantization
            )
            if not xs or not ys:
                continue
            self.anchor_frame = anchor
            for index in range(1, self.settings.candidates + 1):
                x = _polygon_sample(xs, _radical_inverse(index, 2), _radical_inverse(index, 3))
                y = _polygon_sample(ys, _radical_inverse(index, 5), _radical_inverse(index, 7))
                state = ServerState(x.position, y.position, x.velocity, y.velocity)
                self._hypotheses.append(
                    _Hypothesis(ServerRollout.from_state(self.board, state, frames=self.settings.horizon, correction=self.correction))
                )
            break

    def _check(self, hypothesis: _Hypothesis, frame: int) -> None:
        """
        Apply every newly available measured coordinate without resurrecting a contradicted candidate.

        Args:
            hypothesis (_Hypothesis): One exclusively owned path and prefix cursor.
            frame (int): Last observed causal frame.

        Returns:
            None: Advances its check cursor or marks an absorbing contradiction.
        """
        if self.anchor_frame is None or hypothesis.rejected:
            return
        states = hypothesis.rollout.states
        required = frame - self.anchor_frame + 1
        radius = self.settings.quantization / 2 + self.settings.tolerance + 1e-9
        while hypothesis.checked < min(required, len(states)):
            relative = hypothesis.checked
            expected = self._observed[self.anchor_frame + relative]
            actual = states[relative]
            if abs(expected[0] - actual.x) > radius or abs(expected[1] - actual.y) > radius:
                hypothesis.rejected = True
                return
            hypothesis.checked += 1
        if hypothesis.rollout.finished and len(states) < required:
            hypothesis.rejected = True

    def update(self, trajectory: Trajectory, frame: int, *, budget_seconds: float, clock: Callable[[], float]) -> HypothesisForecast:
        """
        Refine bounded native futures with one causal prefix, memoizing the issued result for identical frames.

        Args:
            trajectory (Trajectory): Caller-owned measured prefix; future buffered positions and settlement are ignored.
            frame (int): Contiguous 60 Hz observation cutoff, monotonically increasing within this instance.
            budget_seconds (float): Full cooperative compute allowance, from one millisecond through two seconds.
            clock (Callable[[], float]): Explicit monotonic orchestration clock.

        Returns:
            HypothesisForecast: Finite equal-weight state-support bounds and unresolved mass, distinct from a rigorous
                continuous launch enclosure or held-out calibration. Repeated same-prefix calls consume no additional work.

        Raises:
            ValueError: If source ownership, prefix continuity or compute bounds change incompatibly.
        """
        before = clock()
        if (
            trajectory.board != self.board
            or trajectory.fps != 60
            or not 0 <= frame < len(trajectory.samples)
            or any(sample.frame != index for index, sample in enumerate(trajectory.samples[: frame + 1]))
            or not math.isfinite(budget_seconds)
            or not 0.001 <= budget_seconds <= 2
            or self.round_id
            and self.round_id != trajectory.round_id
        ):
            raise ValueError("Sequential hypotheses require one immutable board/drop, contiguous causal 60 Hz frames and bounded compute")
        observed = tuple((sample.x, sample.y) for sample in trajectory.samples[: frame + 1])
        if observed[: len(self._observed)] != self._observed:
            raise ValueError("Observed hypothesis prefixes cannot be shortened or rewritten")
        if self._cache is not None and self._cache.frame == frame:
            return self._cache
        self.round_id, self._observed = trajectory.round_id, observed
        if self.anchor_frame is not None and frame - self.anchor_frame >= self.settings.history_frames:
            self.anchor_frame = None
            self._hypotheses.clear()
            self._cursor = 0
            self._reanchors += 1
        if self.anchor_frame is None and frame >= 2:
            self._initialize(trajectory, frame)
        for hypothesis in self._hypotheses:
            self._check(hypothesis, frame)

        # Finite quadrature can lose every sample even when a later local state is observable. Recovery declares a new prior;
        # it never revives a contradicted path or claims that the replacement agrees with discarded history.
        if self.settings.recover_on_empty and self._hypotheses and all(item.rejected for item in self._hypotheses):
            self._minimum_anchor = (self.anchor_frame or 0) + 1
            self.anchor_frame = None
            self._hypotheses.clear()
            self._cursor = 0
            self._reanchors += 1
            self._initialize(trajectory, frame)
            for hypothesis in self._hypotheses:
                self._check(hypothesis, frame)
        steps, idle = 0, 0

        # Round-robin quanta let incomplete paths retain explicit unknown mass instead of selecting only fast landings.
        while self._hypotheses and idle < len(self._hypotheses) and clock() < before + budget_seconds:
            hypothesis = self._hypotheses[self._cursor % len(self._hypotheses)]
            self._cursor += 1
            if hypothesis.rejected or hypothesis.rollout.finished:
                idle += 1
                continue
            idle = 0
            old_step = hypothesis.rollout.native_steps
            hypothesis.rollout.advance(self.settings.quantum)
            steps += hypothesis.rollout.native_steps - old_step
            self._check(hypothesis, frame)
        compatible = [item for item in self._hypotheses if not item.rejected]
        landed = [
            item
            for item in compatible
            if item.rollout.finished and item.rollout.trace().landed and item.checked == frame - (self.anchor_frame or 0) + 1
        ]
        right = sum(item.rollout.trace().outcome == "right" for item in landed)
        unknown = len(compatible) - len(landed)
        lower = right / len(compatible) if compatible else None
        upper = (right + unknown) / len(compatible) if compatible else None
        probability = (lower + upper) / 2 if lower is not None and upper is not None else None
        elapsed = max(0.0, clock() - before)
        status = (
            f"Finite uniform-area state hypotheses from a declared {self.settings.anchor_strategy} free-flight anchor; "
            "bounds allocate unfinished sampled mass, not unsampled states or older discarded history"
        )
        if not compatible:
            status = "No retained native state hypothesis supports the prefix; abstain instead of inventing or smoothing a probability"
        self._cache = HypothesisForecast(
            frame,
            self.anchor_frame,
            probability,
            lower,
            upper,
            unknown / len(compatible) if compatible else 1.0,
            len(compatible),
            len(self._hypotheses) - len(compatible),
            len(landed),
            steps,
            elapsed,
            elapsed <= budget_seconds + 0.005,
            status,
            self._reanchors,
        )
        return self._cache
