"""
Refine initial-x probability mass without confusing agreeing probes with uniform cells.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import numpy as np
from attrs import define, field, frozen

from bouncemarket.physics.server.enclosure import CellEnvelope, EnclosureRollout
from bouncemarket.physics.server.mesh_records import (
    MeshCellView,
    MeshConfig,
    MeshForecast,
    MeshParticlePath,
    MeshProbe,
    MeshReadout,
    NextContactEstimate,
    WeightedLanding,
)
from bouncemarket.physics.server.prior import LaunchPrior
from bouncemarket.physics.server.records import ServerContact, ServerParameters
from bouncemarket.physics.server.solver import ServerRollout

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from bouncemarket.game.board import Board
    from bouncemarket.physics.server.contact import ContactCorrection
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["AdaptiveStartMesh"]


@define
class _Candidate:
    """
    Cache one fixed candidate independently of later observed outcomes.

    Attributes:
        start (float): Canonical initial x.
        positions (NDArray[np.float64]): Read-only rounded positions used for prefix consistency.
        outcome (Literal["left", "right"] | None): Simulated terminal side, not the observed result.
        contacts (tuple[ServerContact, ...]): Ordered simulated corrections.
        steps (int): Simulated physics-step count.
        floor_x (float | None): Exact terminal center x, absent when the trace did not land.
        rollout (ServerRollout | None): Owned unfinished native path; released after its terminal snapshot is retained.
    """

    start: float
    positions: NDArray[np.float64] = field(repr=False, eq=False)
    outcome: Literal["left", "right"] | None
    contacts: tuple[ServerContact, ...]
    steps: int
    floor_x: float | None
    rollout: ServerRollout | None = field(default=None, repr=False)

    @property
    def finished(self) -> bool:
        """
        Query whether this path still owns unfinished native work.

        Returns:
            bool: True for an immutable landed or horizon-exhausted snapshot.
        """
        return self.rollout is None

    def advance(self, steps: int) -> None:
        """
        Retain one bounded native quantum without restarting this launch.

        Args:
            steps (int): Positive native-step quantum.

        Returns:
            None: Updates the owned snapshot and releases finished integration state.
        """
        if self.rollout is None:
            return
        self.rollout.advance(steps)
        trace = self.rollout.trace()
        positions = np.asarray([(round(state.x, 1), round(state.y, 1)) for state in trace.states], dtype=np.float64).reshape(-1, 2)
        positions.setflags(write=False)
        self.positions, self.outcome = positions, trace.outcome
        self.contacts, self.steps, self.floor_x = trace.contacts, trace.steps, trace.floor_x
        if self.rollout.finished:
            self.rollout = None


@define
class _Cell:
    """
    Own a prior interval, its interior probes, and an independent enclosure.

    Attributes:
        lower (int): Inclusive generator-key boundary.
        upper (int): Exclusive generator-key boundary.
        depth (int): Binary depth after the initial partition.
        probes (tuple[_Candidate, ...]): Quarter, midpoint, and three-quarter candidates.
        envelope (CellEnvelope | None): None only when source precision maps the entire interval to one exact start.
        rollout (EnclosureRollout | None): Owned unfinished interval work, retained across timed forecast calls.
    """

    lower: int
    upper: int
    depth: int
    probes: tuple[_Candidate, ...]
    envelope: CellEnvelope | None
    rollout: EnclosureRollout | None = field(default=None, repr=False)

    @property
    def finished(self) -> bool:
        """
        Detect whether both numerical probes and interval work reached their current horizons.

        Returns:
            bool: False while any owned path or interval can still advance.
        """
        return self.rollout is None and all(probe.finished for probe in self.probes)

    def advance(self, steps: int) -> None:
        """
        Preserve a bounded interval quantum without dropping an unresolved branch.

        Args:
            steps (int): Positive native interval-step quantum.

        Returns:
            None: Updates the enclosure and releases completed or ambiguous integration state.
        """
        if self.rollout is not None:
            self.rollout.advance(steps)
            self.envelope = self.rollout.result()
            if self.rollout.finished:
                self.rollout = None


@frozen
class _Assessment:
    """
    Separate impossible cells, supported uniform mass, and sampled diagnostics.

    Attributes:
        cell (_Cell): Assessed prior interval.
        invalid (bool): True only after an enclosure or exact canonical-start contradiction.
        side (Literal["left", "right"] | None): Uniform valid terminal side, otherwise unresolved.
        valid_probes (tuple[_Candidate, ...]): Interior candidates matching every visible position.
        loss (float): Smallest sampled prefix discrepancy, used only to prioritize refinement.
        matched_frames (int): Longest exactly matching causal prefix among the cell's probes.
        ambiguous_before_prefix (bool): Whether interval branching prevents checking all visible evidence.
    """

    cell: _Cell
    invalid: bool
    side: Literal["left", "right"] | None
    valid_probes: tuple[_Candidate, ...]
    loss: float
    matched_frames: int
    ambiguous_before_prefix: bool


def _probe_keys(lower: int, upper: int) -> tuple[int, ...]:
    """
    Probe the interior even when both interval endpoints appear to agree.

    Args:
        lower (int): Inclusive generator-key boundary.
        upper (int): Exclusive generator-key boundary.

    Returns:
        tuple[int, ...]: Quarter, midpoint, and three-quarter keys; every key when at most three remain.
    """
    count = upper - lower
    if count <= 3:
        return tuple(range(lower, upper))
    return tuple(lower + count * numerator // 4 for numerator in (1, 2, 3))


def _point_match(candidate: _Candidate, observed: NDArray[np.float64]) -> tuple[bool, float, int]:
    """
    Compare only visible rounded positions and preserve missing candidate horizons.

    Args:
        candidate (_Candidate): Fixed simulated path.
        observed (NDArray[np.float64]): Contiguous prefix ending at the announced frame.

    Returns:
        tuple[bool, float, int]: Exact agreement, local first-mismatch discrepancy, and matching-prefix length.
    """
    count = min(len(candidate.positions), len(observed))
    delta = candidate.positions[:count] - observed[:count]
    mismatch = np.flatnonzero(np.any(delta != 0, axis=1))
    matched = int(mismatch[0]) if len(mismatch) else count
    local = delta[matched : min(count, matched + 4)]
    loss = float(np.mean(local * local)) if len(local) else 0.0
    if len(candidate.positions) < len(observed):
        return False, loss + 1e6 + len(observed) - count, matched
    return matched == len(observed), loss, matched


def _assess(cell: _Cell, observed: NDArray[np.float64]) -> _Assessment:
    """
    Prune only supported contradictions and classify only wholly valid uniform cells.

    Args:
        cell (_Cell): Prior interval and fixed numerical evidence.
        observed (NDArray[np.float64]): Visible prefix, excluding buffered future frames.

    Returns:
        _Assessment: Conservative cell status plus non-certifying probe diagnostics.
    """
    matches = tuple(_point_match(candidate, observed) for candidate in cell.probes)
    valid = tuple(candidate for candidate, (matches_prefix, _, _) in zip(cell.probes, matches, strict=True) if matches_prefix)
    matched_frames = max(count for _, _, count in matches)
    loss = min(value for _, value, count in matches if count == matched_frames)
    if cell.envelope is None:
        candidate = cell.probes[0]
        supported = len(candidate.positions) >= len(observed)
        invalid = not matches[0][0] and (supported or candidate.outcome is not None)
        return _Assessment(cell, invalid, candidate.outcome if matches[0][0] else None, valid, loss, matched_frames, not supported)

    envelope = cell.envelope
    all_valid = len(envelope.positions) >= len(observed)
    invalid = envelope.landed and len(envelope.positions) < len(observed)
    for (x, y), measured in zip(envelope.positions, observed, strict=False):
        for coordinate, value in zip((x, y), measured, strict=True):
            # Expanded outer bins support rejection; contracted inner bins support whole-cell acceptance.
            outer_lower = math.nextafter(float(value) - 0.05, -math.inf)
            outer_upper = math.nextafter(float(value) + 0.05, math.inf)
            inner_lower = math.nextafter(float(value) - 0.05, math.inf)
            inner_upper = math.nextafter(float(value) + 0.05, -math.inf)
            if coordinate.upper < outer_lower or coordinate.lower > outer_upper:
                invalid = True
            if not coordinate.lower > inner_lower or not coordinate.upper < inner_upper:
                all_valid = False
    side = envelope.outcome if all_valid and envelope.landed and not invalid else None
    before = envelope.ambiguous_step is not None and envelope.ambiguous_step <= (len(observed) - 1) * 4
    return _Assessment(cell, invalid, side, valid, loss, matched_frames, before)


@define
class AdaptiveStartMesh:
    """
    Own one round's mass-preserving posterior refinement and deterministic caches.

    No cell is discarded because its finite probes disagree with observations.
    Such probes guide work; interval contradictions or one exact canonical start
    are required for rejection. Likewise, sample agreement cannot certify a side.

    Attributes:
        board (Board): Fixed observed geometry for this independent round.
        parameters (ServerParameters): Gravity and restitution fixed before this live sample.
        config (MeshConfig): Explicit replayable computation and precision budget.
        correction (ContactCorrection | None): Optional shared contact model; None preserves the published zero-weight solver.
        round_id (str | None): Bound on first use, preventing cross-round posterior reuse.
    """

    board: Board
    parameters: ServerParameters = field(factory=ServerParameters)
    config: MeshConfig = field(factory=MeshConfig)
    correction: ContactCorrection | None = None
    round_id: str | None = field(default=None, init=False)
    _cells: list[_Cell] = field(factory=list, init=False, repr=False)
    _cache: dict[float, _Candidate] = field(factory=dict, init=False, repr=False)
    _root_count: int = field(default=0, init=False)
    _rejected_count: int = field(default=0, init=False)
    _refinements: int = field(default=0, init=False)
    _observed: NDArray[np.float64] | None = field(default=None, init=False, repr=False)
    _forecast: MeshForecast | None = field(default=None, init=False, repr=False)
    _prior: LaunchPrior = field(init=False, repr=False)
    _work_cursor: int = field(default=0, init=False)

    def __attrs_post_init__(self) -> None:
        """
        Bind the finite launch prior to this mesh's explicit board.

        Returns:
            None: Creates owned prior state without sampling hidden randomness.
        """
        self._prior = LaunchPrior(self.board.width)

    def _candidate(self, start: float, *, eager: bool) -> _Candidate:
        """
        Simulate one canonical start once without reading any observed future.

        Args:
            start (float): Canonical source-precision launch position.
            eager (bool): Whether to finish the bounded path immediately instead of admitting it to timed work.

        Returns:
            _Candidate: Owned cached trajectory and sampled terminal evidence.
        """
        if start not in self._cache:
            rollout = ServerRollout(self.board, start, self.parameters, self.config.horizon, correction=self.correction)
            positions = np.empty((0, 2), dtype=np.float64)
            positions.setflags(write=False)
            self._cache[start] = _Candidate(start, positions, None, (), 0, None, rollout)
        if eager:
            self._cache[start].advance(self.config.horizon * 4)
        return self._cache[start]

    def _cell(self, lower: int, upper: int, depth: int, *, eager: bool) -> _Cell:
        """
        Bind three interior probes and a separate interval enclosure.

        Args:
            lower (int): Inclusive generator-key boundary.
            upper (int): Exclusive generator-key boundary.
            depth (int): Binary refinement depth.
            eager (bool): Whether to finish this bounded cell before returning it.

        Returns:
            _Cell: Newly owned cell, with exact-start handling at source precision.
        """
        probes = tuple(self._candidate(self._prior.start(key), eager=eager) for key in _probe_keys(lower, upper))
        envelope = None
        rollout = None
        first, last = self._prior.start(lower), self._prior.start(upper - 1)
        if first != last:
            rollout = EnclosureRollout(self.board, first, last, self.parameters, self.config.horizon, self.correction)
            envelope = rollout.result()
        cell = _Cell(lower, upper, depth, probes, envelope, rollout)
        if eager:
            cell.advance(self.config.horizon * 4)
        return cell

    def _advance_pending(self, deadline: float, clock: Callable[[], float], maximum_started: int) -> None:
        """
        Share a cooperative time budget across all retained point and interval paths.

        Args:
            deadline (float): Monotonic deadline resolved by the calling update.
            clock (Callable[[], float]): Explicit monotonic source, injected at orchestration.
            maximum_started (int): Maximum cumulative point paths allowed to begin during this update.

        Returns:
            None: Advances small quanta and carries all unfinished state into the next forecast.
        """
        tasks: list[_Candidate | _Cell] = []
        seen: set[float] = set()
        for cell in self._cells:
            for candidate in cell.probes:
                if candidate.start not in seen:
                    seen.add(candidate.start)
                    tasks.append(candidate)
            tasks.append(cell)
        while clock() < deadline:
            started = sum(candidate.steps > 0 for candidate in self._cache.values())
            eligible = [
                task
                for task in tasks
                if (isinstance(task, _Candidate) and not task.finished and (task.steps > 0 or started < maximum_started))
                or (isinstance(task, _Cell) and task.rollout is not None)
            ]
            if not eligible:
                break
            task = eligible[self._work_cursor % len(eligible)]
            self._work_cursor += 1
            # Interval arithmetic costs more per native step; either quantum remains independent of a path's full horizon.
            task.advance(2 if isinstance(task, _Cell) else 8)

    def _prune(self, observed: NDArray[np.float64]) -> list[_Assessment]:
        """
        Preserve all possible mass while removing only supported contradictions.

        Args:
            observed (NDArray[np.float64]): Current visible prefix.

        Returns:
            list[_Assessment]: Feasible cells in retained deterministic order.
        """
        remaining = []
        for cell in self._cells:
            assessment = _assess(cell, observed)
            if assessment.invalid:
                self._rejected_count += cell.upper - cell.lower
            else:
                remaining.append(assessment)
        self._cells = [item.cell for item in remaining]
        return remaining

    def update(
        self,
        trajectory: Trajectory,
        frame: int,
        *,
        budget_seconds: float | None = None,
        clock: Callable[[], float] | None = None,
        new_points_limit: int | None = None,
    ) -> MeshForecast:
        """
        Refine a monotonic observed prefix under a fixed new-simulation budget.

        Args:
            trajectory (Trajectory): Caller-owned snapshot; outcomes and later buffered positions are ignored.
            frame (int): Last contiguous visible frame, including frame zero.
            budget_seconds (float | None): Optional zero-to-ten-second cooperative forecast budget; None uses deterministic work limits.
            clock (Callable[[], float] | None): Explicit monotonic clock, required exactly when a time budget is selected.
            new_points_limit (int | None): Optional smaller new-start allowance for this update; initialization still requires its probes.

        Returns:
            MeshForecast: Conservative conditional probability bounds and sampled cluster diagnostics.

        Raises:
            ValueError: If geometry, clock, round identity, or monotonic prefix ownership changes.
        """
        if (
            (budget_seconds is None) != (clock is None)
            or budget_seconds is not None
            and (not math.isfinite(budget_seconds) or not 0 <= budget_seconds <= 10)
        ):
            raise ValueError("Supply both an explicit monotonic clock and a finite zero-to-ten-second forecast budget")
        deadline = clock() + budget_seconds if clock is not None and budget_seconds is not None else None
        point_limit = self.config.new_points_per_update if new_points_limit is None else new_points_limit
        if (
            type(point_limit) is not int
            or not 0 <= point_limit <= self.config.new_points_per_update
            or self._root_count == 0
            and point_limit < 3 * self.config.initial_cells
        ):
            raise ValueError("A per-update point allowance must fit the configured cap and initialize every first-call probe")
        eager = deadline is None
        samples = tuple(sample for sample in trajectory.samples if sample.frame <= frame)
        if (
            trajectory.board != self.board
            or trajectory.fps != 60.0
            or not samples
            or [sample.frame for sample in samples] != list(range(frame + 1))
            or self.round_id is not None
            and trajectory.round_id != self.round_id
        ):
            raise ValueError("The server mesh needs one unchanged board, round, 60 Hz clock, and contiguous launch prefix")
        observed = np.asarray([(sample.x, sample.y) for sample in samples], dtype=np.float64)
        if self._observed is not None:
            if len(observed) < len(self._observed) or not np.array_equal(observed[: len(self._observed)], self._observed):
                raise ValueError("A mesh posterior cannot be reused for an older or changed prefix")
            if eager and len(observed) == len(self._observed) and self._forecast is not None:
                return self._forecast
        before = len(self._cache)
        started_before = sum(candidate.steps > 0 for candidate in self._cache.values())
        self.round_id = trajectory.round_id
        if self._root_count == 0:
            # Count generator outputs exactly, including the source's fifteen-digit and display rounding boundaries.
            lower, upper = self._prior.condition(samples[0].x)
            self._root_count = upper - lower
            cells = min(self.config.initial_cells, self._root_count)
            edges = [lower + self._root_count * index // cells for index in range(cells + 1)]
            self._cells = [self._cell(left, right, 0, eager=eager) for left, right in zip(edges, edges[1:], strict=False)]
        assessments = self._prune(observed)
        if deadline is not None and clock is not None:
            self._advance_pending(deadline, clock, started_before + point_limit)
            assessments = self._prune(observed)

        # Completed paths cannot change under this fixed prefix. Timed or mixed-mode unfinished work still requires a full refresh.
        reuse_assessments = eager and all(cell.finished for cell in self._cells)

        # Reserve regular widest-cell exploration so a locally attractive branch cannot consume every refinement.
        while len(self._cells) < self.config.max_cells:
            if deadline is not None and clock is not None and (clock() >= deadline or any(not cell.finished for cell in self._cells)):
                break
            candidates = [
                (index, item)
                for index, item in enumerate(assessments)
                if item.side is None and item.cell.depth < self.config.max_depth and item.cell.envelope is not None
            ]
            if not candidates:
                break
            if self.config.refinement == "uniform" or self._refinements % 4 == 3:
                index, selected = max(candidates, key=lambda pair: pair[1].cell.upper - pair[1].cell.lower)
            elif self.config.refinement == "boundary":
                # Opposing sampled sides identify useful refinement targets, never certified cell labels.
                index, selected = min(
                    candidates,
                    key=lambda pair: (
                        len({point.outcome for point in pair[1].valid_probes if point.outcome is not None}) < 2,
                        not pair[1].valid_probes,
                        -pair[1].matched_frames,
                        pair[1].loss,
                        -(pair[1].cell.upper - pair[1].cell.lower),
                    ),
                )
            else:
                index, selected = min(
                    candidates,
                    key=lambda pair: (
                        not pair[1].ambiguous_before_prefix,
                        not pair[1].valid_probes,
                        len({point.outcome for point in pair[1].valid_probes if point.outcome is not None}) < 2,
                        -pair[1].matched_frames,
                        pair[1].loss,
                        -(pair[1].cell.upper - pair[1].cell.lower),
                    ),
                )
            cell = selected.cell
            middle = (cell.lower + cell.upper) // 2
            needed = {
                self._prior.start(key) for key in _probe_keys(cell.lower, middle) + _probe_keys(middle, cell.upper)
            } - self._cache.keys()
            if len(self._cache) + len(needed) > self.config.max_points or len(self._cache) - before + len(needed) > point_limit:
                break
            children = [
                self._cell(cell.lower, middle, cell.depth + 1, eager=eager),
                self._cell(middle, cell.upper, cell.depth + 1, eager=eager),
            ]
            self._cells[index : index + 1] = children
            self._refinements += 1
            if deadline is not None and clock is not None:
                self._advance_pending(deadline, clock, started_before + point_limit)
            if reuse_assessments:
                # Only the replaced children have new evidence; preserve every other assessment and its deterministic ordering.
                replacement = []
                for child in children:
                    assessment = _assess(child, observed)
                    if assessment.invalid:
                        self._rejected_count += child.upper - child.lower
                    else:
                        replacement.append(assessment)
                assessments[index : index + 1] = replacement
                self._cells[index : index + 2] = [item.cell for item in replacement]
            else:
                assessments = self._prune(observed)
        self._observed = observed
        started_after = sum(candidate.steps > 0 for candidate in self._cache.values())
        self._forecast = self._summarize(assessments, frame, started_after - started_before)
        return self._forecast

    def readout(self) -> MeshReadout:
        """
        Sum plausible starting mass without dropping unfinished paths or averaging trajectories.

        Returns:
            MeshReadout: Approximate finite quadrature and single-path ablation; neither certifies a whole interval.
        """
        if self._observed is None:
            return MeshReadout(None, None, 1.0, 0.0, ())
        weighted: dict[float, tuple[_Candidate, float]] = {}
        for cell in self._cells:
            weight = (cell.upper - cell.lower) / self._root_count / len(cell.probes)
            for candidate in cell.probes:
                previous = weighted.get(candidate.start)
                weighted[candidate.start] = (candidate, weight + (previous[1] if previous is not None else 0.0))

        # An uncomputed suffix remains possible. A finished short path cannot explain a longer observed prefix.
        probes = []
        for start, (candidate, weight) in sorted(weighted.items()):
            matches, _, matched = _point_match(candidate, self._observed)
            partial = not candidate.finished and matched == len(candidate.positions) and matched < len(self._observed)
            status: Literal["matching", "partial", "rejected"] = "matching" if matches else "partial" if partial else "rejected"
            probes.append(MeshProbe(start, weight, status, candidate.outcome, matched))
        compatible = tuple(probe for probe in probes if probe.status != "rejected")
        total = math.fsum(probe.prior_mass for probe in compatible)
        unknown = math.fsum(probe.prior_mass for probe in compatible if probe.status == "partial" or probe.outcome is None)
        right = math.fsum(probe.prior_mass for probe in compatible if probe.status == "matching" and probe.outcome == "right")
        single = next((float(probe.outcome == "right") for probe in compatible if probe.status == "matching" and probe.outcome), None)
        return MeshReadout(
            single, (right + unknown / 2) / total if total else None, unknown / total if total else 1.0, total, tuple(probes)
        )

    def cells(self) -> tuple[MeshCellView, ...]:
        """
        Inspect current launch intervals without refining, dropping mass, or exposing mutable state.

        Returns:
            tuple[MeshCellView, ...]: Remaining possible mass and supported side labels; empty before the first update.
        """
        if self._observed is None:
            return ()
        possible = sum(cell.upper - cell.lower for cell in self._cells)
        return tuple(
            MeshCellView(
                self._prior.start(cell.lower),
                self._prior.start(cell.upper - 1),
                (cell.upper - cell.lower) / possible,
                cell.depth,
                assessment.side,
                len(assessment.valid_probes),
            )
            for cell in self._cells
            for assessment in (_assess(cell, self._observed),)
        )

    def particle_paths(self) -> tuple[MeshParticlePath, ...]:
        """
        Freeze sampled prefix-consistent paths for a launch-conditioned forward animation.

        Returns:
            tuple[MeshParticlePath, ...]: Normalized matching-probe quadrature; empty when no probe matches.
        """
        if self._observed is None:
            return ()
        weighted: dict[float, tuple[_Candidate, float]] = {}
        for cell in self._cells:
            assessment = _assess(cell, self._observed)
            weight = (cell.upper - cell.lower) / len(cell.probes)
            for candidate in assessment.valid_probes:
                previous = weighted.get(candidate.start)
                weighted[candidate.start] = (candidate, weight + (previous[1] if previous is not None else 0.0))
        total = math.fsum(weight for _, weight in weighted.values())
        return tuple(
            MeshParticlePath(
                candidate.start, weight / total, tuple((float(x), float(y)) for x, y in candidate.positions), candidate.floor_x
            )
            for candidate, weight in weighted.values()
        )

    def _summarize(self, assessments: list[_Assessment], frame: int, new_starts: int) -> MeshForecast:
        """
        Normalize conservative possible mass separately from sampled landing mixtures.

        Args:
            assessments (list[_Assessment]): Remaining feasible interval evidence.
            frame (int): Current visible cutoff.
            new_starts (int): Actual newly simulated starts at this update.

        Returns:
            MeshForecast: Finite probability bounds and explicit unresolved support.
        """
        possible = sum(item.cell.upper - item.cell.lower for item in assessments)
        known_right = sum(item.cell.upper - item.cell.lower for item in assessments if item.side == "right")
        unknown = sum(item.cell.upper - item.cell.lower for item in assessments if item.side is None)
        lower = known_right / possible if possible else None
        upper = min(1.0, (known_right + unknown) / possible) if possible else None
        landing: dict[tuple[float, Literal["left", "right"]], float] = {}
        contacts: dict[str, list[tuple[float, float]]] = {}
        consistent: set[float] = set()
        for item in assessments:
            weight = (item.cell.upper - item.cell.lower) / len(item.cell.probes)
            for candidate in item.valid_probes:
                consistent.add(candidate.start)
                if candidate.outcome is None:
                    continue
                key = (float(candidate.positions[-1, 0]), candidate.outcome)
                landing[key] = landing.get(key, 0.0) + weight
                contact = next((value for value in candidate.contacts if value.step > frame * 4), None)
                name = contact.collider if contact is not None else "floor"
                seconds = ((contact.step if contact is not None else candidate.steps) - frame * 4) / 240
                contacts.setdefault(name, []).append((weight, seconds))
        total = math.fsum(landing.values())
        distribution = tuple(WeightedLanding(x, weight / total, side) for (x, side), weight in sorted(landing.items())) if total else ()
        next_contacts = (
            tuple(
                NextContactEstimate(
                    name, math.fsum(weight for weight, _ in values) / total, min(t for _, t in values), max(t for _, t in values)
                )
                for name, values in sorted(contacts.items())
            )
            if total
            else ()
        )
        sampled = math.fsum(value.weight for value in distribution if value.outcome == "right") if distribution else None
        probability = (lower + upper) / 2 if lower is not None and upper is not None else None
        status = "All remaining mass resolved under the fixed solver" if possible and unknown == 0 else "Unresolved interval mass retained"
        if not possible:
            status = "All starting support contradicts the visible prefix under the fixed solver"
        elif not consistent:
            status = "No sampled consistent starts; possible interval support remains unresolved"
        return MeshForecast(
            frame,
            probability,
            lower,
            upper,
            sampled,
            unknown / possible if possible else 1.0,
            self._rejected_count / self._root_count,
            len(assessments),
            sum(candidate.steps > 0 for candidate in self._cache.values()),
            len(consistent),
            new_starts,
            distribution,
            next_contacts,
            status,
            self._root_count,
            possible,
        )
