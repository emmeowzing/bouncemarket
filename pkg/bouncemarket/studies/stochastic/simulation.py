"""
Replay fixed mechanical snapshots with independent futures and explicitly coupled one-contact interventions.
"""

from __future__ import annotations

import hashlib
import json
import random
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from attrs import evolve, frozen
from bouncemarket_collector.generation import GenerationSettings, generation_namespace, launch_inputs
from bouncemarket_collector.replay import PerturbedDraws, SimulationTrace, simulate_state, state_at_frame, verify_launch
from bouncemarket_collector.upstream import SourceLock, load_engine

from bouncemarket.game.layout import canonical_board
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.studies.stochastic.records import ContactPair, NoiseOffCheckpoint, ParentReplay, ReplaySettings, Snapshot, SnapshotReplay
from bouncemarket.trajectories.records import Sample, Trajectory, bottom_contact
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from cattrs import Converter

__all__ = ["ReplayTask", "stream_seed", "simulate_parent", "validate_parent"]


@frozen
class ReplayTask:
    """
    Bind a mechanical worker to one original independent observed drop.

    Attributes:
        parent_id (str): Exact generated namespace/candidate identity.
        motion_sha256 (str): Original served-motion fingerprint from the retained archive.
        outcome_right (bool): Original side used only to verify deterministic reconstruction.
        frames (int): Exact original served-frame count.
    """

    parent_id: str
    motion_sha256: str
    outcome_right: bool
    frames: int


def stream_seed(seed: int, parent: str, depth: float, repetition: int, purpose: str) -> int:
    """
    Derive a stable independent local stream without reading clocks or ambient randomness.

    Args:
        seed (int): Explicit study seed.
        parent (str): Independent parent identity.
        depth (float): Declared mechanical checkpoint.
        repetition (int): Independent future or intervention-pair identity.
        purpose (str): Separate base/replacement/control stream domain.

    Returns:
        int: Deterministic 128-bit seed, independent of worker count and completion order.
    """
    payload = json.dumps(("stochastic-replay-v1", seed, parent, depth, repetition, purpose), separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


@cache
def _converter() -> Converter:
    """
    Own one strict structured-result converter per mechanical worker.

    Returns:
        Converter: Strict conversion without source or decoded-payload mutation.
    """
    return record_converter()


def _crossing(trace: SimulationTrace, depth: float, floor: float) -> int:
    """
    Trigger a snapshot on the same rounded served-position rule used by observed models.

    Args:
        trace (SimulationTrace): Original full-state served frames.
        depth (float): Predeclared physical depth fraction.
        floor (float): Ball-center floor in pixels.

    Returns:
        int: First eligible observed crossing frame index.

    Raises:
        ValueError: If a declared common checkpoint is missing.
    """
    selected = next((index for index in range(2, len(trace.frames)) if round(trace.frames[index][1], 1) >= depth * floor), None)
    if selected is None:
        raise ValueError("A native replay path lacks a declared served-position checkpoint")
    return selected


def _same_terminal(left: SimulationTrace, right: SimulationTrace) -> bool:
    """
    Compare deterministic termination and reflected-pin receipts without requiring stored future frames.

    Args:
        left (SimulationTrace): First no-noise continuation.
        right (SimulationTrace): Second no-noise continuation.

    Returns:
        bool: Exact side, terminal mechanical state and contact sequence equality.
    """
    return left.outcome == right.outcome and left.terminal == right.terminal and left.contacts == right.contacts


def _original_motion(source: Path, definition: SourceLock, generation: GenerationSettings, task: ReplayTask) -> tuple[int, SimulationTrace]:
    """
    Prove the exact candidate launch reproduces the retained observed motion before resampling its future.

    Args:
        source (Path): Verified ignored upstream source cache.
        definition (SourceLock): Pinned source and observation contract.
        generation (GenerationSettings): Original archive generation settings.
        task (ReplayTask): Exact independent archived parent binding.

    Returns:
        tuple[int, SimulationTrace]: Original candidate index and verified full mechanical-state path.

    Raises:
        ValueError: If identity, original solver, served motion, outcome or admission evidence differs.
    """
    prefix = generation_namespace(generation, definition.revision) + "-"
    suffix = task.parent_id.removeprefix(prefix)
    if not task.parent_id.startswith(prefix) or not suffix.isdigit() or len(suffix) > 19:
        raise ValueError("Replay parents must retain their exact source/settings generation namespace and candidate index")
    index = int(suffix)
    board = canonical_board()
    launch = launch_inputs(generation, index, board.width)
    trace = verify_launch(source, definition, generation, launch)
    function: object = getattr(load_engine(source, definition), "positions", None)
    if not callable(function):
        raise ValueError("Pinned served-position projection is unavailable")
    projected: object = function(trace.frames)
    positions = _converter().structure(projected, tuple[tuple[float, float], ...])
    samples = tuple(Sample(frame, x, y) for frame, (x, y) in enumerate(positions))
    if bottom_contact(samples, board) == "unobserved":
        raise ValueError("Reconstructed original replay parent lacks its archived admission evidence")
    observed = Trajectory(
        task.parent_id,
        "synthetic",
        board,
        samples,
        fps=float(definition.served_hz),
        start_observed=True,
        result_added=True,
        outcome=trace.outcome,
        complete=True,
    )
    if (
        len(trace.frames) != task.frames
        or (trace.outcome == "right") != task.outcome_right
        or motion_fingerprint(observed) != task.motion_sha256
    ):
        raise ValueError("Reconstructed full-state parent differs from the retained observed motion or outcome")
    return index, trace


def simulate_parent(
    source: Path,
    definition: SourceLock,
    generation: GenerationSettings,
    settings: ReplaySettings,
    task: ReplayTask,
) -> ParentReplay:
    """
    Execute one bounded independent-parent replay study with no models, networking or hidden randomness.

    Args:
        source (Path): Existing verified native source cache.
        definition (SourceLock): Immutable board/physics source contract.
        generation (GenerationSettings): Original noisy archive generation settings.
        settings (ReplaySettings): Predeclared checkpoint, future and intervention budgets.
        task (ReplayTask): Exact original observed parent binding.

    Returns:
        ParentReplay: Full snapshots, every fresh side, paired contacts and deterministic controls for one parent.

    Raises:
        ValueError: If source, original motion, coupling or deterministic controls fail their acceptance contracts.
    """
    index, original = _original_motion(source, definition, generation, task)
    launch = launch_inputs(generation, index, canonical_board().width)
    no_noise = evolve(generation, nudge=0.0)
    deterministic = verify_launch(source, definition, no_noise, launch)
    floor = canonical_board().height - canonical_board().ball_r
    snapshots = []
    controls = []
    calls = 4
    for depth in settings.checkpoints:
        # Mechanical snapshots retain exact hidden velocity, but workers never receive or fit a neural model.
        frame = _crossing(original, depth, floor)
        state = state_at_frame(original, frame, definition)
        snapshot = Snapshot(
            task.parent_id,
            depth,
            frame,
            state,
            sum(contact.step <= state.step for contact in original.contacts),
            task.outcome_right,
            max((contact.step for contact in original.contacts if contact.step <= state.step), default=None),
        )
        outcomes = []
        future_contacts = []
        pairs = []
        for repetition in range(settings.replays):
            base_seed = stream_seed(settings.seed, task.parent_id, depth, repetition, "base-future")
            base = simulate_state(source, definition, generation, state, random.Random(base_seed), retain_frames=False)
            calls += 1
            outcomes.append(base.outcome == "right")
            future_contacts.append(len(base.contacts))
            if repetition >= settings.contact_pairs:
                continue
            for contact in (1, 2, 3):
                eligible = len(base.contacts) >= contact
                if eligible:
                    replacement = random.Random(
                        stream_seed(settings.seed, task.parent_id, depth, repetition, f"replacement-{contact}")
                    ).random()
                    changed = simulate_state(
                        source, definition, generation, state, PerturbedDraws(base_seed, contact, replacement), retain_frames=False
                    )
                    calls += 1
                    if changed.contacts[:contact] != base.contacts[:contact]:
                        raise ValueError("A one-draw intervention changed the prefix before its selected reflection")
                else:
                    # An unrequested draw cannot alter a deterministic continuation; preserve missing eligibility without a wasted rerun.
                    changed = base
                later = tuple(zip(base.contacts[contact:], changed.contacts[contact:], strict=False))
                pairs.append(
                    ContactPair(
                        contact,
                        repetition,
                        eligible,
                        eligible,
                        base.outcome == "right",
                        changed.outcome == "right",
                        sum(left.pin_index == right.pin_index for left, right in later),
                        len(later),
                        len(base.contacts),
                        len(changed.contacts),
                    )
                )

        same_state = tuple(
            simulate_state(
                source,
                definition,
                no_noise,
                state,
                random.Random(stream_seed(settings.seed, task.parent_id, depth, repeat, "same-state-noise-off")),
                retain_frames=False,
            )
            for repeat in (0, 1)
        )
        calls += 2
        if not _same_terminal(*same_state):
            raise ValueError("Same-state future-noise-off continuations are not deterministic")
        snapshots.append(
            SnapshotReplay(
                snapshot,
                tuple(outcomes),
                tuple(future_contacts),
                tuple(pairs),
                (same_state[0].outcome == "right", same_state[1].outcome == "right"),
                True,
            )
        )
        control_frame = _crossing(deterministic, depth, floor)
        control_state = state_at_frame(deterministic, control_frame, definition)
        repeated = tuple(
            simulate_state(
                source,
                definition,
                no_noise,
                control_state,
                random.Random(stream_seed(settings.seed, task.parent_id, depth, repeat, "separate-path-noise-off")),
                retain_frames=False,
            )
            for repeat in (0, 1)
        )
        calls += 2
        if not _same_terminal(*repeated) or repeated[0].outcome != deterministic.outcome:
            raise ValueError("Separately generated noise-off path did not preserve exact deterministic continuation")
        controls.append(
            NoiseOffCheckpoint(depth, control_frame, control_state, repeated[0].outcome == "right", repeated[1].outcome == "right", True)
        )
    result = ParentReplay(
        task.parent_id,
        index,
        task.motion_sha256,
        tuple(snapshots),
        tuple(controls),
        task.outcome_right,
        deterministic.outcome == "right",
        calls,
    )
    validate_parent(result, task, settings)
    return result


def validate_parent(result: ParentReplay, task: ReplayTask, settings: ReplaySettings) -> None:
    """
    Admit a cached or newly completed parent only when every declared component is present.

    Args:
        result (ParentReplay): Strictly structured complete mechanical result.
        task (ReplayTask): Expected archived parent identity and source motion.
        settings (ReplaySettings): Exact mechanical budgets used by the caller.

    Returns:
        None: Validates complete source-bound replay evidence without refreshing a cache.

    Raises:
        ValueError: If parent ownership, checkpoint counts, intervention eligibility or controls disagree.
    """
    if (
        result.parent_id != task.parent_id
        or result.input_motion_sha256 != task.motion_sha256
        or result.original_right != task.outcome_right
        or tuple(item.snapshot.depth for item in result.snapshots) != settings.checkpoints
        or tuple(item.depth for item in result.noise_off) != settings.checkpoints
        or any(item.snapshot.parent_id != task.parent_id for item in result.snapshots)
        or any(
            len(item.future_outcomes) != settings.replays
            or len(item.future_pin_contacts) != settings.replays
            or any(count < 0 for count in item.future_pin_contacts)
            or len(item.contact_pairs) != 3 * settings.contact_pairs
            for item in result.snapshots
        )
        or any(
            not item.future_noise_off_equal or item.future_noise_off_outcomes[0] != item.future_noise_off_outcomes[1]
            for item in result.snapshots
        )
        or any(not item.exact_equal or item.first_right != item.second_right for item in result.noise_off)
    ):
        raise ValueError("Mechanical parent receipt differs from its complete declared source/experiment contract")
    expected = {(contact, repetition) for contact in (1, 2, 3) for repetition in range(settings.contact_pairs)}
    for snapshot in result.snapshots:
        if min(snapshot.future_pin_contacts) == 0 and (max(snapshot.future_pin_contacts) != 0 or len(set(snapshot.future_outcomes)) != 1):
            raise ValueError("A fixed state without a first future stochastic reflection cannot branch into different futures")
        if {(pair.contact, pair.repetition) for pair in snapshot.contact_pairs} != expected or any(
            pair.executed != pair.eligible
            or pair.eligible != (pair.base_contacts >= pair.contact)
            or (not pair.eligible and pair.base_right != pair.perturbed_right)
            or pair.base_right != snapshot.future_outcomes[pair.repetition]
            or pair.base_contacts != snapshot.future_pin_contacts[pair.repetition]
            or not 0 <= pair.matched_later_pins <= pair.compared_later_contacts
            for pair in snapshot.contact_pairs
        ):
            raise ValueError("Mechanical contact intervention receipts are incomplete or inconsistent")
