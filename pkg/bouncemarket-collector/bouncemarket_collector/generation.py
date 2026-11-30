"""
Run independent pinned upstream drops without clocks, networking or model inference in workers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Literal

from attrs import frozen
from bouncemarket.game.layout import canonical_board
from bouncemarket.trajectories.history_store import HistoryStore
from bouncemarket.trajectories.records import Sample, Trajectory, bottom_contact
from bouncemarket.trajectories.serialization import record_converter

from bouncemarket_collector.upstream import SourceLock, load_engine, source_lock, verify_source

__all__ = ["GenerationSettings", "GeneratedLaunch", "generation_namespace", "launch_inputs", "generate_drop", "generate_history"]

_LOGGER = logging.getLogger(__name__)


@frozen
class GenerationSettings:
    """
    Retain explicit independent-drop generation inputs, separate from elapsed time.

    Attributes:
        seed (int): Local deterministic dataset seed; never a remote hidden seed.
        gravity (float): Downward acceleration from the reviewed public defaults.
        bounce (float): Normal restitution from the reviewed public defaults.
        nudge (float): Seeded random pin-turn scale from the reviewed public defaults.
    """

    seed: int = 7
    gravity: float = 400.0
    bounce: float = 0.85
    nudge: float = 0.003

    def __attrs_post_init__(self) -> None:
        """
        Validate physical settings before any upstream calculation.

        Returns:
            None: Keeps seeds and finite physical values in their supported domains.

        Raises:
            ValueError: If a setting is invalid.
        """
        if (
            type(self.seed) is not int
            or not 0 <= self.seed < 2**32
            or any(not math.isfinite(value) for value in (self.gravity, self.bounce, self.nudge))
            or not 0 < self.gravity <= 10000
            or not 0 <= self.bounce <= 1
            or not 0 <= self.nudge <= 0.1
        ):
            raise ValueError("Use a 32-bit seed and bounded finite gravity, restitution and nudge settings")


@frozen
class GeneratedLaunch:
    """
    Retain the exact independent launch inputs used by a generated drop.

    Attributes:
        index (int): Nonnegative candidate identity, including candidates excluded by admission.
        start_x (float): Fifteen-significant-digit launch coordinate in pixels.
        nudge_seed (int): Independent local 63-bit pin-turn seed.
    """

    index: int
    start_x: float
    nudge_seed: int


def generation_namespace(settings: GenerationSettings, source_revision: str) -> str:
    """
    Bind source and generation settings into a stable round-identity prefix.

    Args:
        settings (GenerationSettings): Explicit generation inputs.
        source_revision (str): Immutable reviewed upstream source identity.

    Returns:
        str: Non-sensitive synthetic namespace with a collision-resistant settings digest.
    """
    import cattrs

    payload = {"source": source_revision, "settings": cattrs.unstructure(settings)}
    return f"generated-{hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]}"


def launch_inputs(settings: GenerationSettings, index: int, board_width: float) -> GeneratedLaunch:
    """
    Resolve one launch without running physics or reading ambient randomness.

    Args:
        settings (GenerationSettings): Explicit dataset seed and physical settings.
        index (int): Nonnegative independent candidate identity below 2**63.
        board_width (float): Positive finite width of the verified board in pixels.

    Returns:
        GeneratedLaunch: Exact inputs shared by collection and counterfactual replay.

    Raises:
        ValueError: If the candidate identity or board width is invalid.
    """
    if type(index) is not int or not 0 <= index < 2**63 or not math.isfinite(board_width) or board_width <= 0:
        raise ValueError("Use a nonnegative independent-drop index below 2**63 and a positive finite board width")

    # Preserve the original stream, draw order and decimal conversion so archived paths replay exactly.
    generator = random.Random(f"bouncemarket-collector-v1:{settings.seed}:{index}")
    start = float(f"{generator.uniform(board_width / 6, board_width * 5 / 6):.15g}")
    return GeneratedLaunch(index, start, generator.getrandbits(63))


def generate_drop(source: Path, settings: GenerationSettings, index: int, definition: SourceLock | None = None) -> Trajectory:
    """
    Call the pinned upstream functions directly for one independent seeded launch.

    Args:
        source (Path): Already verified ignored upstream source directory.
        settings (GenerationSettings): Fixed physical values and dataset seed.
        index (int): Nonnegative independent substream identity.
        definition (SourceLock | None): Explicit reviewed source contract, or the packaged lock by default.

    Returns:
        Trajectory: Served-resolution synthetic motion with explicit completion evidence.

    Raises:
        ValueError: If upstream functions, board geometry or returned motion violate their pinned contracts.
    """
    lock = definition if definition is not None else source_lock()
    engine = load_engine(source, lock)
    board = canonical_board()
    launch = launch_inputs(settings, index, board.width)
    simulate: object = getattr(engine, "simulate_drop", None)
    positions: object = getattr(engine, "positions", None)
    if not callable(simulate) or not callable(positions):
        raise ValueError("Pinned upstream drop and position functions are missing")
    returned: object = simulate(launch.start_x, settings.gravity, settings.bounce, settings.nudge, launch.nudge_seed)
    states, outcome = record_converter().structure(returned, tuple[list[tuple[float, float, float, float]], Literal["left", "right"]])
    values: object = positions(states)
    path = record_converter().structure(values, tuple[tuple[float, float], ...])
    if not 3 <= len(path) <= 100000 or any(len(state) != 4 for state in states):
        raise ValueError("Pinned upstream path exceeds the supported frame bound")
    samples = tuple(Sample(frame, x, y) for frame, (x, y) in enumerate(path))
    complete = bottom_contact(samples, board) != "unobserved"
    return Trajectory(
        f"{generation_namespace(settings, lock.revision)}-{index:09d}",
        "synthetic",
        board,
        samples,
        fps=60.0,
        start_observed=True,
        result_added=True,
        outcome=outcome,
        complete=complete,
        incomplete_reason="" if complete else "Upstream terminal crossing lacks the stored-round bottom-contact evidence",
    )


def generate_history(
    source: Path,
    settings: GenerationSettings,
    store: HistoryStore,
    *,
    records: int,
    workers: int = 4,
    definition: SourceLock | None = None,
) -> dict[str, int | str]:
    """
    Fill an owned cache with arbitrary requested complete unique drops through bounded worker queues.

    Args:
        source (Path): Existing verified source cache; no network access occurs here.
        settings (GenerationSettings): Predeclared physical values and independent dataset seed.
        store (HistoryStore): Caller-owned exclusively locked complete-drop cache.
        records (int): Positive target count up to the signed 32-bit inventory format limit.
        workers (int): One through 32 local CPU processes, separate from Metal model training.
        definition (SourceLock | None): Explicit reviewed source contract for controlled library use.

    Returns:
        dict[str, int | str]: Actual counts, newly represented 60 Hz frames and source identity.

    Raises:
        ValueError: If workload, source, settings or existing cache ownership is inconsistent.
    """

    lock = verify_source(source, definition=definition)
    if not 1 <= records <= 2**31 - 1 or not 1 <= workers <= 32:
        raise ValueError("Use bounded physical settings, a 32-bit seed, a positive drop target and 1-32 CPU workers")
    prefix = generation_namespace(settings, lock.revision)
    store.bind_scope(prefix)
    count, _ = store.inventory()
    if count:
        last = next(store.records(limit=1, offset=count - 1))
        if store.inventory(prefix=prefix + "-")[0] != count:
            raise ValueError("Existing generation cache belongs to different source/settings; select its original inputs or a new cache")
        index = int(last.round_id.rsplit("-", 1)[1]) + 1
    else:
        index = 0
    _LOGGER.info("Generating upstream drops offline: %d/%d complete drops cached; %d CPU workers", count, records, workers)
    pending: deque[Future[Trajectory]] = deque()
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
    completed = False
    frames = 0
    attempted = 0
    try:
        while count < records:
            # Keep a bounded number of full paths in flight; worker results are consumed in index order.
            while len(pending) < min(workers * 2, records - count):
                pending.append(pool.submit(generate_drop, source, settings, index, lock))
                index += 1
            record = pending.popleft().result(timeout=60)
            attempted += 1
            if attempted > 4 * records + 100:
                raise ValueError(
                    "Generation did not yield enough unique complete motion within its candidate allowance; cached progress is retained"
                )
            if record.complete:
                added = store.add(record)
                count += int(added)
                frames += len(record.samples) if added else 0
            if count % 100 == 0:
                _LOGGER.info("Generated and cached %d/%d complete independent drops", count, records)
        completed = True
    finally:
        # Cancellation or a stalled upstream call must terminate and reap all owned workers.
        if completed:
            pool.shutdown(wait=True, cancel_futures=True)
        else:
            pool.terminate_workers()
    result: dict[str, int | str] = {
        "records": count,
        "requested_records": records,
        "attempted_new_drops": attempted,
        "new_frames": frames,
        "upstream_revision": lock.revision,
    }
    _LOGGER.info("Completed offline generation: %d unique complete synthetic drops", count)
    return result
