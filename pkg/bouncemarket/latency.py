"""
Own optional per-public-frame monotonic timing without retaining payloads, account identifiers or credentials.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal

from attrs import asdict, define, field, frozen

if TYPE_CHECKING:
    from typing import TextIO

__all__ = [
    "Bucket",
    "TimingSpan",
    "FrameTiming",
    "FrameTrace",
    "LatencyRecorder",
    "recording_scope",
    "processing_frame",
    "processing_stage",
    "current_trace",
    "chunk_received",
    "chunk_timestamp",
    "exclusive_buckets",
]

Bucket = Literal["cpu", "gpu", "transfer", "wait", "overhead"]
_LOGGER = logging.getLogger(__name__)
_RECORDER: ContextVar[LatencyRecorder | None] = ContextVar("bouncemarket_latency_recorder", default=None)
_FRAME: ContextVar[FrameTrace | None] = ContextVar("bouncemarket_latency_frame", default=None)


@frozen
class TimingSpan:
    """
    Retain one labeled wall interval and optional synchronized accelerator event duration.

    Attributes:
        stage (str): Project-owned bounded stage name, never external payload text.
        bucket (Bucket): CPU wall work, GPU completion, transfer completion, buffering/wait or instrumentation overhead.
        start_ns (int): Nanoseconds after the first locally received public-event bytes.
        end_ns (int): Completion boundary on that same monotonic clock.
        depth (int): Nesting depth for flame-style presentation and exclusive accounting.
        device_ms (float | None): Optional accelerator event interval, separate from host wall time and never summed into it.
    """

    stage: str
    bucket: Bucket
    start_ns: int
    end_ns: int
    depth: int
    device_ms: float | None = None


@frozen
class FrameTiming:
    """
    Bind every stage and absolute end-to-end duration for one processed public frame.

    Attributes:
        sequence (int): Local measurement order, without a player or server round identifier.
        frame (int | None): Announced causal server frame, absent before public decoding succeeds.
        mode (str): Live SSE or explicitly labeled stored-input replay.
        device (str): Actual model inference device, initially unassigned.
        complete (bool): Whether the processing callback returned normally.
        total_ns (int): Local first-byte receipt through completion; excludes serialization of this timing record itself.
        values (tuple[float, ...]): Causal normalized x,y and optional observed vx,vy in the model's signature order.
        spans (tuple[TimingSpan, ...]): All nested wall intervals with completed device timing where available.
    """

    sequence: int
    frame: int | None
    mode: str
    device: str
    complete: bool
    total_ns: int
    values: tuple[float, ...]
    spans: tuple[TimingSpan, ...]


@define
class FrameTrace:
    """
    Own mutable instrumentation state for one active public frame only.

    Attributes:
        clock (Callable[[], int]): Caller-owned monotonic nanosecond clock.
        started_ns (int): First local byte receipt, or stored-replay admission boundary.
        sequence (int): Local sequence without external identifiers.
        mode (str): Explicit measurement source.
        frame (int | None): Decoded causal frame.
        device (str): Actual inference backend.
        values (tuple[float, ...]): Causal model features, never hidden future state.
        spans (list[TimingSpan]): Completed bounded stage intervals.
    """

    clock: Callable[[], int] = field(repr=False)
    started_ns: int
    sequence: int
    mode: str
    frame: int | None = None
    device: str = "unassigned"
    values: tuple[float, ...] = ()
    spans: list[TimingSpan] = field(factory=list)
    _depth: int = field(default=0, init=False)

    @contextmanager
    def stage(self, name: str, bucket: Bucket) -> Generator[None]:
        """
        Complete one nested interval even if processing raises or the stream is closed.

        Args:
            name (str): Fixed project-owned bounded stage label.
            bucket (Bucket): Explicit processing responsibility.

        Yields:
            None: Work whose complete wall duration belongs to this stage.

        Raises:
            ValueError: If a stage label, nesting or per-frame span budget is invalid.
        """
        if not name or len(name) > 96 or self._depth >= 16 or len(self.spans) >= 256:
            raise ValueError("Use bounded project-owned latency stage labels and nesting")
        started = self.clock() - self.started_ns
        depth = self._depth
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
            self.spans.append(TimingSpan(name, bucket, started, self.clock() - self.started_ns, depth))

    def device_interval(self, milliseconds: float) -> None:
        """
        Attach a completed event interval to the latest accelerator wall stage.

        Args:
            milliseconds (float): Nonnegative measured event interval on the executing device.

        Returns:
            None: Replaces only the latest immutable timing span.

        Raises:
            ValueError: If the measurement is unsupported or no stage has completed.
        """
        if not math.isfinite(milliseconds) or milliseconds < 0 or not self.spans:
            raise ValueError("Use a finite completed accelerator event interval")
        previous = self.spans[-1]
        self.spans[-1] = TimingSpan(previous.stage, previous.bucket, previous.start_ns, previous.end_ns, previous.depth, milliseconds)


@define
class LatencyRecorder:
    """
    Stream bounded frame measurements without changing purchase, capture or model-selection authority.

    Attributes:
        stream (TextIO): Caller-owned JSONL sink; no raw messages or credentials are accepted.
        clock (Callable[[], int]): Runtime-owned monotonic clock.
        max_frames (int): Explicit positive recording cap; later processing proceeds without trace retention.
        mode (str): Explicit live-SSE or retained-input provenance used by the stream decoder.
        recorded (int): Actual completed or failed frame records written.
        last_chunk_ns (int | None): Latest chunk receipt on the same clock, separate from decoded frame state.
    """

    stream: TextIO = field(repr=False)
    clock: Callable[[], int] = field(repr=False)
    max_frames: int = 10000
    mode: str = "live-sse"
    recorded: int = field(default=0, init=False)
    last_chunk_ns: int | None = field(default=None, init=False)

    def __attrs_post_init__(self) -> None:
        """
        Reject an unbounded instrumentation request before opening any game stream.

        Returns:
            None: Confirms a positive bounded retention budget.

        Raises:
            ValueError: If the requested frame cap is outside one through 100000.
        """
        if type(self.max_frames) is not int or not 1 <= self.max_frames <= 100000:
            raise ValueError("Record one through 100000 latency frames")

    def finish(self, trace: FrameTrace, *, complete: bool) -> None:
        """
        Freeze and flush one complete trace before releasing its frame-local context.

        Args:
            trace (FrameTrace): Owned active public frame state.
            complete (bool): Whether its processing returned normally.

        Returns:
            None: Writes finite structured timing evidence without external identifiers.
        """
        timing = FrameTiming(
            trace.sequence,
            trace.frame,
            trace.mode,
            trace.device,
            complete,
            self.clock() - trace.started_ns,
            trace.values,
            tuple(trace.spans),
        )
        exclusive_buckets(timing)
        self.stream.write(json.dumps(asdict(timing), allow_nan=False) + "\n")
        self.stream.flush()
        self.recorded += 1
        if self.recorded == self.max_frames:
            _LOGGER.info("Latency recording cap reached: %d frames; processing continues", self.recorded)


@contextmanager
def recording_scope(recorder: LatencyRecorder) -> Generator[None]:
    """
    Install one explicitly owned timing sink only for this synchronous runtime context.

    Args:
        recorder (LatencyRecorder): Already entered caller-owned sink and explicit clock.

    Yields:
        None: Processing context with bounded optional instrumentation enabled.
    """
    token = _RECORDER.set(recorder)
    _LOGGER.info("Starting bounded per-frame latency recording: max_frames=%d", recorder.max_frames)
    try:
        yield
    finally:
        _RECORDER.reset(token)
        _LOGGER.info("Finished per-frame latency recording: frames=%d", recorder.recorded)


def chunk_received() -> None:
    """
    Mark an actual decoded HTTP chunk receipt when an explicit recorder owns this context.

    Returns:
        None: Updates only the active recorder's monotonic receipt boundary.
    """
    recorder = _RECORDER.get()
    if recorder is not None:
        recorder.last_chunk_ns = recorder.clock()


def chunk_timestamp() -> int | None:
    """
    Read the latest local receipt without inventing a network or server timestamp.

    Returns:
        int | None: Actual active chunk receipt, or unavailable when instrumentation is disabled.
    """
    recorder = _RECORDER.get()
    return recorder.last_chunk_ns if recorder is not None else None


@contextmanager
def processing_frame(received_ns: int | None = None, *, mode: str | None = None) -> Generator[FrameTrace | None]:
    """
    Own one optional frame from local receipt through callback completion.

    Args:
        received_ns (int | None): First local public-event byte receipt, or None to start at this admission boundary.
        mode (str | None): Explicit measurement source, or the runtime recorder's declared source.

    Yields:
        FrameTrace | None: Owned trace, or None when disabled or its cap is reached.
    """
    recorder = _RECORDER.get()
    if recorder is None or recorder.recorded >= recorder.max_frames:
        yield None
        return
    ready = recorder.clock()
    trace = FrameTrace(
        recorder.clock, ready if received_ns is None else received_ns, recorder.recorded, recorder.mode if mode is None else mode
    )
    if ready > trace.started_ns:
        trace.spans.append(TimingSpan("Receive buffering / dispatch wait", "wait", 0, ready - trace.started_ns, 0))
    token = _FRAME.set(trace)
    complete = False
    try:
        yield trace
        complete = True
    finally:
        _FRAME.reset(token)
        recorder.finish(trace, complete=complete)


def current_trace() -> FrameTrace | None:
    """
    Resolve optional instrumentation without reading environment or introducing a new runtime owner.

    Returns:
        FrameTrace | None: Current public frame, absent for ordinary unprofiled inference.
    """
    return _FRAME.get()


@contextmanager
def processing_stage(name: str, bucket: Bucket = "cpu") -> Generator[None]:
    """
    Label work on an active frame while preserving ordinary unprofiled execution.

    Args:
        name (str): Fixed project-owned stage label.
        bucket (Bucket): Explicit wall-time responsibility.

    Yields:
        None: Unchanged work with optional stage timing.
    """
    trace = current_trace()
    if trace is None:
        yield
    else:
        with trace.stage(name, bucket):
            yield


def exclusive_buckets(timing: FrameTiming) -> dict[Bucket, int]:
    """
    Partition total wall time by deepest active stage, counting nested work exactly once.

    Args:
        timing (FrameTiming): Immutable per-frame monotonic intervals.

    Returns:
        dict[Bucket, int]: Exclusive nanoseconds summing exactly to end-to-end latency; gaps remain instrumentation/unattributed overhead.

    Raises:
        ValueError: If durations, feature values, interval bounds or nesting are inconsistent.
    """
    if (
        type(timing.total_ns) is not int
        or timing.total_ns < 0
        or len(timing.spans) > 256
        or len(timing.values) not in {0, 2, 4, 6}
        or any(not math.isfinite(value) for value in timing.values)
        or any(
            not 0 <= span.start_ns <= span.end_ns <= timing.total_ns
            or not 0 <= span.depth < 16
            or not span.stage
            or len(span.stage) > 96
            or span.device_ms is not None
            and (not math.isfinite(span.device_ms) or span.device_ms < 0)
            for span in timing.spans
        )
    ):
        raise ValueError("Frame timing contains invalid monotonic intervals or features")
    boundaries = sorted({0, timing.total_ns, *(span.start_ns for span in timing.spans), *(span.end_ns for span in timing.spans)})
    result: dict[Bucket, int] = {"cpu": 0, "gpu": 0, "transfer": 0, "wait": 0, "overhead": 0}
    for left, right in zip(boundaries, boundaries[1:], strict=False):
        active = [span for span in timing.spans if span.start_ns <= left and span.end_ns >= right and span.end_ns > span.start_ns]
        if active:
            deepest = max(span.depth for span in active)
            selected = [span for span in active if span.depth == deepest]
            if len(selected) != 1:
                raise ValueError("Independent latency stages overlap at the same nesting depth")
            bucket = selected[0].bucket
        else:
            bucket = "overhead"
        result[bucket] += right - left
    return result
