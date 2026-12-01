"""
Replay retained public observations through the real decoder, tracker, causal inference and pure decision filters.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from collections.abc import Callable, Iterator
from contextlib import closing
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
import torch

from bouncemarket.game.events import decode_events
from bouncemarket.game.models import GameState, MarketPrices
from bouncemarket.game.purchase import PurchasePolicy, choose_purchase
from bouncemarket.game.tracking import RoundTracker
from bouncemarket.latency import (
    FrameTiming,
    LatencyRecorder,
    chunk_received,
    current_trace,
    exclusive_buckets,
    processing_stage,
    recording_scope,
)
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.devices import resolve_device, synchronize
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.learning.inference import predict_probability
from bouncemarket.storage import publish_bytes
from bouncemarket.studies.latency_records import (
    DeviceLatency,
    LatencyDistribution,
    LatencyMetadata,
    LatencyQuantiles,
    LatencyReport,
    LatencyRuntime,
    LatencySummary,
)
from bouncemarket.trajectories.serialization import record_converter
from bouncemarket.visualization.provenance import source_digests

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["latency_sources", "read_timings", "read_latency_report", "timing_summary", "run_latency"]

_LOGGER = logging.getLogger(__name__)
_MAX_TRACE_BYTES = 256 * 1024 * 1024


def latency_sources() -> dict[str, str]:
    """
    Bind owned timing, parser and decision source without retaining local installation paths.

    Returns:
        dict[str, str]: Exact package-relative source digests.
    """
    result = source_digests(
        (
            "latency.py",
            "learning/profiling.py",
            "learning/inference.py",
            "learning/features.py",
            "learning/network.py",
            "learning/kernels.py",
            "game/events.py",
            "game/tracking.py",
            "game/capture.py",
            "game/client.py",
            "game/purchase.py",
            "game/automation.py",
            "cli/commands/automation.py",
            "studies/latency.py",
            "studies/latency_records.py",
            "visualization/latency.py",
            "visualization/style.py",
            "cli/commands/latency.py",
        )
    )
    result["schemas/game.json"] = hashlib.sha256(files("bouncemarket").joinpath("schemas/game.json").read_bytes()).hexdigest()
    return result


def read_timings(path: Path) -> tuple[FrameTiming, ...]:
    """
    Load a bounded retained JSONL trace and validate every interval before aggregation.

    Args:
        path (Path): Existing regular timing file, never a raw game/event capture.

    Returns:
        tuple[FrameTiming, ...]: Complete structured records including explicit failed/early-frame evidence.

    Raises:
        ValueError: If file size, row count, line size or any interval contract is invalid.
    """
    if not path.is_file() or path.is_symlink() or path.stat().st_size > _MAX_TRACE_BYTES:
        raise ValueError("Use a regular latency JSONL file below 256 MiB")
    converter = record_converter()
    result = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if index >= 100000 or len(line) > 256 * 1024:
                raise ValueError("Latency records exceed their bounded row or line budget")
            item = converter.structure(json.loads(line), FrameTiming)
            exclusive_buckets(item)
            result.append(item)
    return tuple(result)


def read_latency_report(path: Path) -> LatencyReport:
    """
    Read the original flat report into composed contracts and verify its sibling raw timing binding.

    Args:
        path (Path): Existing measurement report beside its exact frame-latency.jsonl source.

    Returns:
        LatencyReport: Strictly structured source, preload and statistical evidence without new inference.

    Raises:
        ValueError: If the report is oversized, linked, malformed or bound to different raw timing bytes.
    """
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Use an existing regular latency report below eight MiB")
    payload: object = json.loads(path.read_bytes())
    if not isinstance(payload, dict):
        raise ValueError("A latency report requires its complete named object contract")
    report = LatencyReport.from_wire(payload)
    raw = path.with_name("frame-latency.jsonl")
    if not raw.is_file() or raw.is_symlink() or raw.stat().st_size > _MAX_TRACE_BYTES:
        raise ValueError("The bound raw timing file is unavailable or oversized")
    if hashlib.sha256(raw.read_bytes()).hexdigest() != report.metadata.raw_sha256:
        raise ValueError("Latency report raw timing digest differs from the retained evidence")
    return report


def timing_summary(timings: tuple[FrameTiming, ...]) -> LatencySummary:
    """
    Report absolute latency and exclusive wall buckets from identical completed decision frames.

    Args:
        timings (tuple[FrameTiming, ...]): Validated retained frame measurements.

    Returns:
        LatencySummary: Per-device counts, end-to-end percentiles, absolute bucket means and separate device-event percentiles.
    """
    rows = []
    for device in sorted({item.device for item in timings if item.values and item.complete}):
        selected = tuple(item for item in timings if item.device == device and item.values and item.complete)
        total = np.asarray([item.total_ns / 1e6 for item in selected])
        buckets = [exclusive_buckets(item) for item in selected]
        device_stages = sorted({span.stage for item in selected for span in item.spans if span.device_ms is not None})
        rows.append(
            DeviceLatency(
                device=device,
                frames=len(selected),
                first_decision_ms_after_preload=float(total[0]),
                steady_excluded_initial_decisions=min(20, len(selected)),
                steady_frames=max(0, len(selected) - 20),
                steady_end_to_end_ms=(
                    LatencyQuantiles(float(np.median(total[20:])), float(np.percentile(total[20:], 95))) if len(selected) > 20 else None
                ),
                end_to_end_ms=LatencyDistribution(
                    min=float(total.min()),
                    p50=float(np.median(total)),
                    p95=float(np.percentile(total, 95)),
                    p99=float(np.percentile(total, 99)),
                    max=float(total.max()),
                    mean=float(total.mean()),
                ),
                exclusive_bucket_mean_ms={bucket: float(np.mean([value[bucket] / 1e6 for value in buckets])) for bucket in buckets[0]},
                device_event_ms={
                    stage: LatencyQuantiles(float(np.median(values)), float(np.percentile(values, 95)))
                    for stage in device_stages
                    if (
                        values := [
                            span.device_ms for item in selected for span in item.spans if span.stage == stage and span.device_ms is not None
                        ]
                    )
                },
            )
        )
    return LatencySummary(
        records=len(timings),
        decision_frames=sum(bool(item.values) and item.complete for item in timings),
        incomplete_records=sum(not item.complete for item in timings),
        devices=tuple(rows),
        scope=(
            "Local receipt to processing completion. Exclusive deepest-stage wall buckets sum to total; "
            "GPU/transfer buckets include host dispatch and synchronization. Device events are separate stream intervals, "
            "not kernel utilization. CPU spans are wall time, not CPU core utilization. Trace serialization is excluded; "
            "instrumentation gaps are retained. Stored replay does not infer server clock, remote transport, actual order "
            "round trip or training-worker timing. All frames remain in the plots; steady summaries exclude the first 20 "
            "decisions per device. Model preload completes before the first local frame receipt."
        ),
    )


def _payloads(trajectory: Trajectory, count: int, buffer_frames: int) -> tuple[bytes, ...]:
    """
    Prepare causal public projections outside the measured interval without copying original labels or account data.

    Args:
        trajectory (Trajectory): One retained independent path.
        count (int): Maximum admitted original frames, preserving source order.
        buffer_frames (int): Explicit trailing public-position buffer size.

    Returns:
        tuple[bytes, ...]: Synthetic-quote SSE records whose positions never exceed the announced frame.
    """
    result = []
    for index, sample in enumerate(trajectory.samples[:count]):
        first = max(0, index + 1 - buffer_frames)
        state = GameState(
            True,
            True,
            _PRICES,
            _PRICES,
            sample.frame,
            trajectory.samples[first].frame,
            tuple((item.x, item.y) for item in trajectory.samples[first : index + 1]),
        )
        result.append(b"event: game\ndata: " + json.dumps(cattrs.unstructure(state), allow_nan=False).encode() + b"\n\n")
    return tuple(result)


_PRICES = MarketPrices(0.5, 0.5)


def run_latency(
    rounds: tuple[Trajectory, ...],
    output: Path,
    *,
    model_path: Path | None,
    devices: tuple[str, ...],
    frames: int,
    clock: Callable[[], int],
    recorded_at: str,
    source_revision: str,
    buffer_frames: int = 120,
) -> LatencyReport:
    """
    Measure the same causal public-frame sequence on explicit frozen-model backends without any orders or network access.

    Args:
        rounds (tuple[Trajectory, ...]): Retained independent source paths; only their observed positions enter the pipeline.
        output (Path): New exclusive study root.
        model_path (Path | None): Frozen portable classifier, or the packaged current default.
        devices (tuple[str, ...]): Explicit CPU/Metal/CUDA comparison; unavailable devices fail without fallback.
        frames (int): One through 10000 source frames per requested device.
        clock (Callable[[], int]): Runtime-owned monotonic nanosecond clock.
        recorded_at (str): Actual UTC measurement start supplied by orchestration.
        source_revision (str): Exact committed measurement implementation supplied by the orchestration boundary.
        buffer_frames (int): Explicit three through 4096 trailing positions per public projection.

    Returns:
        LatencyReport: Composed absolute timing summary and source/model/input provenance, with raw JSONL retained separately.

    Raises:
        ValueError: If workload, backend, trajectory or source stability violates the declared measurement contract.
    """
    if (
        not rounds
        or not 1 <= frames <= 10000
        or not 3 <= buffer_frames <= 4096
        or not 1 <= len(devices) <= 3
        or len(set(devices)) != len(devices)
    ):
        raise ValueError("Use retained paths, unique explicit devices and bounded frame/buffer budgets")
    execution = tuple(resolve_device(name) for name in devices)
    before = latency_sources()
    output.mkdir(parents=True, exist_ok=False)
    (output / "data").mkdir()
    source_rows = []
    remaining = frames
    for trajectory in rounds:
        if remaining <= 0:
            break
        payloads = _payloads(trajectory, remaining, buffer_frames)
        source_rows.append((trajectory, payloads))
        remaining -= len(payloads)
    if remaining > 0:
        raise ValueError("Retained observations do not contain the declared frame budget")
    model_bytes = (
        model_path.read_bytes() if model_path is not None else files("bouncemarket").joinpath("assets/default-model.json").read_bytes()
    )
    publish_bytes(model_bytes, output / "data/model.json")
    _LOGGER.info("Measuring %d identical stored public frames on %s", frames, ",".join(devices))
    path = output / "data/frame-latency.jsonl"
    predictions: dict[str, list[float]] = {}
    preload_ms: dict[str, float] = {}
    with path.open("x", encoding="utf-8") as stream:
        for device in execution:
            preload_started = clock()
            model, _ = load_model(output / "data/model.json", device=device.type)
            synchronize(device)
            preload_ms[device.type] = (clock() - preload_started) / 1e6
            predictions[device.type] = []
            with recording_scope(LatencyRecorder(stream, clock, frames, "stored-sse-replay")):
                for number, (trajectory, payloads) in enumerate(source_rows):
                    tracker = RoundTracker(trajectory.board, f"latency-replay-{number}", dropping=False)

                    def chunks(payloads: tuple[bytes, ...] = payloads) -> Iterator[bytes]:
                        """
                        Mark local stored-payload admission without simulating remote network time.

                        Args:
                            payloads (tuple[bytes, ...]): Prebuilt original causal public projections.

                        Yields:
                            bytes: Next bounded stored SSE record after its local receipt boundary.
                        """
                        for payload in payloads:
                            chunk_received()
                            yield payload

                    with closing(decode_events(chunks())) as updates:
                        for state in updates:
                            with processing_stage("Track independent round and observed positions"):
                                tracker.push(state, 0.0)
                            if state.frame is None or len(tracker.samples) < 3:
                                continue
                            with processing_stage("Build causal trajectory snapshot"):
                                snapshot = tracker.snapshot()
                            if snapshot is None:
                                raise ValueError("A stored admitted frame lost its causal observed prefix")
                            with processing_stage("Forecast and decision callback"):
                                probability = predict_probability(model, snapshot, state.frame)
                                with processing_stage("Policy: probability, edge, price and funds filters"):
                                    choose_purchase(1 - probability, probability, 0.5, 0.5, PurchasePolicy(), 0.05, None)
                                with processing_stage("Commit numerical prediction evidence"):
                                    predictions[device.type].append(probability)
                            if current_trace() is None:
                                raise ValueError("The declared stored-frame instrumentation cap was lost")
    baseline = predictions[execution[0].type]
    if any(not np.allclose(values, baseline, rtol=1e-5, atol=2e-6) for values in predictions.values()):
        raise ValueError("Device latency comparison changed frozen-model predictions beyond the explicit parity tolerance")
    if latency_sources() != before:
        raise ValueError("Latency implementation changed while measuring")
    summary = timing_summary(read_timings(path))
    metadata = LatencyMetadata(
        version=1,
        source_revision=source_revision,
        recorded_at=recorded_at,
        runtime=LatencyRuntime(platform.python_version(), str(torch.__version__), platform.machine(), torch.get_num_threads()),
        source_sha256=before,
        model_sha256=hashlib.sha256(model_bytes).hexdigest(),
        input_motion_sha256=tuple(motion_fingerprint(item) for item, _ in source_rows),
        buffer_frames=buffer_frames,
        frames_per_device=frames,
        raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        first_call_included=True,
        preload_ms_excluded_from_frame_latency=preload_ms,
        warmup=0,
        synthetic_quotes=_PRICES,
        orders=0,
    )
    report = LatencyReport(metadata, summary)
    publish_bytes((json.dumps(report.to_wire(), indent=2, allow_nan=False) + "\n").encode(), output / "data/latency-report.json")
    _LOGGER.info("Completed per-frame latency evidence with device probability parity and exact wall accounting")
    return report
