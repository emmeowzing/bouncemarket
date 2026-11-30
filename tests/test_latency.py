"""
Verify exact wall accounting, optional live instrumentation and stored-frame pipeline evidence without network or orders.
"""

from __future__ import annotations

import io
import itertools
import json
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns

import pytest
from attrs import evolve
from bouncemarket.cli import main
from bouncemarket.game.events import decode_events
from bouncemarket.latency import (
    FrameTiming,
    LatencyRecorder,
    TimingSpan,
    chunk_received,
    current_trace,
    exclusive_buckets,
    processing_frame,
    processing_stage,
    recording_scope,
)
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.inference import predict_probability
from bouncemarket.studies.latency import read_latency_report, read_timings, run_latency, timing_summary
from bouncemarket.studies.latency_records import LatencyReport
from bouncemarket.visualization.latency import render_latency

from tests.support import analytic_round


def test_layout_guard_rejects_an_off_canvas_caption() -> None:
    """
    Check a deliberately clipped visual annotation without reading an exported image.

    Returns:
        None: The owned renderer accepts normal layout and rejects the independently placed outside caption.
    """
    from bouncemarket.visualization.style import check_layout_bounds, create_figure

    figure, _ = create_figure("Synthetic layout", "Do all labels fit within their canvas?")
    check_layout_bounds(figure)
    figure.text(1.5, 0.5, "Deliberately outside the canvas")
    with pytest.raises(ValueError, match="outside"):
        check_layout_bounds(figure)


def test_fragmented_public_event_starts_at_its_first_received_byte(tmp_path: Path) -> None:
    """
    Retain partial-line buffering time rather than moving receipt to the final chunk.

    Args:
        tmp_path (Path): Owned trace output.

    Returns:
        None: Independently controlled chunk times produce the exact expected buffering wait and causal frame.
    """
    sink = io.StringIO()
    ticks = itertools.count(1000, 1000)
    payload = b'event: game\ndata: {"dropping":false,"betting_open":false,"prices":{"left":0.5,"right":0.5},"frame":20}\n\n'

    def chunks() -> Iterator[bytes]:
        """
        Admit two fragments at separate explicit local receipt boundaries.

        Yields:
            bytes: First incomplete line followed by the complete remaining public event.
        """
        for part in (payload[:3], payload[3:]):
            chunk_received()
            yield part

    with recording_scope(LatencyRecorder(sink, lambda: next(ticks))):
        assert len(tuple(decode_events(chunks()))) == 1
    path = tmp_path / "trace.jsonl"
    path.write_text(sink.getvalue())
    timing = read_timings(path)[0]
    assert timing.frame == 20 and timing.complete
    assert exclusive_buckets(timing)["wait"] == 2000


def test_exclusive_wall_accounting_obeys_nesting_and_complete_partition() -> None:
    """
    Account for nested GPU and transfer work using an independently specified interval example.

    Returns:
        None: Nested intervals count once, gaps remain explicit, and impossible overlapping peers fail.
    """
    timing = FrameTiming(
        0,
        10,
        "synthetic",
        "mps",
        True,
        110,
        (0.5, 0.5),
        (
            TimingSpan("CPU parent", "cpu", 0, 100, 0),
            TimingSpan("GPU", "gpu", 10, 40, 1),
            TimingSpan("Transfer", "transfer", 60, 80, 1),
        ),
    )
    result = exclusive_buckets(timing)
    assert result == {"cpu": 50, "gpu": 30, "transfer": 20, "wait": 0, "overhead": 10}
    assert sum(result.values()) == timing.total_ns
    with pytest.raises(ValueError, match="overlap"):
        exclusive_buckets(evolve(timing, spans=(*timing.spans, TimingSpan("Peer", "cpu", 20, 50, 1))))
    with pytest.raises(ValueError, match="invalid"):
        exclusive_buckets(evolve(timing, total_ns=10))
    with pytest.raises(ValueError, match="invalid"):
        exclusive_buckets(evolve(timing, spans=(TimingSpan("GPU", "gpu", 10, 40, 0, float("nan")),)))


def test_optional_trace_cleans_up_failures_and_respects_recording_cap(tmp_path: Path) -> None:
    """
    Preserve ordinary processing after the timing cap and flush interrupted evidence without leaking context.

    Args:
        tmp_path (Path): Owned retained timing file.

    Returns:
        None: Only the declared frame budget is retained, failed frames remain explicit and runtime contexts restore.
    """
    ticks = itertools.count(100, 10)
    sink = io.StringIO()
    recorder = LatencyRecorder(sink, lambda: next(ticks), 1)
    with recording_scope(recorder):
        with pytest.raises(ValueError, match="synthetic"):
            with processing_frame() as trace:
                assert trace is not None
                with processing_stage("Synthetic operation"):
                    int("synthetic failure")
        with processing_frame() as absent:
            assert absent is None
    assert current_trace() is None and recorder.recorded == 1
    path = tmp_path / "trace.jsonl"
    path.write_text(sink.getvalue())
    retained = read_timings(path)
    assert len(retained) == 1 and retained[0].complete is False
    assert timing_summary(retained).incomplete_records == 1
    assert sum(exclusive_buckets(retained[0]).values()) == retained[0].total_ns


def test_profiled_cpu_probability_preserves_causal_values_and_original_output() -> None:
    """
    Compare optional feature-stage instrumentation with the existing exact inference contract.

    Returns:
        None: Future buffered positions remain excluded and profiling does not change the frozen probability.
    """
    model, _ = load_model(None, device="cpu")
    path = analytic_round()
    expected = predict_probability(model, path, 20)
    sink = io.StringIO()
    with recording_scope(LatencyRecorder(sink, perf_counter_ns)):
        with processing_frame() as trace:
            measured = predict_probability(model, path, 20)
            assert trace is not None and trace.device == "cpu"
            assert len(trace.values) == model.specification.dimensions
    assert measured == expected
    payload = json.loads(sink.getvalue())
    assert payload["frame"] == 20
    assert all(span["bucket"] == "cpu" for span in payload["spans"])


def test_stored_pipeline_uses_real_decoder_and_generates_both_views(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Exercise the complete source-bound local pipeline and saved-only CLI on an independently known motion path.

    Args:
        tmp_path (Path): Owned local measurement and rendering outputs.
        capsys (pytest.CaptureFixture[str]): Structured bounded CLI replies.

    Returns:
        None: Model preload is excluded, every exclusive bucket sums to total and both views bind the same exact raw records.
    """
    output = tmp_path / "study"
    report = run_latency(
        (analytic_round(),),
        output,
        model_path=None,
        devices=("cpu",),
        frames=30,
        clock=perf_counter_ns,
        recorded_at="2026-11-30T00:00:00+00:00",
        source_revision="a" * 40,
    )
    trace = output / "data/frame-latency.jsonl"
    timings = read_timings(trace)
    assert len(timings) == 30 and all(item.mode == "stored-sse-replay" for item in timings)
    decision = tuple(item for item in timings if item.values)
    assert len(decision) == 28 and all(item.complete for item in timings)
    assert all(sum(exclusive_buckets(item).values()) == item.total_ns for item in timings)
    assert all(any("Decode and validate" in span.stage for span in item.spans) for item in decision)
    assert report.metadata.preload_ms_excluded_from_frame_latency
    assert read_latency_report(output / "data/latency-report.json") == report
    wire = report.to_wire()
    before = deepcopy(wire)
    assert LatencyReport.from_wire(wire) == report and wire == before
    with pytest.raises(ValueError, match="version-one"):
        LatencyReport.from_wire(wire | {"version": 2})
    device = report.summary.devices[0]
    with pytest.raises(ValueError, match="wall accounting"):
        evolve(device, exclusive_bucket_mean_ms=device.exclusive_bucket_mean_ms | {"cpu": -1.0})
    artifacts = render_latency(trace, tmp_path / "figures")
    assert set(artifacts) == {"frame-timeline.png", "latency-distribution.png"}
    receipt = json.loads((tmp_path / "figures/latency-plot-receipt.json").read_bytes())
    assert receipt["same_rows_in_both_views"] and receipt["inference_during_render"] is False
    assert main(["latency-study", "frames", "--trace", str(trace), "--limit", "1"]) == 0
    assert len(json.loads(capsys.readouterr().out)["frames"]) == 1
    assert main(["latency-study", "results", "--trace", str(trace)]) == 0
    assert json.loads(capsys.readouterr().out)["decision_frames"] == 28
    trace.write_bytes(trace.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest differs"):
        read_latency_report(output / "data/latency-report.json")
