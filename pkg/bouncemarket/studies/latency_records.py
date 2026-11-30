"""
Define composed immutable contracts for per-device latency summaries and their source-bound measurement metadata.
"""

from __future__ import annotations

import math
from typing import Self

import cattrs
from attrs import fields, frozen

from bouncemarket.game.models import MarketPrices
from bouncemarket.latency import Bucket
from bouncemarket.trajectories.serialization import record_converter

__all__ = [
    "LatencyQuantiles",
    "LatencyDistribution",
    "DeviceLatency",
    "LatencySummary",
    "LatencyRuntime",
    "LatencyMetadata",
    "LatencyReport",
]


@frozen
class LatencyQuantiles:
    """
    Retain a median and tail duration for an explicitly selected measured population.

    Attributes:
        p50 (float): Median milliseconds.
        p95 (float): Ninety-fifth percentile milliseconds.
    """

    p50: float
    p95: float

    def __attrs_post_init__(self) -> None:
        """
        Reject nonfinite, negative or reversed duration quantiles.

        Returns:
            None: Validates this immutable duration pair.

        Raises:
            ValueError: If the quantiles are outside their ordered finite domain.
        """
        if not all(math.isfinite(value) for value in (self.p50, self.p95)) or not 0 <= self.p50 <= self.p95:
            raise ValueError("Latency quantiles require finite ordered nonnegative milliseconds")


@frozen
class LatencyDistribution:
    """
    Summarize absolute milliseconds without claiming independent statistical sampling or hardware utilization.

    Attributes:
        min (float): Smallest observed duration.
        p50 (float): Median observed duration.
        p95 (float): Ninety-fifth percentile duration.
        p99 (float): Ninety-ninth percentile duration.
        max (float): Largest observed duration.
        mean (float): Arithmetic mean across the same measured frames.
    """

    min: float
    p50: float
    p95: float
    p99: float
    max: float
    mean: float

    def __attrs_post_init__(self) -> None:
        """
        Validate finite duration ordering without inventing missing support.

        Returns:
            None: Requires complete internally consistent descriptive statistics.

        Raises:
            ValueError: If an observed duration is nonfinite, negative or inconsistent.
        """
        values = (self.min, self.p50, self.p95, self.p99, self.max, self.mean)
        if (
            not all(math.isfinite(value) for value in values)
            or not 0 <= self.min <= self.p50 <= self.p95 <= self.p99 <= self.max
            or not self.min <= self.mean <= self.max
        ):
            raise ValueError("Latency distributions require finite ordered nonnegative durations")


@frozen
class DeviceLatency:
    """
    Own one backend's complete-frame descriptive statistics and exclusive bucket accounting.

    Attributes:
        device (str): Actual CPU, Metal or CUDA backend.
        frames (int): Number of completed decision frames.
        first_decision_ms_after_preload (float): First inference-containing frame after resident model preload.
        steady_excluded_initial_decisions (int): Explicit leading decisions omitted only from the steady summary.
        steady_frames (int): Support remaining for steady statistics.
        steady_end_to_end_ms (LatencyQuantiles | None): Steady median/p95, unavailable without remaining frames.
        end_to_end_ms (LatencyDistribution): Full observed distribution including the first inference.
        exclusive_bucket_mean_ms (dict[Bucket, float]): Mean wall contribution by the five declared responsibilities.
        device_event_ms (dict[str, LatencyQuantiles]): Separate completed event intervals by actual measured stage.
    """

    device: str
    frames: int
    first_decision_ms_after_preload: float
    steady_excluded_initial_decisions: int
    steady_frames: int
    steady_end_to_end_ms: LatencyQuantiles | None
    end_to_end_ms: LatencyDistribution
    exclusive_bucket_mean_ms: dict[Bucket, float]
    device_event_ms: dict[str, LatencyQuantiles]

    def __attrs_post_init__(self) -> None:
        """
        Require supported backend ownership and conservation of measured wall time.

        Returns:
            None: Verifies counts, first-call support and exact mean bucket partition within floating-point tolerance.

        Raises:
            ValueError: If ownership, support or exclusive accounting is inconsistent.
        """
        buckets = self.exclusive_bucket_mean_ms
        if (
            self.device not in {"cpu", "mps", "cuda"}
            or self.frames < 1
            or not math.isfinite(self.first_decision_ms_after_preload)
            or self.first_decision_ms_after_preload < 0
            or not 0 <= self.steady_excluded_initial_decisions <= self.frames
            or self.steady_frames != self.frames - self.steady_excluded_initial_decisions
            or (self.steady_end_to_end_ms is None) != (self.steady_frames == 0)
            or set(buckets) != {"cpu", "gpu", "transfer", "wait", "overhead"}
            or any(not math.isfinite(value) or value < 0 for value in buckets.values())
            or not math.isclose(sum(buckets.values()), self.end_to_end_ms.mean, rel_tol=1e-10, abs_tol=1e-9)
        ):
            raise ValueError("Device latency support or exclusive wall accounting is inconsistent")


@frozen
class LatencySummary:
    """
    Keep complete decision counts, incomplete evidence and descriptive measurement scope together.

    Attributes:
        records (int): Every retained public-event timing record.
        decision_frames (int): Completed records containing causal model inputs.
        incomplete_records (int): Records whose decoder context did not finish normally.
        devices (tuple[DeviceLatency, ...]): Distinct measured backend summaries.
        scope (str): Explicit receipt, completion, instrumentation and uncertainty boundaries.
    """

    records: int
    decision_frames: int
    incomplete_records: int
    devices: tuple[DeviceLatency, ...]
    scope: str

    def __attrs_post_init__(self) -> None:
        """
        Preserve complete counts across backend composition.

        Returns:
            None: Validates bounded retained support and distinct backend ownership.

        Raises:
            ValueError: If composed support or ownership differs from the original timing inventory.
        """
        if (
            not 0 <= self.decision_frames <= self.records <= 100000
            or not 0 <= self.incomplete_records <= self.records
            or sum(item.frames for item in self.devices) != self.decision_frames
            or len({item.device for item in self.devices}) != len(self.devices)
        ):
            raise ValueError("Latency summary does not conserve its retained timing inventory")


@frozen
class LatencyRuntime:
    """
    Describe the actual process used for the completed local timing experiment.

    Attributes:
        python (str): Interpreter version.
        torch (str): Installed PyTorch version.
        architecture (str): Local machine architecture.
        threads (int): Actual PyTorch CPU thread count.
    """

    python: str
    torch: str
    architecture: str
    threads: int


@frozen
class LatencyMetadata:
    """
    Bind timing evidence to frozen weights, source inputs, preload boundaries and the declared replay workload.

    Attributes:
        version (int): Retained report format, one.
        source_revision (str): Exact committed experiment implementation.
        recorded_at (str): Actual UTC measurement start supplied by orchestration.
        runtime (LatencyRuntime): Actual local process and thread configuration.
        source_sha256 (dict[str, str]): Package-relative executed source bindings.
        model_sha256 (str): Exact portable frozen weights used by every backend.
        input_motion_sha256 (tuple[str, ...]): Retained observed parent motion bindings.
        buffer_frames (int): Declared trailing public position buffer.
        frames_per_device (int): Same ordered admitted frame budget on each backend.
        raw_sha256 (str): Exact retained per-frame JSONL bytes.
        first_call_included (bool): Whether the first measured inference remains in the full distributions.
        preload_ms_excluded_from_frame_latency (dict[str, float]): Completed read/parse/placement durations before frame admission.
        warmup (int): Untimed warmup calls, zero in the retained protocol.
        synthetic_quotes (MarketPrices): Explicit stored-replay costs, separate from live quotes.
        orders (int): Actual order count, zero for this offline operation.
    """

    version: int
    source_revision: str
    recorded_at: str
    runtime: LatencyRuntime
    source_sha256: dict[str, str]
    model_sha256: str
    input_motion_sha256: tuple[str, ...]
    buffer_frames: int
    frames_per_device: int
    raw_sha256: str
    first_call_included: bool
    preload_ms_excluded_from_frame_latency: dict[str, float]
    warmup: int
    synthetic_quotes: MarketPrices
    orders: int


@frozen
class LatencyReport:
    """
    Compose source/workload metadata and measured descriptive results while preserving the existing flat JSON wire contract.

    Attributes:
        metadata (LatencyMetadata): Source, model and runtime ownership.
        summary (LatencySummary): Complete observed frame statistics and measurement scope.
    """

    metadata: LatencyMetadata
    summary: LatencySummary

    def to_wire(self) -> dict[str, object]:
        """
        Project named internal contracts only at the JSON serialization boundary.

        Returns:
            dict[str, object]: Existing version-one flat report shape without changing measured values or ownership.
        """
        metadata: dict[str, object] = cattrs.unstructure(self.metadata)
        summary: dict[str, object] = cattrs.unstructure(self.summary)
        return metadata | summary

    @classmethod
    def from_wire(cls, payload: dict[str, object]) -> Self:
        """
        Strictly read the original version-one flat format into composed named contracts.

        Args:
            payload (dict[str, object]): Existing JSON report mapping, including original source metadata.

        Returns:
            Self: Fresh structured ownership without changing caller data.

        Raises:
            ValueError: If required fields are absent, unexpected or from another format.
        """
        metadata = {item.name for item in fields(LatencyMetadata)}
        summary = {item.name for item in fields(LatencySummary)}
        if set(payload) != metadata | summary or payload["version"] != 1:
            raise ValueError("Use the complete supported version-one latency report contract")
        converter = record_converter()
        return cls(
            converter.structure({name: payload[name] for name in metadata}, LatencyMetadata),
            converter.structure({name: payload[name] for name in summary}, LatencySummary),
        )
