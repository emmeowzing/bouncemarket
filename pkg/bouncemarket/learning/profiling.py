"""
Measure completed per-frame accelerator phases while keeping host wall intervals and device events separate.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from bouncemarket.latency import Bucket, FrameTrace
from bouncemarket.learning.devices import synchronize
from bouncemarket.learning.features import prefix_features
from bouncemarket.learning.kernels import right_probability
from bouncemarket.learning.network import PathClassifier
from bouncemarket.trajectories.records import Trajectory

__all__ = ["profiled_probability"]


def _completed[ResultT](trace: FrameTrace, name: str, bucket: Bucket, device: torch.device, action: Callable[[], ResultT]) -> ResultT:
    """
    Measure one stream interval and finish its queued work before returning a timed phase.

    Args:
        trace (FrameTrace): Caller-owned active per-frame instrumentation.
        name (str): Fixed stage label.
        bucket (Bucket): GPU or transfer wall responsibility.
        device (torch.device): Explicit available Metal or CUDA backend.
        action (Callable[[], ResultT]): One causal operation whose output ownership passes to the caller.

    Returns:
        ResultT: Completed operation result, with synchronized wall and separate stream-event evidence attached to the trace.
    """
    if device.type == "mps":
        start, end = torch.mps.Event(enable_timing=True), torch.mps.Event(enable_timing=True)
        with trace.stage(name, bucket):
            start.record()
            result = action()
            end.record()
            end.synchronize()
        trace.device_interval(start.elapsed_time(end))
    else:
        first, last = torch.Event(device=device, enable_timing=True), torch.Event(device=device, enable_timing=True)
        with trace.stage(name, bucket):
            first.record()
            result = action()
            last.record()
            last.synchronize()
        trace.device_interval(first.elapsed_time(last))
    return result


def profiled_probability(model: PathClassifier, trajectory: Trajectory, frame: int, trace: FrameTrace) -> float:
    """
    Follow the ordinary feature/model contract with explicit completed transfer and execution boundaries.

    Args:
        model (PathClassifier): Frozen resident inference weights; profiling never changes model placement.
        trajectory (Trajectory): Current measured prefix, including optional later buffered positions excluded by frame.
        frame (int): Causal observed cutoff.
        trace (FrameTrace): Runtime-owned frame trace whose total starts at public receipt.

    Returns:
        float: Same right-side probability as ordinary inference, with no fitting, order or network effects.
    """
    device = model.output_bias.device
    trace.device = device.type
    trace.frame = frame
    label = "Causal features: x, y" if model.specification.kind == "position" else "Causal features: x, y, observed vx, vy"
    if model.specification.kind == "acceleration":
        label += ", ax, ay"
    with trace.stage(label, "cpu"):
        values = prefix_features(trajectory, frame, model.specification)
        trace.values = tuple(float(value) for value in values)
    with trace.stage("Create host feature tensor", "cpu"):
        host = torch.tensor(values[None, :], dtype=torch.float32, device="cpu")
    with torch.inference_mode():
        if device.type == "cpu":
            with trace.stage("CPU neural forward and sigmoid", "cpu"):
                probability = right_probability(model.forward(host))
            with trace.stage("Extract completed scalar probability", "cpu"):
                return float(probability[0].item())

        # This explicit profiling mode serializes phases; ordinary execution retains its existing asynchronous behavior.
        with trace.stage("Drain prior GPU work", "wait"):
            synchronize(device)
        resident = _completed(trace, "Input transfer: CPU to GPU", "transfer", device, lambda: host.to(device))
        predicted = _completed(trace, "GPU neural forward and sigmoid", "gpu", device, lambda: right_probability(model.forward(resident)))
        output = _completed(trace, "Output transfer: GPU to CPU", "transfer", device, predicted.cpu)
        with trace.stage("Extract completed scalar probability", "cpu"):
            return float(output[0].item())
