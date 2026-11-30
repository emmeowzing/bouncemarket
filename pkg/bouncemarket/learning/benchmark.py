"""
Measure completed neural work separately from adaptive physical forecast latency.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import platform
from collections.abc import Callable
from functools import partial
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from attrs import frozen

from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.contact import TensorContactCorrection
from bouncemarket.learning.devices import resolve_device, synchronize
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.network import PathClassifier
from bouncemarket.studies.necessity.storage import read_report
from bouncemarket.trajectories.records import Trajectory
from bouncemarket.visualization.provenance import source_digests

__all__ = ["NeuralTiming", "NeuralBenchmark", "benchmark_neural"]

_LOGGER = logging.getLogger(__name__)


@frozen
class NeuralTiming:
    """
    Retain synchronized wall-clock measurements for one explicitly scoped workload.

    Attributes:
        model (str): Frozen workload identity.
        device (str): Executing tensor device.
        mode (str): Resident tensors, host round trip, or full causal-prefix prediction.
        batch (int): Independent rows per completed call.
        parameters (int): Actual model scalar count.
        first_ms (float): First measured call for this cell, after parity preparation; process startup is excluded.
        p50_ms (float): Median completed warmed call duration.
        p95_ms (float): Ninety-fifth percentile completed warmed duration.
        max_ms (float): Slowest observed warmed call.
        max_abs_cpu_difference (float): Largest point-output difference from the same frozen CPU weights.
    """

    model: str
    device: str
    mode: str
    batch: int
    parameters: int
    first_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float
    max_abs_cpu_difference: float


@frozen
class NeuralBenchmark:
    """
    Bind completed timings to explicit runtime, source weights and measurement scope.

    Attributes:
        measured_utc (str): Explicit UTC observation timestamp supplied by the command boundary.
        runtime (dict[str, str]): Python, PyTorch, architecture and thread configuration.
        weights_sha256 (dict[str, str]): Frozen input bytes, without host filesystem paths.
        runtime_sha256 (dict[str, str]): Package-relative bindings for the executed benchmark and inference implementation.
        iterations (int): Timed warmed repetitions for every cell.
        warmup (int): Untimed preparation repetitions after each first measured call.
        timings (tuple[NeuralTiming, ...]): Every requested model/device/mode/batch cell.
        scope (str): Explicit distinction between NN timing and physical uncertainty computation.
    """

    measured_utc: str
    runtime: dict[str, str]
    weights_sha256: dict[str, str]
    runtime_sha256: dict[str, str]
    iterations: int
    warmup: int
    timings: tuple[NeuralTiming, ...]
    scope: str = "Neural execution only; excludes adaptive physics, interval bounds and market/network latency"


def _forward(model: PathClassifier | TensorContactCorrection, rows: torch.Tensor) -> torch.Tensor:
    """
    Execute the workload's own output contract on resident tensor rows.

    Args:
        model (PathClassifier | TensorContactCorrection): Frozen point-inference model.
        rows (torch.Tensor): Float32 feature or local-speed rows on the model device.

    Returns:
        torch.Tensor: Binary probabilities or restitution, with material routes exercised alternately.
    """
    if isinstance(model, PathClassifier):
        return torch.sigmoid(model.forward(rows))
    wall = torch.arange(len(rows), device=rows.device) % 2 == 1
    return model.forward(rows, wall)


def _measure(
    action: Callable[[], object], device: torch.device, clock: Callable[[], float], iterations: int, warmup: int
) -> tuple[float, float, float, float]:
    """
    Time completed work with explicit first-measured and warmed measurements.

    Args:
        action (Callable[[], object]): One bounded inference call with declared transfer scope.
        device (torch.device): Executing backend, synchronized before and after each sample.
        clock (Callable[[], float]): Caller-owned monotonic wall clock.
        iterations (int): Timed warmed sample count.
        warmup (int): Untimed initialization calls following the first measurement.

    Returns:
        tuple[float, float, float, float]: First measured, warmed median, p95 and maximum milliseconds.
    """
    durations = []
    for index in range(1 + warmup + iterations):
        synchronize(device)
        before = clock()
        action()
        synchronize(device)
        elapsed = max(0.0, clock() - before) * 1000
        if index == 0 or index > warmup:
            durations.append(elapsed)
    first, *warmed = durations
    return first, float(np.median(warmed)), float(np.percentile(warmed, 95)), max(warmed)


def _host_forward(model: PathClassifier | TensorContactCorrection, rows: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Include host-to-device inputs and device-to-host completed outputs.

    Args:
        model (PathClassifier | TensorContactCorrection): Device-resident frozen model.
        rows (torch.Tensor): Host float32 input rows.
        device (torch.device): Available target device.

    Returns:
        torch.Tensor: Completed CPU results with every transfer included.
    """
    return _forward(model, rows.to(device)).cpu()


def benchmark_neural(
    devices: tuple[str, ...],
    batches: tuple[int, ...],
    *,
    clock: Callable[[], float],
    recorded_utc: str,
    iterations: int = 100,
    warmup: int = 20,
    model_path: Path | None = None,
    necessity_report: Path | None = None,
    trajectory: Trajectory | None = None,
) -> NeuralBenchmark:
    """
    Compare identical frozen networks on available devices without fitting or replaying physical branches.

    Args:
        devices (tuple[str, ...]): Explicit backends; any unavailable request fails instead of falling back.
        batches (tuple[int, ...]): One through sixteen bounded positive row counts.
        clock (Callable[[], float]): Explicit monotonic measurement clock.
        recorded_utc (str): Actual UTC start timestamp supplied at orchestration, never read inside the benchmark.
        iterations (int): Five through ten thousand timed warmed calls per cell.
        warmup (int): One through one thousand untimed calls per cell.
        model_path (Path | None): Portable classifier JSON, or None for the packaged default.
        necessity_report (Path | None): Optional retained report supplying the chart's actual frozen contact laws.
        trajectory (Trajectory | None): Optional stored prefix for end-to-end feature extraction plus classifier inference.

    Returns:
        NeuralBenchmark: Completed measurements and portable input/runtime provenance.

    Raises:
        ValueError: If workload bounds, device availability, input contracts or CPU parity fail.
    """
    if (
        not 1 <= len(devices) <= 3
        or len(set(devices)) != len(devices)
        or not 1 <= len(batches) <= 16
        or len(set(batches)) != len(batches)
        or any(type(batch) is not int or not 1 <= batch <= 65536 for batch in batches)
        or not 5 <= iterations <= 10000
        or not 1 <= warmup <= 1000
    ):
        raise ValueError("Use unique bounded device/batch lists, 5..10000 iterations and 1..1000 warmup calls")
    execution = tuple(resolve_device(name) for name in devices)
    classifier, _ = load_model(model_path, device="cpu")
    models: list[tuple[str, PathClassifier | TensorContactCorrection, int]] = [
        ("classifier", classifier, classifier.specification.dimensions)
    ]
    weights = {
        "classifier": hashlib.sha256(
            model_path.read_bytes() if model_path is not None else files("bouncemarket").joinpath("assets/default-model.json").read_bytes()
        ).hexdigest()
    }
    if trajectory is not None:
        weights["trajectory-motion"] = motion_fingerprint(trajectory)
    if necessity_report is not None:
        report = read_report(necessity_report)
        weights["necessity-report"] = hashlib.sha256(necessity_report.read_bytes()).hexdigest()
        models.extend(
            (method.key, TensorContactCorrection(method.correction), 2)
            for method in report.fit.methods
            if method.available and method.correction is not None
        )
    timings = []
    with torch.inference_mode():
        for key, original, dimensions in models:
            for device in execution:
                model = copy.deepcopy(original).to(device).eval()
                parameters = (
                    model.correction.parameter_count
                    if isinstance(model, TensorContactCorrection)
                    else sum(p.numel() for p in model.parameters())
                )
                for batch in batches:
                    # Use deterministic nonconstant inputs, including signed tangent speeds and clipping extremes.
                    rows = torch.linspace(-1, 5, batch * dimensions, dtype=torch.float32).reshape(batch, dimensions)
                    if isinstance(model, TensorContactCorrection):
                        rows = rows * 200
                    resident = rows.to(device)
                    reference = _forward(original, rows)
                    actual = _forward(model, resident).cpu()
                    if not torch.allclose(actual, reference, atol=1e-5, rtol=1e-5):
                        raise ValueError(f"Neural CPU parity failed for {key} on {device.type}")
                    difference = float(torch.max(torch.abs(actual - reference)).item())
                    for mode in ("resident", "host-round-trip"):
                        action = partial(_forward, model, resident) if mode == "resident" else partial(_host_forward, model, rows, device)
                        values = _measure(action, device, clock, iterations, warmup)
                        timings.append(NeuralTiming(key, device.type, mode, batch, parameters, *values, difference))
                        _LOGGER.info("Measured %s on %s: %s batch=%d p95=%.4f ms", key, device.type, mode, batch, values[2])
                if trajectory is not None and isinstance(model, PathClassifier):
                    frame = min(len(trajectory.samples) - 1, max(2, int(trajectory.fps)))

                    prefix_action = partial(predict_probability, model, trajectory, frame)
                    difference = abs(prefix_action() - predict_probability(classifier, trajectory, frame))
                    if difference > 2e-5:
                        raise ValueError("Causal-prefix GPU probability differs from its CPU reference")
                    values = _measure(prefix_action, device, clock, iterations, warmup)
                    timings.append(NeuralTiming(key, device.type, "causal-prefix", 1, parameters, *values, difference))
                if device.type == "cpu" and isinstance(model, TensorContactCorrection):
                    scalar_action = partial(model.correction.coefficient, 200.0, 80.0, "pin", 0.85)
                    values = _measure(scalar_action, device, clock, iterations, warmup)
                    timings.append(NeuralTiming(key, "cpu", "native-scalar-contact", 1, parameters, *values, 0.0))
    return NeuralBenchmark(
        recorded_utc,
        {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "architecture": platform.machine(),
            "torch_threads": str(torch.get_num_threads()),
            "cuda_runtime": str(torch.version.cuda),
        },
        weights,
        source_digests(
            tuple(
                f"learning/{name}.py"
                for name in ("benchmark", "devices", "contact", "network", "kernels", "artifacts", "inference", "features")
            )
            + ("physics/server/contact.py", "trajectories/kinematics.py", "visualization/provenance.py")
        ),
        iterations,
        warmup,
        tuple(timings),
    )
