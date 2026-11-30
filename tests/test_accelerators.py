"""
Verify portable neural execution, backend refusal and real accelerator behavior when explicitly selected.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from attrs import evolve
from bouncemarket import env
from bouncemarket.cli import main
from bouncemarket.learning import devices
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.benchmark import benchmark_neural
from bouncemarket.learning.contact import TensorContactCorrection
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.online import OnlineLearner
from bouncemarket.learning.training import train_model
from bouncemarket.physics.calibration.contact_windows import ContactHypothesis, ContactWindow
from bouncemarket.physics.server.contact import ContactCorrection, ContactWeights, DenseContactLayer
from bouncemarket.physics.server.records import ServerState
from bouncemarket.studies import synthetic
from bouncemarket.studies.hybrid.fitting import _fit_network
from bouncemarket.studies.hybrid.records import HybridSettings
from bouncemarket.studies.necessity.fitting import _neural
from bouncemarket.studies.necessity.records import ContactExample, NecessitySettings
from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory

from tests.support import analytic_round


def test_completed_frame_latency_on_required_backend(backend: str, tmp_path: Path) -> None:
    """
    Verify real accelerator event, transfer and completion timing against CPU probability parity.

    Args:
        backend (str): Required available runtime backend.
        tmp_path (Path): Exclusive synthetic measurement destination.

    Returns:
        None: Real device measurements retain completed phases, preloaded weights and exact wall accounting.
    """
    from time import perf_counter_ns

    from bouncemarket.latency import exclusive_buckets
    from bouncemarket.studies.latency import read_timings, run_latency

    devices = ("cpu",) if backend == "cpu" else ("cpu", backend)
    run_latency(
        (analytic_round(),),
        tmp_path / "study",
        model_path=None,
        devices=devices,
        frames=8,
        clock=perf_counter_ns,
        recorded_at="2026-11-30T00:00:00+00:00",
        source_revision="a" * 40,
    )
    timings = read_timings(tmp_path / "study/data/frame-latency.jsonl")
    selected = tuple(item for item in timings if item.device == backend and item.values)
    assert len(selected) == 6
    assert all(sum(exclusive_buckets(item).values()) == item.total_ns for item in selected)
    if backend != "cpu":
        assert all(sum(span.device_ms is not None for span in item.spans) == 3 for item in selected)
        assert all(exclusive_buckets(item)["transfer"] > 0 and exclusive_buckets(item)["gpu"] > 0 for item in selected)


def test_temporal_convolution_fits_on_required_backend(backend: str, tmp_path: Path) -> None:
    """
    Exercise real temporal convolutions, optimizer steps and portable predictions on the explicitly required accelerator.

    Args:
        backend (str): CPU or the exact required Metal/CUDA backend from the existing hardware fixture.
        tmp_path (Path): Exclusive synthetic fitting and portable model destination.

    Returns:
        None: Actual fit placement is retained and loaded CPU probabilities agree with resident-device inference.
    """
    from bouncemarket.studies.stochastic.inputs import cutoffs, input_matrix
    from bouncemarket.studies.stochastic.temporal import fit_temporal, load_temporal, temporal_probabilities

    rounds = tuple(analytic_round(f"temporal-device-{index}", x=20 + index * 40) for index in range(4))
    path = tmp_path / "temporal.json"
    artifact = fit_temporal(rounds, path, seed=7, epochs=2, history_frames=16, device=backend)
    assert artifact.training_device == backend and artifact.training_dtype == "torch.float32"
    model, _ = load_temporal(path)
    features = input_matrix("temporal", rounds, cutoffs(rounds, (0.5,)), 16)
    portable = temporal_probabilities(model, features)
    with torch.inference_mode():
        resident = torch.sigmoid(model.to(backend).forward(torch.tensor(features, device=backend, dtype=torch.float32)))
    devices.synchronize(torch.device(backend))
    np.testing.assert_allclose(portable, resident.cpu().numpy(), rtol=1e-5, atol=2e-6)


def test_isolated_live_trainer_on_required_backend(backend: str, tmp_path: Path) -> None:
    """
    Complete a real one-shot settled-round fit on the explicitly required device while CPU inference remains available.

    Args:
        backend (str): CPU or the actual required Metal/CUDA backend from the existing hardware suite.
        tmp_path (Path): Exclusive synthetic cohort, worker and portable candidate destinations.

    Returns:
        None: The child reports the actual requested backend, independent validation and portable CPU weights.
    """
    data = tmp_path / "data"
    data.mkdir()
    rounds = tuple(analytic_round(f"online-{index}", x=x) for index, x in enumerate((20, 30, 40, 140, 150, 160)))
    for index, item in enumerate(rounds):
        save_trajectory(item, data / f"round-{index}.json")
    original = tmp_path / "original.json"
    stored = tuple(load_trajectory(data / f"round-{index}.json") for index in range(len(rounds)))
    train_model(stored, original, epochs=2, validation_ids=("online-1", "online-4"))
    with OnlineLearner(original, (data,), tmp_path / "learning", device=backend, epochs=2, every=1) as learner:
        learner.observe_settlement(analytic_round("fresh-settled", x=70))
        assert learner._process is not None
        incumbent, _ = load_model(original, device="cpu")
        assert 0 <= predict_probability(incumbent, rounds[0], 10) <= 1
        assert learner._process.wait(timeout=60) == 0
        learner.poll()
        assert learner.completed_fits == 1
        report = json.loads((tmp_path / "learning/result-0001.json").read_text())
        assert report["training_device"] == backend and report["validation_rounds"] == 2
        candidate, _ = load_model(tmp_path / "learning/candidate-0001.json", device="cpu")
        assert all(parameter.device.type == "cpu" for parameter in candidate.parameters())


if TYPE_CHECKING:
    from numpy.typing import NDArray


@pytest.fixture(params=tuple(dict.fromkeys(("cpu", env.get("BOUNCEMARKET_TEST_DEVICE", "cpu")))))
def backend(request: pytest.FixtureRequest) -> str:
    """
    Exercise CPU plus an explicitly required GPU, refusing a missing requested accelerator.

    Args:
        request (pytest.FixtureRequest): CPU or BOUNCEMARKET_TEST_DEVICE selected by the hardware test caller.

    Returns:
        str: Available backend name; GPU CI never silently skips or falls back.
    """
    name = str(request.param)
    assert devices.resolve_device(name).type == name
    return name


def test_device_selection_and_synchronization(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve explicit failure, auto precedence and completed-work timing contracts without a physical GPU.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped availability probes and synchronization recorders.

    Returns:
        None: Missing requested GPUs fail, automatic selection is ordered and both GPU barriers execute.
    """
    monkeypatch.delitem(env, "PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert devices.resolve_device("auto").type == "cpu"
    for name in ("mps", "cuda", "unknown"):
        with pytest.raises(ValueError):
            devices.resolve_device(name)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert devices.resolve_device("auto").type == "mps"
    assert devices.contact_dtype(devices.resolve_device("mps")) == torch.float32
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert devices.resolve_device("auto").type == "cuda"
    assert devices.contact_dtype(devices.resolve_device("cuda")) == torch.float64
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(device.type))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append("mps"))
    for name in ("cpu", "mps", "cuda"):
        devices.synchronize(torch.device(name))
    assert calls == ["mps", "cuda"]
    monkeypatch.setitem(env, "BOUNCEMARKET_DEVICE", "mps")
    assert devices.execution_metadata()["contact_fit_dtype"] == "torch.float32"


@pytest.mark.parametrize("requested", ("mps", "auto"))
def test_metal_selection_refuses_optional_cpu_fallback(requested: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Prevent a nominal Metal run from silently executing unsupported operations on CPU.

    Args:
        requested (str): Explicit Metal selection or automatic selection without CUDA.
        monkeypatch (pytest.MonkeyPatch): Scoped physical-device probes and central fallback configuration.

    Returns:
        None: Metal rejects enabled CPU fallback while explicit CPU and CUDA retain their independent contracts.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setitem(env, "PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(ValueError, match="CPU fallback"):
        devices.resolve_device(requested)
    assert devices.resolve_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert devices.resolve_device("cuda").type == "cuda"
    monkeypatch.setitem(env, "PYTORCH_ENABLE_MPS_FALLBACK", "0")
    assert devices.resolve_device("mps").type == "mps"


@pytest.mark.parametrize("kind", ("shared", "pin-wall", "constant"))
def test_batched_contact_matches_independent_scalar_law(backend: str, kind: str) -> None:
    """
    Compare multiple layers and material routes against the existing portable scalar implementation.

    Args:
        backend (str): Real available execution backend.
        kind (str): Shared, material-specific or scalar contact control.

    Returns:
        None: Signed tangents, clipping limits, material routing and passive output agree within float32 rounding.
    """
    first = ContactWeights(
        ((0.12, -0.2), (0.3, 0.1)), (0.1, 0.2), (0.4, -0.1), 0.05, (DenseContactLayer(((0.3, -0.2), (0.4, 0.1)), (0.02, -0.1)),)
    )
    second = evolve(first, output_bias=-0.4)
    if kind == "constant":
        correction = ContactCorrection("constant", offset=0.07)
    elif kind == "pin-wall":
        correction = ContactCorrection("pin-wall", (first, second))
    else:
        correction = ContactCorrection("shared", (first,))
    model = TensorContactCorrection(correction).to(backend)
    speeds = torch.tensor([[-10, -1000], [0, 0], [100, -80], [400, 100], [1200, 900]], device=backend, dtype=torch.float32)
    wall = torch.tensor([False, True, False, True, False], device=backend)
    with torch.inference_mode():
        actual = model.forward(speeds, wall).cpu().tolist()
    expected = [
        correction.coefficient(a, b, "wall" if route else "pin", 0.85)
        for (a, b), route in zip(speeds.cpu().tolist(), wall.cpu().tolist(), strict=True)
    ]
    assert actual == pytest.approx(expected, abs=2e-7)
    if kind == "pin-wall":
        with pytest.raises(ValueError, match="mask"):
            model.forward(speeds)
    with pytest.raises(ValueError, match="two local speeds"):
        model.forward(speeds[:, :1])


def test_backend_training_portable_loading_and_prefix_prediction(backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Fit and evaluate on the selected device, retain portable JSON and reload exactly the same weights on CPU.

    Args:
        backend (str): Real required neural backend.
        tmp_path (Path): Isolated portable model destination.
        monkeypatch (pytest.MonkeyPatch): Scoped central backend input.

    Returns:
        None: Training, held-out evaluation, storage portability and scalar prediction execute on the selected device.
    """
    monkeypatch.setitem(env, "BOUNCEMARKET_DEVICE", backend)
    rounds = tuple(analytic_round(f"device-{index}", x=30 + 20 * index) for index in range(8))
    path = tmp_path / "model.json"
    report = train_model(rounds, path, epochs=2)
    assert report["device"] == "cpu" and report["training_device"] == backend
    assert report["evaluation"] is not None
    before = path.read_bytes()
    accelerated, ids = load_model(path)
    cpu, cpu_ids = load_model(path, device="cpu")
    assert ids == cpu_ids and accelerated.output_bias.device.type == backend
    assert predict_probability(accelerated, rounds[0], 10) == pytest.approx(predict_probability(cpu, rounds[0], 10), abs=2e-5)
    assert path.read_bytes() == before
    assert json.loads(before)["training_dtype"] == "torch.float32"


def test_contact_training_uses_selected_precision(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exercise actual necessity and latent native-window optimizers, including Metal's float32 conversion.

    Args:
        backend (str): Required available tensor backend.
        monkeypatch (pytest.MonkeyPatch): Scoped central backend input.

    Returns:
        None: Both fitting paths return finite portable weights after genuine optimizer updates.
    """
    monkeypatch.setitem(env, "BOUNCEMARKET_DEVICE", backend)
    examples = tuple(ContactExample(f"drop-{index // 4}", index, "pin", "pin:0", 100 + index, -40, 0.8) for index in range(16))
    shallow = _neural(examples, NecessitySettings(epochs=2), split=False)
    assert shallow.weights and all(0 <= shallow.coefficient(item.incoming, item.tangent, "pin", 0.85) <= 1 for item in examples)
    hypothesis = ContactHypothesis(ServerState(10, 10, -100, 40), 1, 0, 100, 40, (0.0, 0.0), (1.0, 1.0), 0.8, 0.75, 0.85, 0.0)
    windows = tuple(
        ContactWindow(f"drop-{index}", 5, "wall:left", "wall", (0.8, 0.8), 0.01, (hypothesis,), 1, "Synthetic fit fixture")
        for index in range(4)
    )
    deep = _fit_network(windows, (4, 2), 7, HybridSettings(epochs=2))
    assert deep.weights[0].hidden_layers == (4, 2)
    assert 0.7 <= deep.coefficient(100, 40, "wall", 0.85) <= 1


def test_synthetic_study_evaluation_follows_training_device(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Prevent the standalone study from feeding CPU evaluation tensors to an accelerator-trained classifier.

    Args:
        backend (str): Required available neural backend.
        monkeypatch (pytest.MonkeyPatch): Scoped deterministic data generator and central device input.

    Returns:
        None: Actual training and evaluation finish on the selected backend with separate generator seeds.
    """
    seeds: list[int] = []

    def paths(samples: int, seed: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """
        Supply cheap independent numeric unit fixtures without replacing the study's tensor operations.

        Args:
            samples (int): Requested independent row count.
            seed (int): Explicit data generation seed.

        Returns:
            tuple[NDArray[np.float32], NDArray[np.float32]]: Finite feature rows and matching binary targets.
        """
        seeds.append(seed)
        features = np.random.default_rng(seed).normal(size=(samples, 4)).astype(np.float32)
        return features, (features[:, 0] > 0).astype(np.float32)

    monkeypatch.setitem(env, "BOUNCEMARKET_DEVICE", backend)
    monkeypatch.setattr(synthetic, "synthetic_paths", paths)
    result = synthetic.run_study(synthetic.StudyConfig(train_samples=32, test_samples=32, epochs=2))
    assert result.device == backend and seeds == [7, 8]
    assert 0 <= result.brier_score <= 1 and 0 <= result.accuracy <= 1


def test_benchmark_boundaries_and_cli_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Keep benchmark repetitions bounded, retain transfer scope and restore CLI overrides for embedded callers.

    Args:
        tmp_path (Path): New report destination.
        monkeypatch (pytest.MonkeyPatch): Scoped original central configuration.
        capsys (pytest.CaptureFixture[str]): Machine-readable CLI output.

    Returns:
        None: Invalid work is rejected and completed JSON timing cells preserve the caller's device configuration.
    """
    ticks = itertools.count()
    report = benchmark_neural(
        ("cpu",),
        (1, 8),
        clock=lambda: next(ticks) * 0.001,
        recorded_utc="2026-11-28T00:00:00+00:00",
        iterations=5,
        warmup=1,
        trajectory=analytic_round(),
    )
    assert len(report.timings) == 5
    assert all(item.p95_ms == pytest.approx(1.0) for item in report.timings)
    for batches in ((), (0,), (True,), (1, 1), (65537,)):
        with pytest.raises(ValueError, match="bounded"):
            benchmark_neural(("cpu",), batches, clock=lambda: 0.0, recorded_utc="2026-11-28T00:00:00+00:00", iterations=5, warmup=1)
    monkeypatch.setitem(env, "BOUNCEMARKET_DEVICE", "unavailable-original")
    path = tmp_path / "timing.json"
    assert (
        main(
            [
                "--device",
                "cpu",
                "benchmark-neural",
                "--devices",
                "cpu",
                "--batches",
                "1",
                "--iterations",
                "5",
                "--warmup",
                "1",
                "--output",
                str(path),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["timings"]) == 2 and json.loads(path.read_text()) == payload
    assert env["BOUNCEMARKET_DEVICE"] == "unavailable-original"
