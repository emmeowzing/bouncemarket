"""
Fit and retain a small causal temporal convolution without changing the deployed classifier contract.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
import torch
from attrs import frozen
from torch import nn

from bouncemarket.learning.devices import resolve_device, synchronize
from bouncemarket.learning.fingerprints import dataset_fingerprint
from bouncemarket.learning.limits import MAX_MODEL_BYTES
from bouncemarket.storage import publish_bytes
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bouncemarket.trajectories.records import Trajectory

__all__ = ["TensorRecord", "TemporalArtifact", "TemporalClassifier", "fit_temporal", "load_temporal", "temporal_probabilities"]

_LOGGER = logging.getLogger(__name__)


@frozen
class TensorRecord:
    """
    Retain one bounded non-executable parameter tensor in portable row-major order.

    Attributes:
        name (str): Exact parameter identity in the temporal model.
        shape (tuple[int, ...]): Positive dimensions, bound to the declared architecture.
        values (tuple[float, ...]): Flattened finite scalar values.
    """

    name: str
    shape: tuple[int, ...]
    values: tuple[float, ...]

    def __attrs_post_init__(self) -> None:
        """
        Bound storage before allocating a tensor from external JSON.

        Returns:
            None: Validates finite scalar count and shape.

        Raises:
            ValueError: If dimensions, scalar count or values are invalid.
        """
        if (
            not self.shape
            or any(type(value) is not int or not 1 <= value <= 100000 for value in self.shape)
            or math.prod(self.shape) != len(self.values)
            or len(self.values) > 100000
            or any(not math.isfinite(value) for value in self.values)
        ):
            raise ValueError("Temporal parameter tensors require bounded positive shapes and finite matching values")


@frozen
class TemporalArtifact:
    """
    Bind a study-only temporal classifier to its causal window, fitting cohort and actual device.

    Attributes:
        version (int): Supported artifact format, one.
        kind (str): Exact architecture tag causal-temporal-conv1d.
        history_frames (int): Trailing served-frame window.
        seed (int): Private CPU initialization seed.
        epochs (int): Fixed fitting budget.
        training_ids (tuple[str, ...]): Whole-drop fitting membership, excluded from held-out scores.
        input_sha256 (str): Complete fitting-motion fingerprint.
        training_device (str): Actual optimizer placement before portable export.
        training_dtype (str): Actual optimizer precision.
        torch_version (str): Executed PyTorch version.
        tensors (tuple[TensorRecord, ...]): Every learned scalar, without executable serialization.
    """

    version: int
    kind: str
    history_frames: int
    seed: int
    epochs: int
    training_ids: tuple[str, ...]
    input_sha256: str
    training_device: str
    training_dtype: str
    torch_version: str
    tensors: tuple[TensorRecord, ...]

    def __attrs_post_init__(self) -> None:
        """
        Reject unsupported architecture declarations and duplicated tensor identities.

        Returns:
            None: Validates portable architecture metadata.

        Raises:
            ValueError: If the version, architecture, window, seeds or tensor set is invalid.
        """
        if (
            self.version != 1
            or self.kind != "causal-temporal-conv1d"
            or not 3 <= self.history_frames <= 64
            or not 0 <= self.seed <= 2**32 - 2
            or not 1 <= self.epochs <= 1000
            or len({item.name for item in self.tensors}) != len(self.tensors)
            or sum(len(item.values) for item in self.tensors) != 1009
            or len(set(self.training_ids)) != len(self.training_ids)
        ):
            raise ValueError("Use a supported 1009-parameter temporal artifact and unique whole-drop fitting membership")


class TemporalClassifier(nn.Module):
    """
    Apply two causal convolutions, masked pooling over the full history window, and one probability logit head.
    """

    def __init__(self, seed: int, history_frames: int) -> None:
        """
        Initialize all weights from an owned CPU generator without changing global random state.

        Args:
            seed (int): Explicit private initialization seed.
            history_frames (int): Fixed three-through-64-frame observed window.

        Raises:
            ValueError: If seed or window is invalid.
        """
        super().__init__()
        if not 0 <= seed <= 2**32 - 2 or not 3 <= history_frames <= 64:
            raise ValueError("Use a bounded private seed and three-through-64-frame temporal window")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.history_frames = history_frames
        self.conv1_weight = nn.Parameter(torch.randn(16, 4, 3, generator=generator, device="cpu") * 0.25)
        self.conv1_bias = nn.Parameter(torch.zeros(16, device="cpu"))
        self.conv2_weight = nn.Parameter(torch.randn(16, 16, 3, generator=generator, device="cpu") * 0.25)
        self.conv2_bias = nn.Parameter(torch.zeros(16, device="cpu"))
        self.output_weight = nn.Parameter(torch.randn(16, 1, generator=generator, device="cpu") * 0.1)
        self.output_bias = nn.Parameter(torch.zeros(1, device="cpu"))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute binary logits using left padding and only activations at valid observed frames.

        Args:
            features (torch.Tensor): Float32 rows shaped batch, four observed channels, fixed trailing length.

        Returns:
            torch.Tensor: One logit per row; sigmoid is applied for probability forecasts.
        """
        hidden = torch.tanh(nn.functional.conv1d(nn.functional.pad(features, (2, 0)), self.conv1_weight, self.conv1_bias))
        hidden = torch.tanh(nn.functional.conv1d(nn.functional.pad(hidden, (2, 0)), self.conv2_weight, self.conv2_bias))
        mask = features[:, 3:4, :]
        pooled = (hidden * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
        return (pooled @ self.output_weight).flatten() + self.output_bias


def _tensor_records(model: TemporalClassifier) -> tuple[TensorRecord, ...]:
    """
    Copy every owned parameter into immutable finite portable values.

    Args:
        model (TemporalClassifier): Completed temporal fit on any supported device.

    Returns:
        tuple[TensorRecord, ...]: Exact row-major CPU copies of every state tensor.
    """
    result = []
    for name, tensor in model.state_dict().items():
        array = np.asarray(tensor.detach().cpu(), dtype=np.float32)
        result.append(TensorRecord(name, tuple(array.shape), tuple(float(value) for value in array.ravel())))
    return tuple(result)


def fit_temporal(
    rounds: tuple[Trajectory, ...],
    output: Path,
    *,
    seed: int,
    epochs: int,
    history_frames: int,
    device: str,
    cancelled: Callable[[], bool] | None = None,
) -> TemporalArtifact:
    """
    Fit only declared training drops and publish a bounded non-executable artifact after completion.

    Args:
        rounds (tuple[Trajectory, ...]): Explicit complete independent fitting partition.
        output (Path): New owned JSON model path.
        seed (int): Private CPU initialization seed.
        epochs (int): Fixed one-through-1000 optimizer iterations.
        history_frames (int): Fixed trailing observed window.
        device (str): Explicit fitting backend, refusing unavailable accelerators and Metal CPU fallback.
        cancelled (Callable[[], bool] | None): Optional cooperative runtime cancellation between iterations.

    Returns:
        TemporalArtifact: Exact portable parameters with actual optimizer placement and fitting membership.

    Raises:
        ValueError: If cohort, feature/tensor budgets, or output size are invalid.
        InterruptedError: If runtime cancellation prevents complete artifact publication.
    """
    from bouncemarket.studies.stochastic.inputs import temporal_training_rows

    if (
        len(rounds) < 4
        or len({item.round_id for item in rounds}) != len(rounds)
        or any(not item.complete or item.outcome is None for item in rounds)
        or not 1 <= epochs <= 1000
    ):
        raise ValueError("Temporal fitting requires independent complete training drops and a fixed bounded epoch budget")
    features, labels = temporal_training_rows(rounds, history_frames)
    if not 1 <= len(features) <= 100000 or features.size > 8000000 or not np.isfinite(features).all():
        raise ValueError("Temporal training exceeds the finite 100000-prefix/eight-million-input-scalar budget")
    execution = resolve_device(device)
    model = TemporalClassifier(seed, history_frames).to(execution)
    observed = torch.tensor(features, device=execution, dtype=torch.float32)
    target = torch.tensor(labels, device=execution, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    _LOGGER.info("Fitting temporal classifier on %s with float32 tensors and %d whole training drops", execution.type, len(rounds))
    model.train()
    for epoch in range(epochs):
        # Probability output remains sigmoid; the numerically stable loss consumes the equivalent logits.
        if cancelled is not None and cancelled():
            raise InterruptedError("Temporal classifier fitting cancelled")
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model.forward(observed), target)
        torch.autograd.backward(loss)
        optimizer.step()
        _LOGGER.debug("Completed temporal epoch %d: training_loss=%.6f", epoch + 1, loss.item())
    synchronize(execution)
    artifact = TemporalArtifact(
        1,
        "causal-temporal-conv1d",
        history_frames,
        seed,
        epochs,
        tuple(item.round_id for item in rounds),
        dataset_fingerprint(rounds),
        model.output_bias.device.type,
        str(model.output_bias.dtype),
        str(torch.__version__),
        _tensor_records(model),
    )
    payload = (json.dumps(cattrs.unstructure(artifact), indent=2, allow_nan=False) + "\n").encode()
    if len(payload) > MAX_MODEL_BYTES:
        raise ValueError("Temporal model exceeds the portable JSON model budget")
    if cancelled is not None and cancelled():
        raise InterruptedError("Temporal classifier publication cancelled")
    publish_bytes(payload, output)
    _LOGGER.info("Saved all 1009 temporal parameters as portable JSON")
    return artifact


def load_temporal(path: Path) -> tuple[TemporalClassifier, TemporalArtifact]:
    """
    Validate exact architecture/parameter shapes before loading a temporal research artifact on CPU.

    Args:
        path (Path): Bounded retained JSON model.

    Returns:
        tuple[TemporalClassifier, TemporalArtifact]: Fixed CPU inference model and strict portable metadata.

    Raises:
        ValueError: If the artifact is oversized, unsupported or mismatches the declared parameter shapes.
    """
    if path.stat().st_size > MAX_MODEL_BYTES:
        raise ValueError("Temporal model exceeds its bounded JSON model budget")
    artifact = record_converter().structure(json.loads(path.read_bytes()), TemporalArtifact)
    model = TemporalClassifier(artifact.seed, artifact.history_frames)
    expected = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    if {item.name: item.shape for item in artifact.tensors} != expected:
        raise ValueError("Temporal parameter names/shapes differ from the declared architecture")
    model.load_state_dict(
        {item.name: torch.tensor(item.values, dtype=torch.float32).reshape(item.shape) for item in artifact.tensors}, strict=True
    )
    model.eval()
    return model, artifact


def temporal_probabilities(model: TemporalClassifier, features: NDArray[np.float32]) -> NDArray[np.float64]:
    """
    Evaluate a bounded batch of fixed causal windows on the portable CPU model.

    Args:
        model (TemporalClassifier): Frozen CPU model loaded from verified artifact bytes.
        features (NDArray[np.float32]): Finite windows shaped batch, four channels, declared history length.

    Returns:
        NDArray[np.float64]: Sigmoid probabilities preserving each executed float32 output value.

    Raises:
        ValueError: If input shape, budget or finiteness is invalid.
    """
    if (
        features.shape != (len(features), 4, model.history_frames)
        or features.size > 8000000
        or not np.isfinite(features).all()
        or model.output_bias.device.type != "cpu"
    ):
        raise ValueError("Use finite bounded causal windows and a fixed CPU temporal model")
    with torch.inference_mode():
        values = torch.sigmoid(model.forward(torch.tensor(features, dtype=torch.float32, device="cpu")))
        return np.asarray(values, dtype=np.float64)
