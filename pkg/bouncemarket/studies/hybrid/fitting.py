"""
Fit passive contact laws against native position reconstruction with latent timing/state alternatives.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import TYPE_CHECKING

import torch
from torch import nn

from bouncemarket.learning.devices import contact_dtype, selected_device
from bouncemarket.physics.server.contact import ContactCorrection, ContactWeights, DenseContactLayer
from bouncemarket.studies.hybrid.architectures import contact_parameter_count, matched_contact_architecture
from bouncemarket.studies.hybrid.records import HybridMethod, HybridSettings

if TYPE_CHECKING:
    from bouncemarket.physics.calibration.contact_windows import ContactWindow

__all__ = ["fit_hybrid_methods", "native_position_loss"]

_LOGGER = logging.getLogger(__name__)


class _ContactNetwork(nn.Module):
    """
    Train a portable two-speed ReLU residual with an explicit private CPU generator.
    """

    def __init__(self, hidden: tuple[int, ...], seed: int) -> None:
        """
        Initialize fixed-shape CPU float64 parameters without mutating process-wide randomness.

        Args:
            hidden (tuple[int, ...]): Validated hidden-layer widths.
            seed (int): Explicit initialization replicate.
        """
        super().__init__()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        dimensions = (2, *hidden)
        legacy_scale = len(hidden) == 1 and hidden[0] <= 4
        self.weights = nn.ParameterList(
            nn.Parameter(
                torch.randn((right, left), generator=generator, dtype=torch.float64, device="cpu")
                * (0.2 if legacy_scale else math.sqrt(2 / left))
            )
            for left, right in zip(dimensions[:-1], dimensions[1:], strict=True)
        )
        self.biases = nn.ParameterList(nn.Parameter(torch.full((width,), 0.1, dtype=torch.float64, device="cpu")) for width in hidden)
        self.output = nn.Parameter(torch.zeros(hidden[-1], dtype=torch.float64, device="cpu"))
        self.output_bias = nn.Parameter(torch.zeros((), dtype=torch.float64, device="cpu"))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Evaluate bounded passive restitution for every separate native contact hypothesis.

        Args:
            inputs (torch.Tensor): Last axis contains normalized incoming and absolute tangent speed.

        Returns:
            torch.Tensor: One restitution in 0.7 through 1.0 per hypothesis, with no learned pin/time input.
        """
        values = torch.clamp(inputs, 0, 4)
        for weight, bias in zip(self.weights, self.biases, strict=True):
            values = torch.relu(values @ weight.T + bias)
        return 0.85 + 0.15 * torch.clamp(values @ self.output + self.output_bias, -1, 1)

    def freeze(self) -> ContactCorrection:
        """
        Export tensor-free weights using the same native contact arithmetic contract.

        Returns:
            ContactCorrection: One shared portable passive correction, independent of board size and rollout length.
        """
        first = self.weights[0]
        hidden = tuple((float(first[index, 0].item()), float(first[index, 1].item())) for index in range(first.shape[0]))
        bias = tuple(float(value.item()) for value in self.biases[0])
        additional = tuple(
            DenseContactLayer(
                tuple(tuple(float(value.item()) for value in row) for row in weight), tuple(float(value.item()) for value in biases)
            )
            for weight, biases in zip(list(self.weights)[1:], list(self.biases)[1:], strict=True)
        )
        weights = ContactWeights(
            hidden, bias, tuple(float(value.item()) for value in self.output), float(self.output_bias.item()), additional
        )
        return ContactCorrection("shared", (weights,))


def _supported(windows: tuple[ContactWindow, ...], limit: int) -> tuple[ContactWindow, ...]:
    """
    Admit measured windows with at least one near-box native reconstruction without using outcome labels.

    Args:
        windows (tuple[ContactWindow, ...]): Already partitioned finite contact evidence.
        limit (int): Maximum retained alternatives per admitted window.

    Returns:
        tuple[ContactWindow, ...]: Windows with explicit finite alternative hypotheses and a bounded reconstruction discrepancy.
    """
    from attrs import evolve

    return tuple(
        evolve(window, hypotheses=window.hypotheses[:limit])
        for window in windows
        if window.hypotheses and window.hypotheses[0].position_mse <= window.quantization**2
    )


def native_position_loss(windows: tuple[ContactWindow, ...], correction: ContactCorrection | None, *, limit: int = 8) -> float | None:
    """
    Compare a frozen contact law against rounded post-positions, minimizing over separate finite state/timing alternatives.

    Args:
        windows (tuple[ContactWindow, ...]): Independent-drop contact windows, retained caller-owned.
        correction (ContactCorrection | None): Frozen passive law, absent for restitution 0.85.
        limit (int): Predeclared maximum alternatives per window.

    Returns:
        float | None: Mean per-drop position-box MSE in squared pixels, absent without admitted evidence. This is a local
            reconstruction diagnostic, never a replacement for end-to-end outcome scoring.
    """
    groups: dict[str, list[float]] = {}
    for window in _supported(windows, limit):
        alternatives = []
        for hypothesis in window.hypotheses:
            coefficient = (
                correction.coefficient(hypothesis.incoming, hypothesis.tangent, window.material, 0.85) if correction is not None else 0.85
            )
            error = math.fsum(
                max(0.0, abs(a + b * coefficient - target) - window.quantization / 2) ** 2
                for a, b, target in zip(hypothesis.intercept, hypothesis.slope, window.target, strict=True)
            ) / len(window.target)
            alternatives.append(error)
        groups.setdefault(window.round_id, []).append(min(alternatives))
    return math.fsum(math.fsum(values) / len(values) for values in groups.values()) / len(groups) if groups else None


def _fit_scalar(windows: tuple[ContactWindow, ...], limit: int) -> ContactCorrection:
    """
    Fit one shared bounded restitution offset with equal aggregate independent-drop weight.

    Args:
        windows (tuple[ContactWindow, ...]): Admitted training-only native position evidence.
        limit (int): Common finite timing/state-alternative budget.

    Returns:
        ContactCorrection: Best deterministic grid coefficient, followed by bounded local refinement.
    """
    from scipy.optimize import minimize_scalar

    def objective(offset: float) -> float:
        """
        Evaluate native position-box discrepancy for one shared offset.

        Args:
            offset (float): Bounded trial restitution offset.

        Returns:
            float: Equal-drop reconstruction loss.

        Raises:
            ValueError: If no supported native training window remains.
        """
        loss = native_position_loss(windows, ContactCorrection("constant", offset=offset), limit=limit)
        if loss is None:
            raise ValueError("A scalar contact fit requires supported native measurement windows")
        return loss

    offsets = tuple(-0.15 + 0.001 * index for index in range(301))
    best = min(offsets, key=lambda value: (objective(value), abs(value), value))
    result = minimize_scalar(objective, bounds=(max(-0.15, best - 0.001), min(0.15, best + 0.001)), method="bounded")
    offset = float(result.x) if result.success and float(result.fun) < objective(best) else best
    return ContactCorrection("constant", offset=offset)


def _fit_network(windows: tuple[ContactWindow, ...], hidden: tuple[int, ...], seed: int, settings: HybridSettings) -> ContactCorrection:
    """
    Fit each measured window through its best separate latent native branch, without averaging incompatible paths.

    Args:
        windows (tuple[ContactWindow, ...]): Admitted training-only windows with finite alternative states/timings.
        hidden (tuple[int, ...]): Exact hidden widths selected before outcome replay.
        seed (int): Explicit initialization replicate.
        settings (HybridSettings): Common epoch and hypothesis budgets.

    Returns:
        ContactCorrection: Frozen arithmetic-only passive contact law.

    Raises:
        ValueError: If no supported evidence exists or a numerical loss is nonfinite.
    """
    admitted = _supported(windows, settings.fit_hypotheses)
    if not admitted:
        raise ValueError("Hybrid training requires native position-supported contact windows")
    alternatives = max(len(item.hypotheses) for item in admitted)
    device = selected_device()
    dtype = contact_dtype(device)
    _LOGGER.info("Fitting native contact correction on %s with %s; physics remains float64 CPU", device.type, dtype)
    branches = [tuple(item.hypotheses[min(index, len(item.hypotheses) - 1)] for index in range(alternatives)) for item in admitted]
    inputs = torch.tensor(
        [[(item.incoming / 200, abs(item.tangent) / 200) for item in group] for group in branches], dtype=dtype, device=device
    )
    intercept = torch.tensor([[item.intercept for item in group] for group in branches], dtype=dtype, device=device)
    slope = torch.tensor([[item.slope for item in group] for group in branches], dtype=dtype, device=device)
    target = torch.tensor([item.target for item in admitted], dtype=dtype, device=device)[:, None, :]
    radius = torch.tensor([item.quantization / 2 for item in admitted], dtype=dtype, device=device)[:, None, None]
    counts = Counter(item.round_id for item in admitted)
    weight = torch.tensor([1 / counts[item.round_id] for item in admitted], dtype=dtype, device=device)
    network = _ContactNetwork(hidden, seed).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.01, weight_decay=0.0001)

    # Minimize each window's native measurement error over separate hypotheses; the model never learns their geometry IDs.
    for _ in range(settings.epochs):
        optimizer.zero_grad()
        predicted = intercept + slope * network.forward(inputs)[:, :, None]
        errors = torch.mean(torch.relu(torch.abs(predicted - target) - radius) ** 2, dim=2)
        window_loss = torch.min(errors, dim=1).values
        loss = torch.sum(weight * window_loss) / torch.sum(weight)
        if not bool(torch.isfinite(loss).item()):
            raise ValueError("Native contact reconstruction optimization produced a nonfinite loss")
        torch.autograd.backward(loss)
        optimizer.step()
    return network.freeze()


def fit_hybrid_methods(windows: tuple[ContactWindow, ...], settings: HybridSettings) -> tuple[HybridMethod, ...]:
    """
    Freeze scalar, shallow, fixed-width and exactly matched-capacity contact laws on training drops only.

    Args:
        windows (tuple[ContactWindow, ...]): Training-only measured windows, excluding selection/calibration/test drops.
        settings (HybridSettings): Predeclared depths, capacities, seeds and optimizer budget.

    Returns:
        tuple[HybridMethod, ...]: All requested variants with actual scalar counts and native training diagnostics.

    Raises:
        ValueError: If the retained native contact evidence is too small or an exact capacity cannot be represented.
    """
    admitted = _supported(windows, settings.fit_hypotheses)
    if len(admitted) < 20 or len({item.round_id for item in admitted}) < 4:
        raise ValueError("Hybrid depth fitting requires twenty supported native windows from at least four independent training drops")
    scalar = _fit_scalar(admitted, settings.fit_hypotheses)
    methods = [
        HybridMethod("published-physics", "physics", (), None, None, 0, "unfitted", native_position_loss(admitted, None)),
        HybridMethod("native-scalar", "scalar", (), None, scalar, 1, "native-position-box", native_position_loss(admitted, scalar)),
    ]
    shapes: list[tuple[str, tuple[int, ...], int]] = [("native-tiny", (1,), settings.seeds[0]), ("native-shallow", (4,), settings.seeds[0])]
    for track in ("fixed", "matched"):
        for depth in settings.depths:
            hidden = (settings.width,) * depth if track == "fixed" else matched_contact_architecture(depth, settings.matched_parameters)
            shapes.extend((f"{track}-d{depth:02d}-s{seed}", hidden, seed) for seed in settings.seeds)
    for key, hidden, seed in shapes:
        _LOGGER.info(
            "Fitting native contact law %s: depth=%d parameters=%d epochs=%d",
            key,
            len(hidden),
            contact_parameter_count(hidden),
            settings.epochs,
        )
        correction = _fit_network(admitted, hidden, seed, settings)
        track = "fixed" if key.startswith("fixed") else "matched" if key.startswith("matched") else "shallow"
        methods.append(
            HybridMethod(
                key,
                track,
                hidden,
                seed,
                correction,
                correction.parameter_count,
                "native-position-box",
                native_position_loss(admitted, correction),
            )
        )
    return tuple(methods)
