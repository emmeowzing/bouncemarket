"""
Fit shared contact residuals using whole-drop development evidence and a separate material-selection cohort.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from bouncemarket.learning.devices import contact_dtype, selected_device
from bouncemarket.physics.calibration.impacts import infer_impacts
from bouncemarket.physics.server.bounds import Bounds
from bouncemarket.physics.server.contact import ContactCorrection, ContactWeights
from bouncemarket.physics.server.records import ServerParameters
from bouncemarket.studies.necessity.records import ContactExample, ContactLoss, FitEvidence, MethodDefinition, NecessitySettings
from bouncemarket.studies.necessity.statistics import paired_interval

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.trajectories.records import Trajectory

__all__ = ["contact_examples", "contact_losses", "fit_controls"]

_LOGGER = logging.getLogger(__name__)
_BASE_RESTITUTION = ServerParameters().restitution


class _ContactNetwork(nn.Module):
    """
    Train one small passive local-speed residual, with zero initial output.
    """

    def __init__(self, seed: int, units: int = 4) -> None:
        """
        Initialize a bounded tiny CPU float64 network without changing process-wide randomness.

        Args:
            seed (int): Explicit private parameter-generator seed.
            units (int): One through four hidden neurons; four preserves the original seventeen-parameter network.

        Raises:
            ValueError: If the requested shared width is outside the supported range.

        """
        super().__init__()
        if type(units) is not int or not 1 <= units <= 4:
            raise ValueError("Use one through four shared contact hidden neurons")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.hidden = nn.Parameter(torch.randn((units, 2), generator=generator, dtype=torch.float64, device="cpu") * 0.2)
        self.bias = nn.Parameter(torch.full((units,), 0.1, dtype=torch.float64, device="cpu"))
        self.output = nn.Parameter(torch.zeros(units, dtype=torch.float64, device="cpu"))
        self.output_bias = nn.Parameter(torch.zeros((), dtype=torch.float64, device="cpu"))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Predict bounded normal restitution from local incoming and absolute tangent speeds.

        Args:
            inputs (torch.Tensor): Two normalized nonnegative speeds per contact; no geometric identity or time input.

        Returns:
            torch.Tensor: Passive corrected restitution for every independent observation row.
        """
        hidden = torch.relu(torch.clamp(inputs, 0, 4) @ self.hidden.T + self.bias)
        residual = torch.clamp(hidden @ self.output + self.output_bias, -1, 1)
        return torch.clamp(_BASE_RESTITUTION + 0.15 * residual, 0, 1)

    def freeze(self) -> ContactWeights:
        """
        Project the trained model into portable arithmetic-only weights.

        Returns:
            ContactWeights: Actual shared-width finite scalars without executable tensor serialization.
        """
        return ContactWeights(
            tuple((float(self.hidden[index, 0].item()), float(self.hidden[index, 1].item())) for index in range(len(self.bias))),
            tuple(float(self.bias[index].item()) for index in range(len(self.bias))),
            tuple(float(self.output[index].item()) for index in range(len(self.bias))),
            float(self.output_bias.item()),
        )


def contact_examples(rounds: tuple[Trajectory, ...], *, quantization: float = 0.1) -> tuple[ContactExample, ...]:
    """
    Admit isolated geometry-supported finite-frame contacts without treating them as independent test drops.

    Args:
        rounds (tuple[Trajectory, ...]): Already assigned complete source drops with 60 Hz rounded positions.
        quantization (float): Full coordinate-rounding step in pixels for conditional fixed-contact sensitivity.

    Returns:
        tuple[ContactExample, ...]: Local speed/ratio observations; ambiguous overlaps and unsupported ratios are excluded.

    Raises:
        ValueError: If the coordinate-rounding assumption is invalid.
    """
    if not math.isfinite(quantization) or not 0 < quantization <= 10:
        raise ValueError("Use a finite positive coordinate-rounding step up to ten pixels")
    examples = []
    for trajectory in rounds:
        impacts = infer_impacts(trajectory)
        positions = trajectory.samples
        for impact in impacts:
            index = impact.frame
            if (
                impact.restitution is None
                or not 0 <= impact.restitution <= 1
                or not 3 <= index < len(positions) - 3
                or any(other is not impact and abs(other.frame - impact.frame) <= 3 for other in impacts)
            ):
                continue
            incoming_x = (positions[index - 1].x - positions[index - 3].x) * trajectory.fps / 2
            incoming_y = (positions[index - 1].y - positions[index - 3].y) * trajectory.fps / 2
            normal = -(incoming_x * impact.normal_x + incoming_y * impact.normal_y)
            tangent = -incoming_x * impact.normal_y + incoming_y * impact.normal_x
            if not 20 <= normal <= 800 or abs(tangent) > 800:
                continue
            material: Literal["pin", "wall"] = "pin" if impact.collider.startswith("pin:") else "wall"
            examples.append(
                ContactExample(
                    trajectory.round_id,
                    impact.frame,
                    material,
                    impact.collider,
                    normal,
                    tangent,
                    impact.restitution,
                    quantization * trajectory.fps / 2 * (abs(impact.normal_x) + abs(impact.normal_y)),
                )
            )
    _LOGGER.info("Admitted %d isolated finite-frame contact observations from %d independent drops", len(examples), len(rounds))
    return tuple(examples)


def _scalar(examples: tuple[ContactExample, ...]) -> ContactCorrection:
    """
    Fit one passive normal-restitution offset while weighting independent drops equally.

    Args:
        examples (tuple[ContactExample, ...]): Nonempty admitted development contacts.

    Returns:
        ContactCorrection: Single non-neural fitted parameter shared across every pin, wall and step.
    """
    counts = Counter(example.round_id for example in examples)
    weight = [example.incoming**2 / counts[example.round_id] for example in examples]
    restitution = math.fsum(value * example.restitution for value, example in zip(weight, examples, strict=True)) / math.fsum(weight)
    return ContactCorrection("constant", offset=max(-0.15, min(0.15, restitution - _BASE_RESTITUTION)))


def _neural(examples: tuple[ContactExample, ...], settings: NecessitySettings, *, split: bool) -> ContactCorrection:
    """
    Fit fixed-budget local-speed residuals with equal aggregate weight per independent drop.

    Args:
        examples (tuple[ContactExample, ...]): Nonempty pre-test contact evidence.
        settings (NecessitySettings): Fixed seed and optimizer-iteration budget.
        split (bool): Whether an explicitly evaluated pin/wall candidate is being fitted.

    Returns:
        ContactCorrection: One bounded shared-width network or two coarse material networks.

    Raises:
        ValueError: If optimization produces a nonfinite residual loss.
    """
    groups = tuple(tuple(item for item in examples if item.material == material) for material in ("pin", "wall")) if split else (examples,)
    weights = []
    device = selected_device()
    dtype = contact_dtype(device)
    _LOGGER.info("Fitting contact correction on %s with %s; native physics remains float64 CPU", device.type, dtype)
    for index, group in enumerate(groups):
        counts = Counter(example.round_id for example in group)
        inputs = torch.tensor([(item.incoming / 200, abs(item.tangent) / 200) for item in group], dtype=dtype, device=device)
        target = torch.tensor([item.restitution for item in group], dtype=dtype, device=device)
        normal = torch.tensor([item.incoming / 200 for item in group], dtype=dtype, device=device)
        row_weight = torch.tensor([1 / counts[item.round_id] for item in group], dtype=dtype, device=device)
        network = _ContactNetwork((settings.seed + index) % 2**32, settings.contact_hidden_units).to(device=device, dtype=dtype)
        optimizer = torch.optim.Adam(network.parameters(), lr=0.01, weight_decay=0.0001)
        for _ in range(settings.epochs):
            optimizer.zero_grad()
            loss = torch.sum(row_weight * ((network.forward(inputs) - target) * normal) ** 2) / torch.sum(row_weight)
            if not bool(torch.isfinite(loss).item()):
                raise ValueError("Shared contact optimization produced a nonfinite loss")
            torch.autograd.backward(loss)
            optimizer.step()
        weights.append(network.freeze())
    return ContactCorrection("pin-wall" if split else "shared", tuple(weights))


def contact_losses(examples: tuple[ContactExample, ...], methods: tuple[MethodDefinition, ...]) -> tuple[ContactLoss, ...]:
    """
    Evaluate local residuals once per held-out drop without changing a correction.

    Args:
        examples (tuple[ContactExample, ...]): Validation or outer-test contacts, never mixed into the selected fit here.
        methods (tuple[MethodDefinition, ...]): Fixed available controls.

    Returns:
        tuple[ContactLoss, ...]: Per-drop outgoing-normal velocity errors, not independent per-contact confidence claims.
    """
    losses = []
    for method in methods:
        if not method.available:
            continue
        for round_id in sorted({item.round_id for item in examples}):
            group = tuple(item for item in examples if item.round_id == round_id)
            errors = []
            rounding = []
            for item in group:
                restitution = (
                    method.correction.coefficient(item.incoming, item.tangent, item.material, _BASE_RESTITUTION)
                    if method.correction is not None
                    else _BASE_RESTITUTION
                )
                errors.append(((restitution - item.restitution) * item.incoming) ** 2)
                if item.speed_rounding_radius is not None:
                    radius = item.speed_rounding_radius
                    incoming = Bounds(max(0.0, item.incoming - radius), item.incoming + radius)
                    tangent = Bounds(item.tangent - radius, item.tangent + radius)
                    coefficient = (
                        method.correction.enclosure(incoming, tangent, item.material, _BASE_RESTITUTION)
                        if method.correction is not None
                        else Bounds.point(_BASE_RESTITUTION)
                    )
                    target = Bounds(item.restitution * item.incoming - radius, item.restitution * item.incoming + radius)
                    residual = coefficient * incoming - target
                    lower = 0.0 if residual.lower <= 0 <= residual.upper else min(residual.lower**2, residual.upper**2)
                    upper = max(residual.lower**2, residual.upper**2)
                    rounding.append((max(0.0, math.nextafter(lower, -math.inf)), math.nextafter(upper, math.inf)))
            complete_bounds = len(rounding) == len(group)
            losses.append(
                ContactLoss(
                    method.key,
                    round_id,
                    len(group),
                    math.fsum(errors) / len(errors),
                    math.fsum(item[0] for item in rounding) / len(group) if complete_bounds else None,
                    math.fsum(item[1] for item in rounding) / len(group) if complete_bounds else None,
                )
            )
    return tuple(losses)


def fit_controls(
    training: tuple[Trajectory, ...],
    validation: tuple[Trajectory, ...],
    settings: NecessitySettings,
    *,
    timestamp: Callable[[], str],
    quantization: float = 0.1,
) -> FitEvidence:
    """
    Freeze three physics ablations and admit separate materials only through inner validation.

    Args:
        training (tuple[Trajectory, ...]): Whole training drops, disjoint from both other partitions.
        validation (tuple[Trajectory, ...]): Whole inner-validation drops, excluded from candidate fitting.
        settings (NecessitySettings): Predeclared network, evidence and resampling choices.
        timestamp (Callable[[], str]): Explicit orchestration clock, read only after all final fits are complete.
        quantization (float): Full position-rounding step for retained fixed-contact sensitivity evidence.

    Returns:
        FitEvidence: Frozen final controls fitted on development only, with selection candidates and observations retained.
    """
    published = MethodDefinition(
        "published-physics", "Published physics: 0 weights", None, 0, True, "Pinned published step, gravity 400 and restitution 0.85"
    )
    train, valid = contact_examples(training, quantization=quantization), contact_examples(validation, quantization=quantization)
    if len(train) < settings.minimum_contacts:
        reason = f"Only {len(train)} admitted training contacts; {settings.minimum_contacts} were required before fitting"
        unavailable = tuple(
            MethodDefinition(key, label, None, 0, False, reason)
            for key, label in (
                ("calibrated-contact", "One shared restitution correction"),
                ("contact-nn", "Shared contact NN"),
            )
        )
        return FitEvidence(timestamp(), (published, *unavailable), (published,), (*train, *valid), (), reason, None)
    scalar = _scalar(train)
    shared = _neural(train, settings, split=False)
    candidates = [
        published,
        MethodDefinition("calibrated-contact", "One shared restitution correction", scalar, 1, True, "Training-only scalar control"),
        MethodDefinition(
            "contact-nn", "Shared contact NN", shared, shared.parameter_count, True, "Training-only shared material candidate"
        ),
    ]
    supported = settings.allow_material_split and all(
        sum(item.material == material for item in train) >= settings.minimum_material_contacts
        and len({item.round_id for item in valid if item.material == material}) >= settings.minimum_material_rounds
        for material in ("pin", "wall")
    )
    selection = (
        "One shared network retained; independent pin/wall validation support is insufficient"
        if settings.allow_material_split
        else "One shared network predeclared; material splitting is disabled for this comparison"
    )
    interval = None
    split_selected = False
    if supported:
        split = _neural(train, settings, split=True)
        candidates.append(
            MethodDefinition(
                "split-candidate", "Pin/wall candidate", split, split.parameter_count, True, "Training-only material candidate"
            )
        )
        validation_losses = contact_losses(valid, tuple(candidates))
        shared_losses = {item.round_id: item.normal_velocity_mse for item in validation_losses if item.method == "contact-nn"}
        differences = tuple(
            shared_losses[item.round_id] - item.normal_velocity_mse for item in validation_losses if item.method == "split-candidate"
        )
        interval = paired_interval(differences, seed=settings.seed, samples=settings.bootstrap_samples)
        split_selected = interval is not None and interval[0] > 0
        selection = (
            "Separate pin/wall networks selected by positive paired inner-validation residual improvement"
            if split_selected
            else "One shared network retained; separate pin/wall residual gain was not established on inner-validation drops"
        )
    development = (*train, *valid)
    final_scalar = _scalar(development)
    final_neural = _neural(development, settings, split=split_selected)
    methods = (
        published,
        MethodDefinition("calibrated-contact", "One shared restitution correction", final_scalar, 1, True, "Development-only scalar fit"),
        MethodDefinition(
            "contact-nn",
            "Shared contact NN" if not split_selected else "Pin/wall contact NN",
            final_neural,
            final_neural.parameter_count,
            True,
            selection,
        ),
    )
    _LOGGER.info("Froze zero-weight physics, one scalar and %d shared neural parameters before outer testing", final_neural.parameter_count)
    return FitEvidence(timestamp(), methods, tuple(candidates), development, contact_losses(valid, tuple(candidates)), selection, interval)
