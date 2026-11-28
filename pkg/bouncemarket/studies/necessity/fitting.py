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

from bouncemarket.physics.calibration.impacts import infer_impacts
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

    def __init__(self, seed: int) -> None:
        """
        Initialize seventeen CPU float64 parameters without changing process-wide randomness.

        Args:
            seed (int): Explicit private parameter-generator seed.

        """
        super().__init__()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.hidden = nn.Parameter(torch.randn((4, 2), generator=generator, dtype=torch.float64, device="cpu") * 0.2)
        self.bias = nn.Parameter(torch.full((4,), 0.1, dtype=torch.float64, device="cpu"))
        self.output = nn.Parameter(torch.zeros(4, dtype=torch.float64, device="cpu"))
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
            ContactWeights: Seventeen finite scalars without executable tensor serialization.
        """
        return ContactWeights(
            tuple((float(self.hidden[index, 0].item()), float(self.hidden[index, 1].item())) for index in range(4)),
            tuple(float(self.bias[index].item()) for index in range(4)),
            tuple(float(self.output[index].item()) for index in range(4)),
            float(self.output_bias.item()),
        )


def contact_examples(rounds: tuple[Trajectory, ...]) -> tuple[ContactExample, ...]:
    """
    Admit isolated geometry-supported finite-frame contacts without treating them as independent test drops.

    Args:
        rounds (tuple[Trajectory, ...]): Already assigned complete source drops with 60 Hz rounded positions.

    Returns:
        tuple[ContactExample, ...]: Local speed/ratio observations; ambiguous overlaps and unsupported ratios are excluded.
    """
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
                ContactExample(trajectory.round_id, impact.frame, material, impact.collider, normal, tangent, impact.restitution)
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
        ContactCorrection: One shared seventeen-weight network or two coarse material networks.

    Raises:
        ValueError: If optimization produces a nonfinite residual loss.
    """
    groups = tuple(tuple(item for item in examples if item.material == material) for material in ("pin", "wall")) if split else (examples,)
    weights = []
    for index, group in enumerate(groups):
        counts = Counter(example.round_id for example in group)
        inputs = torch.tensor([(item.incoming / 200, abs(item.tangent) / 200) for item in group], dtype=torch.float64, device="cpu")
        target = torch.tensor([item.restitution for item in group], dtype=torch.float64, device="cpu")
        normal = torch.tensor([item.incoming / 200 for item in group], dtype=torch.float64, device="cpu")
        row_weight = torch.tensor([1 / counts[item.round_id] for item in group], dtype=torch.float64, device="cpu")
        network = _ContactNetwork((settings.seed + index) % 2**32)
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
            for item in group:
                restitution = (
                    method.correction.coefficient(item.incoming, item.tangent, item.material, _BASE_RESTITUTION)
                    if method.correction is not None
                    else _BASE_RESTITUTION
                )
                errors.append(((restitution - item.restitution) * item.incoming) ** 2)
            losses.append(ContactLoss(method.key, round_id, len(group), math.fsum(errors) / len(errors)))
    return tuple(losses)


def fit_controls(
    training: tuple[Trajectory, ...], validation: tuple[Trajectory, ...], settings: NecessitySettings, *, timestamp: Callable[[], str]
) -> FitEvidence:
    """
    Freeze three physics ablations and admit separate materials only through inner validation.

    Args:
        training (tuple[Trajectory, ...]): Whole training drops, disjoint from both other partitions.
        validation (tuple[Trajectory, ...]): Whole inner-validation drops, excluded from candidate fitting.
        settings (NecessitySettings): Predeclared network, evidence and resampling choices.
        timestamp (Callable[[], str]): Explicit orchestration clock, read only after all final fits are complete.

    Returns:
        FitEvidence: Frozen final controls fitted on development only, with selection candidates and observations retained.
    """
    published = MethodDefinition(
        "published-physics", "Published physics: 0 weights", None, 0, True, "Pinned published step, gravity 400 and restitution 0.85"
    )
    train, valid = contact_examples(training), contact_examples(validation)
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
        MethodDefinition("contact-nn", "Shared contact NN", shared, 17, True, "Training-only shared material candidate"),
    ]
    supported = all(
        sum(item.material == material for item in train) >= settings.minimum_material_contacts
        and len({item.round_id for item in valid if item.material == material}) >= settings.minimum_material_rounds
        for material in ("pin", "wall")
    )
    selection = "One shared network retained; independent pin/wall validation support is insufficient"
    interval = None
    split_selected = False
    if supported:
        split = _neural(train, settings, split=True)
        candidates.append(MethodDefinition("split-candidate", "Pin/wall candidate", split, 34, True, "Training-only material candidate"))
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
