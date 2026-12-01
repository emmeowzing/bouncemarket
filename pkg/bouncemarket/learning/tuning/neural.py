"""
Fit a small loss surrogate and verify its bounded control proposals with exact historical holdout replay.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import CancelledError
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn

from bouncemarket.learning.tuning.portfolio import replay
from bouncemarket.learning.tuning.records import (
    ParameterBounds,
    PolicyParameters,
    PortfolioScore,
    QuoteRound,
    SurrogateWeights,
    TrainingPoint,
    TunerSettings,
    TuningProposal,
)

__all__ = ["LossSurrogate", "propose_controls", "economic_training_target", "TARGET_SCALE_FLOOR"]

TARGET_SCALE_FLOOR = 1e-3

# Ruin is always rejected at adoption. This finite training label keeps the surrogate optimizer defined.
_RUIN_LABEL = 100.0


class LossSurrogate(nn.Module):
    """
    Approximate a five-control economic loss with a sixteen-unit tanh hidden layer.

    Attributes:
        hidden_weights (nn.Parameter): Sixteen by five CPU float64 input weights.
        hidden_bias (nn.Parameter): Sixteen hidden offsets.
        output_weights (nn.Parameter): Sixteen scalar readout weights.
        output_bias (nn.Parameter): Scalar readout offset.
    """

    hidden_weights: nn.Parameter
    hidden_bias: nn.Parameter
    output_weights: nn.Parameter
    output_bias: nn.Parameter

    def __init__(self, seed: int, weights: SurrogateWeights | None = None) -> None:
        """
        Initialize from an explicit private generator or validated non-executable weights.

        Args:
            seed (int): Explicit initialization seed without mutating process-global random state.
            weights (SurrogateWeights | None): Optional previously declared initialization snapshot.

        Raises:
            ValueError: If seed, parameter shape or finiteness is invalid.
        """
        super().__init__()
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("A surrogate needs a bounded explicit integer seed")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.hidden_weights = nn.Parameter(torch.randn((16, 5), generator=generator, dtype=torch.float64) * 0.2)
        self.hidden_bias = nn.Parameter(torch.zeros(16, dtype=torch.float64))
        self.output_weights = nn.Parameter(torch.randn(16, generator=generator, dtype=torch.float64) * 0.1)
        self.output_bias = nn.Parameter(torch.zeros((), dtype=torch.float64))
        if weights is not None:
            arrays = (
                torch.tensor(weights.hidden_weights, dtype=torch.float64),
                torch.tensor(weights.hidden_bias, dtype=torch.float64),
                torch.tensor(weights.output_weights, dtype=torch.float64),
                torch.tensor(weights.output_bias, dtype=torch.float64),
            )
            parameters = tuple(self.parameters())
            if any(
                value.shape != parameter.shape or not bool(torch.isfinite(value).all())
                for value, parameter in zip(arrays, parameters, strict=True)
            ):
                raise ValueError("Surrogate weights must match the finite five-sixteen-one contract")
            with torch.no_grad():
                for parameter, value in zip(parameters, arrays, strict=True):
                    parameter.copy_(value)

    def forward(self, coordinates: Tensor) -> Tensor:
        """
        Predict standardized economic loss for normalized control vectors.

        Args:
            coordinates (Tensor): CPU float64 rows in the documented five-control order.

        Returns:
            Tensor: One differentiable surrogate loss per row.
        """
        return torch.tanh(coordinates @ self.hidden_weights.T + self.hidden_bias) @ self.output_weights + self.output_bias

    def export(self) -> SurrogateWeights:
        """
        Copy learned CPU values into a portable non-executable numerical record.

        Returns:
            SurrogateWeights: Detached parameter values with explicit dimensions.
        """
        return SurrogateWeights(
            tuple(tuple(float(value) for value in row) for row in self.hidden_weights.detach().tolist()),
            tuple(float(value) for value in self.hidden_bias.detach().tolist()),
            tuple(float(value) for value in self.output_weights.detach().tolist()),
            float(self.output_bias.detach().item()),
        )

    def renormalize(self, old_center: float, old_scale: float, new_center: float, new_scale: float) -> None:
        """
        Preserve predicted economic loss when a new training window changes target normalization.

        Args:
            old_center (float): Earlier physical target mean.
            old_scale (float): Earlier positive target scale.
            new_center (float): Current physical target mean.
            new_scale (float): Current positive target scale.

        Returns:
            None: Adjusts only this owned model's output layer before further fitting.

        Raises:
            ValueError: If a normalization input is nonfinite or a scale is not positive.
        """
        if any(not math.isfinite(value) for value in (old_center, old_scale, new_center, new_scale)) or old_scale <= 0 or new_scale <= 0:
            raise ValueError("Surrogate normalization requires finite means and positive scales")
        with torch.no_grad():
            self.output_weights.mul_(old_scale / new_scale)
            self.output_bias.mul_(old_scale).add_(old_center - new_center).div_(new_scale)


def economic_training_target(score: PortfolioScore) -> float:
    """
    Preserve a finite optimizer target while keeping ruin a hard adoption failure.

    Args:
        score (PortfolioScore): Exact replay score.

    Returns:
        float: Economic loss or the declared finite ruin-training label.
    """
    return score.loss if score.loss is not None else _RUIN_LABEL


def propose_controls(
    observations: tuple[QuoteRound, ...],
    incumbent: PolicyParameters,
    start: PolicyParameters,
    settings: TunerSettings,
    initial_weights: SurrogateWeights | None,
    *,
    generation: int,
    shares_per_round: int,
    max_shares: int,
    max_points: float,
    min_points_per_round: float = 0.0,
    method: Literal["neural", "grid"] = "neural",
    cancelled: Callable[[], bool] | None = None,
    previous_center: float | None = None,
    previous_scale: float | None = None,
) -> TuningProposal:
    """
    Learn only on an earlier prefix, then require exact improvement on its separate historical validation suffix.

    Args:
        observations (tuple[QuoteRound, ...]): One current-model chronological window of completed independent drops.
        incumbent (PolicyParameters): Current controls fixed before fitting.
        start (PolicyParameters): Exact invocation starting points and bounds owner.
        settings (TunerSettings): Declared loss, workload and historical validation split.
        initial_weights (SurrogateWeights | None): Command initialization or earlier fitted weights; absent for the grid control.
        generation (int): Monotonic request identity and deterministic probe-seed offset.
        shares_per_round (int): Immutable user per-drop share authorization.
        max_shares (int): Immutable user run share authorization.
        max_points (float): Immutable user worst-case point authorization.
        min_points_per_round (float): Fixed spending target that proposals cannot reduce or evade with stricter filters.
        method (Literal["neural", "grid"]): NN proposal or matched non-neural diagnostic control.
        cancelled (Callable[[], bool] | None): Explicit cooperative cancellation checked between bounded work units.
        previous_center (float | None): Earlier fitted target mean, absent only at command initialization.
        previous_scale (float | None): Corresponding positive scale for continued online learning.

    Returns:
        TuningProposal: Complete training probes, learned weights, exact validation scores and adoption decision.

    Raises:
        ValueError: If ownership, method, generation or numerical search is invalid.
        CancelledError: If the explicit cancellation state requests shutdown.
    """
    search = settings.search
    if (
        not search.warmup <= len(observations) <= search.window
        or len({item.model_sha256 for item in observations}) != 1
        or len({item.round_id for item in observations}) != len(observations)
        or len({item.motion_sha256 for item in observations}) != len(observations)
        or type(generation) is not int
        or generation < 1
        or method not in {"neural", "grid"}
        or method == "neural"
        and initial_weights is None
    ):
        raise ValueError("Tuning needs a bounded independent window from one forecast revision and a positive generation")
    training, validation = observations[: -search.validation], observations[-search.validation :]
    bounds = ParameterBounds.from_start(start)
    current = np.asarray(bounds.encode(incumbent), dtype=np.float64)
    low = np.maximum(0.0, current - search.trust_radius)
    high = np.minimum(1.0, current + search.trust_radius)
    random = np.random.default_rng((search.seed + generation) % 2**32)
    coordinates = [current]

    # Axis probes expose each knob separately; remaining local probes provide interactions without an unbounded grid.
    for axis in range(5):
        for limit in (low, high):
            coordinate = current.copy()
            coordinate[axis] = limit[axis]
            coordinates.append(coordinate)
    coordinates.extend(random.uniform(low, high, size=(search.probes - len(coordinates), 5)))
    parameters = tuple(dict.fromkeys(bounds.decode(tuple(float(value) for value in row)) for row in coordinates))

    def score(value: PolicyParameters, rows: tuple[QuoteRound, ...]) -> PortfolioScore:
        """
        Evaluate exact hard filters under unchanged portfolio authorization.

        Args:
            value (PolicyParameters): One bounded candidate.
            rows (tuple[QuoteRound, ...]): Explicit training or validation ownership.

        Returns:
            PortfolioScore: Complete exact shadow objective.
        """
        return replay(
            rows,
            value,
            settings.objective,
            shares_per_round=shares_per_round,
            max_shares=max_shares,
            max_points=max_points,
            min_points_per_round=min_points_per_round,
        ).score

    points = []
    for value in parameters:
        if cancelled is not None and cancelled():
            raise CancelledError("Policy tuning cancelled between exact probes")
        points.append(TrainingPoint(value, score(value, training)))
    weights = None
    fit_mse = None
    target_center = target_scale = None
    if method == "neural":
        model = LossSurrogate(search.seed, initial_weights)
        features = torch.tensor([bounds.encode(point.parameters) for point in points], dtype=torch.float64)
        targets = torch.tensor([economic_training_target(point.score) for point in points], dtype=torch.float64)
        center, scale = targets.mean(), targets.std(unbiased=False).clamp_min(TARGET_SCALE_FLOOR)
        target_center, target_scale = float(center.item()), float(scale.item())
        if (previous_center is None) != (previous_scale is None):
            raise ValueError("Continued surrogate learning requires both earlier normalization values")
        if previous_center is not None and previous_scale is not None:
            model.renormalize(previous_center, previous_scale, target_center, target_scale)
        targets = (targets - center) / scale
        optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

        # Regression learns the empirical economic surface; it never differentiates through hard purchase predicates.
        for _ in range(search.epochs):
            if cancelled is not None and cancelled():
                raise CancelledError("Policy tuning cancelled between surrogate epochs")
            optimizer.zero_grad()
            loss = torch.mean((model.forward(features) - targets) ** 2)
            torch.autograd.backward(loss)
            optimizer.step()
        with torch.no_grad():
            predictions = model.forward(features)
            best = int(torch.argmin(predictions).item())
            fit_mse = float(torch.mean((predictions - targets) ** 2).item())
        proposal = torch.tensor(bounds.encode(points[best].parameters), dtype=torch.float64, requires_grad=True)
        input_optimizer = torch.optim.Adam([proposal], lr=0.03)
        lower, upper = torch.tensor(low), torch.tensor(high)
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        # Projected input optimization stays inside the current trust region and fixed invocation-wide domains.
        for _ in range(search.gradient_steps):
            if cancelled is not None and cancelled():
                raise CancelledError("Policy tuning cancelled between input-search steps")
            input_optimizer.zero_grad()
            torch.autograd.backward(model.forward(proposal))
            input_optimizer.step()
            with torch.no_grad():
                proposal.clamp_(lower, upper)
        proposed = bounds.decode(tuple(float(value) for value in proposal.detach().tolist()))
        candidates = tuple(dict.fromkeys((proposed, points[best].parameters)))
        weights = model.export()
        if fit_mse is None or not math.isfinite(fit_mse):
            raise ValueError("Surrogate fit produced a nonfinite numerical loss")
    else:
        ranked = sorted(points, key=lambda point: (economic_training_target(point.score), point.parameters.values()))
        candidates = tuple(point.parameters for point in ranked[:2])
    reference = score(incumbent, validation)
    scores = tuple((value, score(value, validation)) for value in candidates)
    proposed, checked = min(scores, key=lambda item: (economic_training_target(item[1]), item[0].values()))
    accepted = (
        checked.loss is not None
        and (reference.loss is None or checked.loss < reference.loss - 1e-6)
        and checked.maximum_drawdown <= settings.objective.maximum_drawdown
        and checked.minimum_spending_shortfall <= reference.minimum_spending_shortfall + 1e-9
    )
    return TuningProposal(
        generation,
        observations[0].model_sha256,
        tuple(item.round_id for item in observations),
        tuple(item.round_id for item in validation),
        incumbent,
        proposed,
        proposed if accepted else incumbent,
        reference,
        checked,
        accepted,
        "Strict historical validation utility improvement within the observed drawdown and minimum-spending limits"
        if accepted
        else "No strict supported historical utility improvement within the drawdown and minimum-spending limits; retain current controls",
        tuple(points),
        weights,
        fit_mse,
        target_center,
        target_scale,
        min_points_per_round,
    )
