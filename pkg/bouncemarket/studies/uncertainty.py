"""
Estimate independent-drop sampling intervals without treating correlated prefixes as independent observations.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from attrs import frozen
from scipy.stats import binomtest

if TYPE_CHECKING:
    from bouncemarket.studies.models.records import ProbabilityPoint

__all__ = [
    "SamplingInterval",
    "CalibrationObservation",
    "CalibrationEstimate",
    "binomial_interval",
    "mean_interval",
    "bounded_score_interval",
    "calibration_band",
]


@frozen
class SamplingInterval:
    """
    Keep a pointwise 95 percent interval and its actual independent sample count.

    Attributes:
        lower (float | None): Lower endpoint; None when the estimator lacks enough evidence.
        upper (float | None): Upper endpoint; None together with lower.
        samples (int): Independent drops contributing to this estimate.
        method (str): Explicit statistical construction or unavailable-evidence reason.
    """

    lower: float | None
    upper: float | None
    samples: int
    method: str

    def __attrs_post_init__(self) -> None:
        """
        Validate available endpoint pairs and independent sample counts.

        Returns:
            None: Rejects unordered or partially missing intervals.

        Raises:
            ValueError: If endpoint availability, finiteness or counts are invalid.
        """
        if (
            type(self.samples) is not int
            or self.samples < 0
            or not self.method
            or (self.lower is None) != (self.upper is None)
            or self.lower is not None
            and self.upper is not None
            and (not math.isfinite(self.lower) or not math.isfinite(self.upper) or self.lower > self.upper)
        ):
            raise ValueError("Use ordered finite interval endpoints or an explicitly unavailable pair")


@frozen
class CalibrationObservation:
    """
    Bind a retrospective calibration prediction to its independent drop and eventual outcome.

    Attributes:
        round_id (str): Independent held-out drop, excluding the classifier's training motion.
        frame (int): Last observed frame admitted to this fixed prediction.
        depth (float): Measured downward depth divided by the ball-center floor.
        probability_right (float): Fixed-model probability, without refitting or rounding.
        outcome_right (bool): Later published outcome, used only by retrospective calibration.
    """

    round_id: str
    frame: int
    depth: float
    probability_right: float
    outcome_right: bool

    def __attrs_post_init__(self) -> None:
        """
        Reject unsupported calibration evidence before independent-drop grouping.

        Returns:
            None: Validates this immutable retrospective observation.

        Raises:
            ValueError: If identity, frame, depth, probability or binary outcome is invalid.
        """
        if (
            not self.round_id
            or type(self.frame) is not int
            or self.frame < 0
            or not math.isfinite(self.depth)
            or not math.isfinite(self.probability_right)
            or not 0 <= self.probability_right <= 1
            or type(self.outcome_right) is not bool
        ):
            raise ValueError("Use finite fixed-model calibration evidence with an independent identity and binary outcome")


@frozen
class CalibrationEstimate:
    """
    Describe a held-out outcome-frequency interval rather than a confidence interval for one NN output.

    Attributes:
        fraction_right (float | None): Empirical right-outcome fraction in the matching calibration stratum.
        interval (SamplingInterval): Exact binomial interval with the plotted drop excluded.
        depth_bin (int): One of ten predeclared depth bands, clipped to the board range.
        probability_bin (int): One of ten predeclared probability bands.
    """

    fraction_right: float | None
    interval: SamplingInterval
    depth_bin: int
    probability_bin: int


def binomial_interval(successes: int, samples: int) -> SamplingInterval:
    """
    Estimate a binomial proportion with an exact Clopper-Pearson interval, including all-success and zero-success samples.

    Args:
        successes (int): Independent drops with the selected binary outcome.
        samples (int): Total independent drops; zero produces unavailable bounds.

    Returns:
        SamplingInterval: Pointwise 95 percent confidence interval for the cohort proportion.

    Raises:
        ValueError: If counts are not ordered nonnegative integers.
    """
    if type(successes) is not int or type(samples) is not int or not 0 <= successes <= samples:
        raise ValueError("Use integer success and independent-drop counts with 0 <= successes <= samples")
    if samples == 0:
        return SamplingInterval(None, None, 0, "unavailable: no independent drops")
    interval = binomtest(successes, samples).proportion_ci(confidence_level=0.95, method="exact")
    return SamplingInterval(float(interval.low), float(interval.high), samples, "exact-binomial-95")


def mean_interval(values: tuple[float, ...], *, seed: int = 7, samples: int = 1000) -> SamplingInterval:
    """
    Bootstrap an independent-drop mean with explicit replay inputs and bounded temporary arrays.

    Args:
        values (tuple[float, ...]): One finite measurement per independent drop.
        seed (int): Explicit NumPy generator seed.
        samples (int): Percentile-bootstrap replicate count, from 100 through 10000.

    Returns:
        SamplingInterval: Pointwise 95 percent percentile interval; unavailable with fewer than two drops.

    Raises:
        ValueError: If measurements, seed or replicate count exceed the supported domain.
    """
    if (
        len(values) > 10000
        or any(not math.isfinite(value) for value in values)
        or type(seed) is not int
        or not 0 <= seed < 2**32
        or type(samples) is not int
        or not 100 <= samples <= 10000
    ):
        raise ValueError("Use finite independent-drop measurements and bounded explicit bootstrap settings")
    if len(values) < 2:
        return SamplingInterval(None, None, len(values), "unavailable: fewer than two independent drops")
    random = np.random.default_rng(seed)
    data = np.asarray(values, dtype=np.float64)
    means: list[float] = []

    # Resample drops, never individual contacts or repeated forecast prefixes.
    for start in range(0, samples, 64):
        indices = random.integers(0, len(data), size=(min(64, samples - start), len(data)))
        means.extend(np.mean(data[indices], axis=1).tolist())
    lower, upper = np.quantile(means, (0.025, 0.975))
    return SamplingInterval(float(lower), float(upper), len(values), "independent-drop-percentile-bootstrap-95")


def _bin(value: float) -> int:
    """
    Map a finite unit-scale coordinate to one of ten fixed bands.

    Args:
        value (float): Finite depth or probability, with physical depth allowed slightly beyond the floor.

    Returns:
        int: Inclusive zero-through-nine band index.

    Raises:
        ValueError: If the coordinate is not finite.
    """
    if not math.isfinite(value):
        raise ValueError("Calibration coordinates must be finite")
    return min(9, max(0, int(math.floor(value * 10))))


def bounded_score_interval(
    values: tuple[float, ...], *, lower: float = 0.0, upper: float = 1.0, look_index: int | None = None
) -> SamplingInterval:
    """
    Bound average conditional score risk for prequential adaptive predictions with an explicit anytime union budget.

    Args:
        values (tuple[float, ...]): Chronological bounded scores, with each prediction fixed before its outcome.
        lower (float): Known per-score lower bound, zero for accuracy/Brier and minus one for paired differences.
        upper (float): Known per-score upper bound.
        look_index (int | None): Current sequential look; None uses sample count. A trailing window uses its full-series look index.

    Returns:
        SamplingInterval: Hoeffding-Azuma bounds spending 0.05 / (look * (look + 1)) error per look.
            They target average conditional expected score, allow adaptive predictors, and are simultaneous over looks for one curve.
            They are not simultaneous across different methods/metrics and do not estimate future policy-retraining variability.

    Raises:
        ValueError: If scores, known range or sequential-look ownership is invalid.
    """
    count = len(values)
    look = count if look_index is None else look_index
    if (
        count > 10000
        or not math.isfinite(lower)
        or not math.isfinite(upper)
        or lower >= upper
        or any(not math.isfinite(value) or not lower <= value <= upper for value in values)
        or type(look) is not int
        or not count <= look <= 1000000
    ):
        raise ValueError("Use chronologically committed bounded scores and a valid current sequential look")
    if not count:
        return SamplingInterval(None, None, 0, "unavailable: no committed scores")
    radius = (upper - lower) * math.sqrt(math.log(40 * look * (look + 1)) / (2 * count))
    center = math.fsum(values) / count
    return SamplingInterval(max(lower, center - radius), min(upper, center + radius), count, f"anytime-hoeffding-azuma-95; look={look}")


def calibration_band(
    reference: tuple[CalibrationObservation, ...], points: tuple[ProbabilityPoint, ...], *, exclude_round: str
) -> tuple[CalibrationEstimate, ...]:
    """
    Compare fixed-model probabilities with held-out outcome frequencies in predeclared depth/probability strata.

    Args:
        reference (tuple[CalibrationObservation, ...]): Already training-excluded predictions and later labels.
            Only each drop's first observed prediction in each tenth-depth band contributes.
        points (tuple[ProbabilityPoint, ...]): Plotted predictions, preserved without replacing their original probabilities.
        exclude_round (str): Plotted drop identity, excluded from every calibration count.

    Returns:
        tuple[CalibrationEstimate, ...]: Exact pointwise frequency intervals in tenth-width probability/depth bins.
            Empty strata remain unavailable. These retrospective cohort intervals are not per-drop probability guarantees.

    Raises:
        ValueError: If probabilities or repeated outcome labels are invalid.
    """
    selected: dict[tuple[str, int], CalibrationObservation] = {}
    outcomes: dict[str, bool] = {}

    # Select by frame before probability grouping so repeated bounces cannot inflate a calibration cell.
    for item in sorted(reference, key=lambda value: (value.round_id, value.frame)):
        if not math.isfinite(item.probability_right) or not 0 <= item.probability_right <= 1:
            raise ValueError("Calibration probabilities must be finite and between zero and one")
        if item.round_id in outcomes and outcomes[item.round_id] != item.outcome_right:
            raise ValueError("An independent calibration drop cannot have conflicting outcomes")
        outcomes[item.round_id] = item.outcome_right
        if item.round_id != exclude_round:
            selected.setdefault((item.round_id, _bin(item.depth)), item)
    cells: dict[tuple[int, int], list[bool]] = {}
    for item in selected.values():
        cells.setdefault((_bin(item.depth), _bin(item.probability_right)), []).append(item.outcome_right)
    estimates = []
    for point in points:
        if not math.isfinite(point.probability_right) or not 0 <= point.probability_right <= 1:
            raise ValueError("Plotted probabilities must be finite and between zero and one")
        key = (_bin(point.depth), _bin(point.probability_right))
        values = cells.get(key, [])
        successes = sum(values)
        interval = binomial_interval(successes, len(values))
        estimates.append(CalibrationEstimate(successes / len(values) if values else None, interval, *key))
    return tuple(estimates)
