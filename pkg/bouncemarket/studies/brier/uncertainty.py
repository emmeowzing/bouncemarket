"""
Bootstrap empirical Brier components jointly using independent drops rather than repeated forecast prefixes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.studies.brier.records import BrierPointIntervals
from bouncemarket.studies.uncertainty import SamplingInterval

if TYPE_CHECKING:
    from bouncemarket.studies.brier.records import BrierPoint

__all__ = ["component_intervals"]


def component_intervals(point: BrierPoint, *, probability_decimals: int | None, seed: int = 7, samples: int = 1000) -> BrierPointIntervals:
    """
    Resample each matched-time cohort jointly and recompute the exact equal-probability decomposition in every replicate.

    Args:
        point (BrierPoint): Original components and actual one-per-drop selected forecasts.
        probability_decimals (int | None): Original explicit probability-rounding rule, preserved before grouping.
        seed (int): Explicit independent-drop resampling seed, shared between methods for the same ordered cohort.
        samples (int): Fixed percentile-bootstrap replicate count from 100 through 10000.

    Returns:
        BrierPointIntervals: Pointwise 95 percent sampling intervals, or explicit unavailability for legacy/single-drop evidence.
            The identity holds within each joint replicate; marginal interval endpoints cannot be combined as an identity.

    Raises:
        ValueError: If forecast ownership, rounding or bounded resampling settings are invalid.
    """
    records = point.forecasts
    if (
        not 100 <= samples <= 10000
        or not 0 <= seed < 2**32
        or len(records) > 10000
        or len({item.round_id for item in records}) != len(records)
        or probability_decimals is not None
        and (type(probability_decimals) is not int or not 0 <= probability_decimals <= 6)
        or records
        and len(records) != point.components.rounds
    ):
        raise ValueError("Use one actual forecast per drop and bounded explicit Brier bootstrap settings")
    if len(records) < 2:
        unavailable = SamplingInterval(None, None, len(records), "unavailable: legacy forecasts absent or fewer than two drops")
        return BrierPointIntervals(point.seconds, unavailable, unavailable, unavailable, unavailable)
    probabilities = np.asarray(
        [
            item.probability_right if probability_decimals is None else round(item.probability_right, probability_decimals)
            for item in records
        ]
    )
    outcomes = np.asarray([item.outcome for item in records], dtype=np.float64)
    count = len(records)
    random = np.random.default_rng(seed)
    replicates = np.empty((samples, 4), dtype=np.float64)

    # Limit temporary arrays to 64 cohorts. Duplicated bootstrap draws retain their multiplicity within probability groups.
    for start in range(0, samples, 64):
        indices = random.integers(0, count, size=(min(64, samples - start), count))
        probability, truth = probabilities[indices], outcomes[indices]
        rate = np.mean(truth, axis=1)
        reliability = np.zeros(len(indices))
        resolution = np.zeros(len(indices))
        for value in np.unique(probabilities):
            selected = probability == value
            sizes = np.sum(selected, axis=1)
            successes = np.sum(selected * truth, axis=1)
            fraction = np.divide(successes, sizes, out=np.zeros_like(successes), where=sizes > 0)
            reliability += sizes / count * (value - fraction) ** 2
            resolution += sizes / count * (fraction - rate) ** 2
        uncertainty = rate * (1 - rate)
        brier = np.mean((probability - truth) ** 2, axis=1)
        if not np.allclose(reliability - resolution + uncertainty, brier, rtol=0, atol=1e-12):
            raise ValueError("Joint Brier bootstrap violated its empirical decomposition identity")
        replicates[start : start + len(indices)] = np.column_stack((reliability, resolution, uncertainty, brier))
    endpoints = np.quantile(replicates, (0.025, 0.975), axis=0)
    intervals = tuple(
        SamplingInterval(float(lower), float(upper), count, "independent-drop-joint-percentile-bootstrap-95")
        for lower, upper in endpoints.T
    )
    return BrierPointIntervals(point.seconds, *intervals)
