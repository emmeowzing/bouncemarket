"""
Align fixed methods causally on one common drop cohort and interval.
"""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_right
from collections import defaultdict
from itertools import pairwise

import cattrs

from bouncemarket.studies.brier.decomposition import decompose_brier
from bouncemarket.studies.brier.records import BrierCurve, BrierPoint, BrierStudy, ForecastSeries, ScoredForecast

__all__ = ["time_decomposition"]


def time_decomposition(
    series: tuple[ForecastSeries, ...], *, time_step: float = 0.25, probability_decimals: int | None = None
) -> BrierStudy:
    """
    Compare the latest available forecast per drop over a fixed shared cohort and interval.

    Args:
        series (tuple[ForecastSeries, ...]): Fixed methods with settled prefix forecasts.
        time_step (float): Finite positive checkpoint spacing; output is bounded to ten thousand checkpoints.
        probability_decimals (int | None): Optional explicit rounding before decomposition.

    Returns:
        BrierStudy: Matched causal curves, or an explicit empty-cohort/interval result.

    Raises:
        ValueError: If labels, forecast ordering/results, spacing, or checkpoint count are invalid.
    """
    if (
        not series
        or len({item.label for item in series}) != len(series)
        or any(not 1 <= len(item.label) <= 80 for item in series)
        or type(time_step) not in (int, float)
        or not math.isfinite(time_step)
        or time_step <= 0
        or probability_decimals is not None
        and (type(probability_decimals) is not int or not 0 <= probability_decimals <= 6)
    ):
        raise ValueError("Use unique short method labels, positive finite time spacing, and zero-to-six optional probability decimals")
    indexed: list[dict[str, tuple[ScoredForecast, ...]]] = []
    for method in series:
        members: dict[str, list[ScoredForecast]] = defaultdict(list)
        for item in method.forecasts:
            members[item.round_id].append(item)
        ordered = {key: tuple(sorted(values, key=lambda item: item.seconds)) for key, values in members.items()}
        for values in ordered.values():
            if len({item.outcome for item in values}) != 1 or any(
                left.seconds >= right.seconds or left.frame >= right.frame for left, right in pairwise(values)
            ):
                raise ValueError("Each drop requires a consistent result and strictly increasing forecast times and frames")
        indexed.append(ordered)
    common = tuple(sorted(set.intersection(*(set(method) for method in indexed))))
    if not common:
        return BrierStudy((), probability_decimals, time_step, (), "No independently settled drops are shared by every method")
    if any(len({method[key][0].outcome for method in indexed}) != 1 for key in common):
        raise ValueError("Methods must use identical outcomes for the same captured drops")

    # The fixed interval ends at the earliest last issued forecast. This avoids
    # extrapolating a completed drop or changing the outcome mix along the curve.
    start = max(method[key][0].seconds for method in indexed for key in common)
    stop = min(method[key][-1].seconds for method in indexed for key in common)
    if stop < start:
        return BrierStudy(common, probability_decimals, time_step, (), "The shared drops have no overlapping issued-forecast interval")
    span_steps = (stop - start) / time_step
    if not math.isfinite(span_steps) or span_steps > 9998:
        raise ValueError("Use a larger time step to retain at most ten thousand shared checkpoints")
    checkpoints = tuple(sorted({min(stop, start + index * time_step) for index in range(math.floor(span_steps) + 1)} | {stop}))
    curves = []
    for method, records in zip(series, indexed, strict=True):
        times = {key: tuple(item.seconds for item in records[key]) for key in common}
        points = []
        for cutoff in checkpoints:
            selected = tuple(records[key][bisect_right(times[key], cutoff) - 1] for key in common)
            points.append(
                BrierPoint(
                    cutoff,
                    decompose_brier(selected, probability_decimals=probability_decimals),
                    tuple(item.frame for item in selected),
                    max(cutoff - item.seconds for item in selected),
                    selected,
                )
            )
        encoded = json.dumps(cattrs.unstructure(method.forecasts), sort_keys=True, allow_nan=False).encode()
        curves.append(BrierCurve(method.label, method.mode, hashlib.sha256(encoded).hexdigest(), tuple(points)))
    return BrierStudy(common, probability_decimals, time_step, tuple(curves))
