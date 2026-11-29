"""
Calculate the exact empirical binary Brier decomposition.
"""

from __future__ import annotations

import math
from collections import defaultdict

from bouncemarket.studies.brier.records import BrierComponents, ScoredForecast

__all__ = ["decompose_brier"]


_REFERENCE = "https://doi.org/10.1175/2007WAF2006116.1"


def decompose_brier(forecasts: tuple[ScoredForecast, ...], *, probability_decimals: int | None = None) -> BrierComponents:
    """
    Calculate BS = reliability - resolution + uncertainty using equal-probability groups.

    Args:
        forecasts (tuple[ScoredForecast, ...]): One forecast per independently settled drop at one cutoff.
        probability_decimals (int | None): Optional zero-to-six decimal rounding applied before grouping and scoring.

    Returns:
        BrierComponents: Exact finite-sample terms, original score, and probability-group counts.

    Raises:
        ValueError: If evidence is empty, round identities repeat, or rounding is invalid.
    """
    if not forecasts or len({item.round_id for item in forecasts}) != len(forecasts):
        raise ValueError("Decomposition requires one forecast per independent drop and at least one drop")
    if probability_decimals is not None and (type(probability_decimals) is not int or not 0 <= probability_decimals <= 6):
        raise ValueError("Probability decimals must be omitted or an integer from zero through six")

    # Equal issued probabilities make the three-term identity exact. Optional
    # rounding changes the scored forecast explicitly, rather than hiding bin residuals.
    groups: dict[float, list[int]] = defaultdict(list)
    probabilities = []
    for item in forecasts:
        probability = item.probability_right if probability_decimals is None else round(item.probability_right, probability_decimals)
        probabilities.append(probability)
        groups[probability].append(item.outcome)
    count = len(forecasts)
    base_rate = math.fsum(item.outcome for item in forecasts) / count
    reliability = math.fsum(len(values) * (probability - math.fsum(values) / len(values)) ** 2 for probability, values in groups.items())
    resolution = math.fsum(len(values) * (math.fsum(values) / len(values) - base_rate) ** 2 for values in groups.values())
    return BrierComponents(
        count,
        len(groups),
        sum(len(values) == 1 for values in groups.values()),
        reliability / count,
        resolution / count,
        base_rate * (1 - base_rate),
        math.fsum((probability - item.outcome) ** 2 for probability, item in zip(probabilities, forecasts, strict=True)) / count,
        math.fsum((item.probability_right - item.outcome) ** 2 for item in forecasts) / count,
    )
