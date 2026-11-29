"""
Compute bounded paired intervals while keeping independent drops as the resampling unit.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["paired_interval"]


def paired_interval(values: tuple[float, ...], *, seed: int, samples: int) -> tuple[float, float] | None:
    """
    Bootstrap a mean paired difference with explicit randomness and bounded temporary arrays.

    Args:
        values (tuple[float, ...]): One matched difference per independent drop at one fixed cutoff.
        seed (int): Explicit NumPy generator seed.
        samples (int): Predeclared bootstrap replicate count.

    Returns:
        tuple[float, float] | None: Percentile 95% interval, or None with fewer than two independent pairs.

    Raises:
        ValueError: If differences, seed or replicate count are outside the bounded domain.
    """
    if len(values) > 10000 or any(not math.isfinite(value) for value in values) or not 0 <= seed < 2**32 or not 100 <= samples <= 10000:
        raise ValueError("Use finite independent-drop differences and bounded explicit bootstrap settings")
    if len(values) < 2:
        return None
    random = np.random.default_rng(seed)
    data = np.asarray(values, dtype=np.float64)
    means = []
    for start in range(0, samples, 64):
        indices = random.integers(0, len(data), size=(min(64, samples - start), len(data)))
        means.extend(np.mean(data[indices], axis=1).tolist())
    lower, upper = np.quantile(means, (0.025, 0.975))
    return float(lower), float(upper)
