"""
Draw explicit uncertainty sources without turning missing evidence into a zero-width error band.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from bouncemarket.visualization.style import theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from bouncemarket.learning.uncertainty import ProbabilityBounds
    from bouncemarket.studies.uncertainty import CalibrationEstimate

__all__ = ["draw_probability_bands", "draw_rounding_band"]


def draw_probability_bands(
    axis: Axes,
    times: tuple[float, ...],
    rounding: tuple[ProbabilityBounds, ...],
    calibration: tuple[CalibrationEstimate, ...],
    *,
    flip: bool = False,
    costs: tuple[float, ...] = (),
) -> None:
    """
    Overlay conditional rounding sensitivity and retrospective calibration-frequency intervals with distinct labels.

    Args:
        axis (Axes): Caller-owned probability or net-value axes.
        times (tuple[float, ...]): Ordered plotted cutoffs in seconds.
        rounding (tuple[ProbabilityBounds, ...]): Matching input-rounding intervals; empty when not retained.
        calibration (tuple[CalibrationEstimate, ...]): Matching held-out frequency intervals; empty when unavailable.
        flip (bool): Whether the plotted outcome is left rather than right.
        costs (tuple[float, ...]): Optional matching exact costs subtracted from both band endpoints.

    Returns:
        None: Adds labeled bands while leaving the original point-probability line unchanged.

    Raises:
        ValueError: If provided series do not share the plotted frame count.
    """
    count = len(times)
    if any(values and len(values) != count for values in (rounding, calibration, costs)):
        raise ValueError("Every uncertainty and cost series must match the plotted cutoffs")
    palette = theme()
    subtract = np.asarray(costs if costs else (0.0,) * count, dtype=np.float64)

    # A calibration cell estimates an outcome frequency, so its band can legitimately exclude the raw NN output.
    if calibration:
        low = np.asarray([item.interval.lower if item.interval.lower is not None else math.nan for item in calibration])
        high = np.asarray([item.interval.upper if item.interval.upper is not None else math.nan for item in calibration])
        if flip:
            low, high = 1 - high, 1 - low
        samples = [item.interval.samples for item in calibration if item.interval.samples]
        label = f"95% held-out calibration frequency (n={min(samples)}-{max(samples)})" if samples else "Held-out calibration unavailable"
        axis.fill_between(times, low - subtract, high - subtract, color=palette.foreground, alpha=0.13, label=label, zorder=1, step="mid")
        missing = np.asarray([item.interval.samples == 0 for item in calibration])
        if bool(missing.any()):
            axis.fill_between(
                times,
                -subtract,
                1 - subtract,
                where=missing,
                color=palette.grid,
                alpha=0.16,
                hatch="///",
                label="Calibration not estimated in unobserved strata",
                zorder=0,
            )
    if rounding:
        lower = np.asarray([item.lower for item in rounding])
        upper = np.asarray([item.upper for item in rounding])
        if flip:
            lower, upper = 1 - upper, 1 - lower
        axis.fill_between(
            times,
            lower - subtract,
            upper - subtract,
            color=palette.colors[2],
            alpha=0.3,
            edgecolor=palette.colors[2],
            linewidth=0.5,
            label=f"Fixed-NN rounding sensitivity ({rounding[0].quantization_pixels:g} px step)",
            zorder=2,
        )
    elif count:
        axis.plot([], [], color=palette.colors[2], linestyle=":", label="Rounding bounds unavailable without matching fixed NN")


def draw_rounding_band(
    axis: Axes,
    times: tuple[float, ...],
    values: tuple[float, ...],
    radius: tuple[float, ...],
    *,
    color: str,
    label: str = "Position-rounding sensitivity (0.1 px step)",
) -> None:
    """
    Display a measured-motion error radius with explicit physical units inherited from its axis.

    Args:
        axis (Axes): Caller-owned measured-motion axes.
        times (tuple[float, ...]): Matching measured times.
        values (tuple[float, ...]): Original measured component values.
        radius (tuple[float, ...]): Nonnegative matching error radii.
        color (str): Existing semantic series color.
        label (str): Explicit assumption and uncertainty-source label.

    Returns:
        None: Adds a measurement-rounding band without modifying any original values.

    Raises:
        ValueError: If series lengths or error radii are invalid.
    """
    if len(times) != len(values) or len(values) != len(radius) or any(not math.isfinite(value) or value < 0 for value in radius):
        raise ValueError("Use matching measured values and finite nonnegative error radii")
    center = np.asarray(values, dtype=np.float64)
    error = np.asarray(radius, dtype=np.float64)
    axis.fill_between(times, center - error, center + error, color=color, alpha=0.23, label=label)
