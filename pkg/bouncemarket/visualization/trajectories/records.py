"""
Pass explicit measurements and candidate predictions to independent trajectory charts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from attrs import frozen

from bouncemarket.physics.calibration.records import Calibration, Impact
from bouncemarket.physics.records import Trace
from bouncemarket.trajectories.records import Trajectory

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["TrajectoryPlotData"]


@frozen
class TrajectoryPlotData:
    """
    Own one prepared round's rendering inputs without collecting or fitting in charts.

    Attributes:
        trajectory (Trajectory): Independently completed measured drop.
        model (Calibration): Already selected candidate force fit and its provenance.
        motion (NDArray[np.float64]): Prepared frame-aligned positions and derivatives.
        impacts (tuple[Impact, ...]): Inferred measured contacts with uncertainty.
        residuals (NDArray[np.float64]): Prepared collision-free one-step residuals.
        prediction (Trace): Candidate physical trace from the selected initial prefix.
        palette (dict[str, str]): Owned packaged palette roles.
        quantization (float): Explicit measurement rounding assumption in pixels.
        prediction_start_frame (int): Original round frame anchoring the candidate trace's initial state.
        rounding_radius (NDArray[np.float64] | None): Prepared measured-motion rounding radii; None lets a chart derive them.
    """

    trajectory: Trajectory
    model: Calibration
    motion: NDArray[np.float64]
    impacts: tuple[Impact, ...]
    residuals: NDArray[np.float64]
    prediction: Trace
    palette: dict[str, str]
    quantization: float
    prediction_start_frame: int = 2
    rounding_radius: NDArray[np.float64] | None = None
