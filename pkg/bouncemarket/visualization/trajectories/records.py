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

__all__ = ["TrajectoryPlotData", "SpinEvidence"]


@frozen
class SpinEvidence:
    """
    Distinguish candidate angular state from unavailable observed rotation.

    Attributes:
        measured (bool): False for position-only captures, whose rotation is unavailable.
        units (str): Angular velocity unit used by Pymunk and the exported series.
        initial_radians_per_second (float): Explicit candidate assumption at its restart frame.
        maximum_absolute_radians_per_second (float): Peak modeled angular speed over this bounded trace.
        start_frame (int): Original round frame at which the candidate trace begins.
        series (str): Study-relative CSV retaining every modeled angular-velocity sample.
    """

    measured: bool
    units: str
    initial_radians_per_second: float
    maximum_absolute_radians_per_second: float
    start_frame: int
    series: str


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
