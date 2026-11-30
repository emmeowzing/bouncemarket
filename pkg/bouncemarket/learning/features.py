"""
Derive causal position, velocity, and acceleration features from one observed round prefix.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import TYPE_CHECKING, Literal

import numpy as np
from attrs import frozen

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bouncemarket.trajectories.records import Trajectory

__all__ = ["DEFAULT_FEATURE_SPEC", "FeatureSpec", "prefix_features"]


@frozen
class FeatureSpec:
    """
    Declare the model's observed inputs and causal derivative smoothing window.

    Attributes:
        kind (Literal["position", "velocity", "acceleration"]): Highest included derivative of position.
        window (int): Maximum consecutive prefix positions in a local quadratic fit.
    """

    kind: Literal["position", "velocity", "acceleration"] = "velocity"
    window: int = 3

    def __attrs_post_init__(self) -> None:
        """
        Reject unknown feature contracts and unbounded smoothing windows.

        Returns:
            None: Validates this immutable feature configuration.

        Raises:
            ValueError: If the feature kind or window is unsupported.
        """
        if self.kind not in {"position", "velocity", "acceleration"} or type(self.window) is not int or not 3 <= self.window <= 121:
            raise ValueError("Use position, velocity, or acceleration features and a 3-121 frame derivative window")

    @property
    def dimensions(self) -> int:
        """
        Return the fixed tensor width for this feature contract.

        Returns:
            int: Two, four, or six inputs in position/velocity/acceleration order.
        """
        return {"position": 2, "velocity": 4, "acceleration": 6}[self.kind]


# The active training default follows the packaged position model; FeatureSpec() retains the legacy velocity contract.
DEFAULT_FEATURE_SPEC = FeatureSpec("position", 3)


def prefix_features(trajectory: Trajectory, frame: int, specification: FeatureSpec) -> NDArray[np.float32]:
    """
    Fit derivatives using only contiguous measurements already available at the cutoff.

    Args:
        trajectory (Trajectory): One round, potentially retaining later evaluation truth.
        frame (int): Last frame the caller permits the model to observe.
        specification (FeatureSpec): Selected derivative order and trailing fit window.

    Returns:
        NDArray[np.float32]: Normalized x/y followed by optional vx/vy and ax/ay.

    Raises:
        ValueError: If the exact cutoff or three consecutive derivative samples are missing.
    """
    end = bisect_right(trajectory.samples, frame, key=lambda sample: sample.frame)
    if end == 0 or trajectory.samples[end - 1].frame != frame:
        raise ValueError("Feature cutoff must be a measured frame")
    scale = np.asarray((trajectory.board.width, trajectory.board.height), dtype=np.float64)
    current = trajectory.samples[end - 1]
    position = np.asarray((current.x, current.y), dtype=np.float64) / scale
    if specification.kind == "position":
        return position.astype(np.float32)

    # A trailing fit smooths measurement noise without borrowing a future frame or crossing a gap.
    selected = trajectory.samples[max(0, end - specification.window) : end]
    if len(selected) < 3 or any(right.frame != left.frame + 1 for left, right in zip(selected, selected[1:], strict=False)):
        raise ValueError("Derivative features require at least three contiguous observed prefix frames")
    times = np.asarray([(sample.frame - frame) / trajectory.fps for sample in selected], dtype=np.float64)
    positions = np.asarray([(sample.x, sample.y) for sample in selected], dtype=np.float64)
    coefficients = np.polynomial.polynomial.polyfit(times, positions - positions[-1], 2)
    velocity = coefficients[1] / scale
    values = np.concatenate((position, velocity))
    if specification.kind == "acceleration":
        values = np.concatenate((values, 2 * coefficients[2] / scale))
    return values.astype(np.float32)
