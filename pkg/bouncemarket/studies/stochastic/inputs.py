"""
Build identical causal cutoffs for observed-position, estimated-velocity and temporal classifiers.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import TYPE_CHECKING, Literal

import numpy as np
from attrs import frozen

from bouncemarket.learning.examples import training_cutoffs
from bouncemarket.learning.features import FeatureSpec, prefix_features

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from bouncemarket.trajectories.records import Trajectory

__all__ = ["Cutoff", "cutoffs", "temporal_features", "input_matrix", "temporal_training_rows"]


@frozen
class Cutoff:
    """
    Name one independent drop's already observed physical checkpoint.

    Attributes:
        parent_id (str): Whole original drop identity.
        depth (float): Predeclared floor-depth fraction.
        frame (int): First observed frame reaching that threshold.
        outcome_right (bool): Later evaluation truth, excluded from feature construction.
    """

    parent_id: str
    depth: float
    frame: int
    outcome_right: bool


def cutoffs(rounds: tuple[Trajectory, ...], checkpoints: tuple[float, ...]) -> tuple[Cutoff, ...]:
    """
    Select the same observed frame for every model before constructing its inputs.

    Args:
        rounds (tuple[Trajectory, ...]): One explicit complete whole-drop partition.
        checkpoints (tuple[float, ...]): Ordered predeclared physical depths.

    Returns:
        tuple[Cutoff, ...]: Parent-major checkpoint records with one cutoff per drop/depth.

    Raises:
        ValueError: If a drop lacks an outcome or a common observed crossing.
    """
    result = []
    for trajectory in rounds:
        if not trajectory.complete or trajectory.outcome is None:
            raise ValueError("Causal input comparisons require complete whole drops with outcomes")
        for depth in checkpoints:
            floor = trajectory.board.height - trajectory.board.ball_r
            sample = next((sample for sample in trajectory.samples[2:] if sample.y >= depth * floor), None)
            if sample is None:
                raise ValueError("A declared checkpoint lacks a common observed crossing")
            result.append(Cutoff(trajectory.round_id, depth, sample.frame, trajectory.outcome == "right"))
    return tuple(result)


def temporal_features(trajectory: Trajectory, frame: int, length: int) -> NDArray[np.float32]:
    """
    Encode only trailing timestamped observations, with explicit left-padding masks.

    Args:
        trajectory (Trajectory): Original observed path, potentially retaining future evaluation data.
        frame (int): Exact final frame permitted to the model.
        length (int): Three through 64 trailing served frames.

    Returns:
        NDArray[np.float32]: Channels x/width, y/height, time relative to cutoff in seconds, and valid-observation mask.

    Raises:
        ValueError: If the window, exact cutoff or contiguous history is invalid.
    """
    if type(length) is not int or not 3 <= length <= 64:
        raise ValueError("Temporal inputs require a three-through-64-frame trailing window")
    end = bisect_right(trajectory.samples, frame, key=lambda sample: sample.frame)
    if not end or trajectory.samples[end - 1].frame != frame:
        raise ValueError("Temporal cutoff must be an observed frame")
    selected = trajectory.samples[max(0, end - length) : end]
    if any(right.frame != left.frame + 1 for left, right in zip(selected, selected[1:], strict=False)):
        raise ValueError("Temporal input history must be contiguous through the observed cutoff")

    # Masked zero padding precedes the first real observation; no future frame or true velocity enters any channel.
    result = np.zeros((4, length), dtype=np.float32)
    offset = length - len(selected)
    for index, sample in enumerate(selected, offset):
        result[:, index] = (
            sample.x / trajectory.board.width,
            sample.y / trajectory.board.height,
            (sample.frame - frame) / trajectory.fps,
            1.0,
        )
    return result


def input_matrix(
    method: Literal["position", "velocity", "temporal"],
    rounds: tuple[Trajectory, ...],
    selected: tuple[Cutoff, ...],
    history_frames: int,
) -> NDArray[np.float32]:
    """
    Project common cutoffs into one model's causal observed input contract.

    Args:
        method (Literal["position", "velocity", "temporal"]): Predeclared observed-input method.
        rounds (tuple[Trajectory, ...]): Explicit parent records for the selected partition.
        selected (tuple[Cutoff, ...]): Common cutoff identities without model-specific filtering.
        history_frames (int): Fixed temporal window, ignored by the two MLP feature contracts.

    Returns:
        NDArray[np.float32]: Rows of two/four normalized MLP features or four-channel temporal windows.

    Raises:
        ValueError: If the method or a cutoff owner is invalid.
    """
    if method not in {"position", "velocity", "temporal"}:
        raise ValueError("Choose a declared position, velocity or temporal input method")
    parents = {trajectory.round_id: trajectory for trajectory in rounds}
    if any(item.parent_id not in parents for item in selected):
        raise ValueError("Input cutoff owner is absent from this whole-drop partition")
    if method == "temporal":
        return np.asarray(
            [temporal_features(parents[item.parent_id], item.frame, history_frames) for item in selected], dtype=np.float32
        ).reshape(-1, 4, history_frames)
    specification = FeatureSpec(method, 3)
    return np.asarray([prefix_features(parents[item.parent_id], item.frame, specification) for item in selected], dtype=np.float32).reshape(
        -1, specification.dimensions
    )


def temporal_training_rows(rounds: tuple[Trajectory, ...], history_frames: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Reuse the MLP's exact five-prefix training selection after whole-drop assignment.

    Args:
        rounds (tuple[Trajectory, ...]): Explicit fitting-only complete parent drops.
        history_frames (int): Fixed trailing observed window.

    Returns:
        tuple[NDArray[np.float32], NDArray[np.float32]]: Causal temporal examples and one binary label per selected prefix.
    """
    features = []
    labels = []
    for trajectory in rounds:
        for frame in training_cutoffs(trajectory):
            features.append(temporal_features(trajectory, frame, history_frames))
            labels.append(float(trajectory.outcome == "right"))
    return np.asarray(features, dtype=np.float32).reshape(-1, 4, history_frames), np.asarray(labels, dtype=np.float32)
