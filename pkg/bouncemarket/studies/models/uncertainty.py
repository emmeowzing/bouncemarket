"""
Bind fixed-model rounding sensitivity and training-excluded calibration evidence to displayed probability traces.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, motion_fingerprint
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.uncertainty import ProbabilityBounds, rounding_probability_bounds
from bouncemarket.studies.models.metrics import DEPTH_THRESHOLDS
from bouncemarket.studies.uncertainty import (
    CalibrationEstimate,
    CalibrationObservation,
    SamplingInterval,
    binomial_interval,
    calibration_band,
    mean_interval,
)

if TYPE_CHECKING:
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.studies.models.records import DepthPrediction, ProbabilityPoint
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["TraceUncertainty", "DepthBounds", "calibration_reference", "trace_uncertainty", "depth_bounds"]


@frozen
class DepthBounds:
    """
    Retain independent-drop sampling intervals beside unchanged depth scores.

    Attributes:
        depth (float): Predeclared first-crossing threshold.
        accuracy (SamplingInterval): Exact binomial 95 percent interval for classification accuracy.
        brier_score (SamplingInterval): Seeded independent-drop 95 percent percentile bootstrap for mean Brier error.
    """

    depth: float
    accuracy: SamplingInterval
    brier_score: SamplingInterval


@frozen
class TraceUncertainty:
    """
    Retain separately labeled uncertainty sources for one unchanged probability trace.

    Attributes:
        rounding (tuple[ProbabilityBounds, ...]): Conditional frozen-NN input-rounding boxes at each plotted frame.
        calibration (tuple[CalibrationEstimate, ...]): Retrospective held-out frequency intervals excluding this drop.
    """

    rounding: tuple[ProbabilityBounds, ...]
    calibration: tuple[CalibrationEstimate, ...]


def calibration_reference(
    model: PathClassifier, training_ids: tuple[str, ...], rounds: tuple[Trajectory, ...]
) -> tuple[CalibrationObservation, ...]:
    """
    Build one calibration observation per independent held-out drop and tenth-depth band.

    Args:
        model (PathClassifier): Frozen classifier; its recorded training motion is excluded.
        training_ids (tuple[str, ...]): Original training identities, also excluded independently of motion hashes.
        rounds (tuple[Trajectory, ...]): Retained complete real drops available for retrospective calibration.

    Returns:
        tuple[CalibrationObservation, ...]: Predictions at first observed band entries, without fitting or sampling future features.
            Synthetic examples are excluded from real calibration and repeated motion is counted once.
    """
    if model.training_fingerprint_contract != MOTION_FINGERPRINT_CONTRACT:
        return ()
    result = []
    seen: set[str] = set()
    for trajectory in rounds:
        fingerprint = motion_fingerprint(trajectory)
        if (
            not trajectory.complete
            or trajectory.outcome is None
            or trajectory.source == "synthetic"
            or trajectory.round_id in training_ids
            or fingerprint in model.training_fingerprints
            or fingerprint in seen
        ):
            continue
        seen.add(fingerprint)
        bands: set[int] = set()
        floor = trajectory.board.height - trajectory.board.ball_r

        # Later labels are used by the calibration estimator only; each network call still receives an explicit causal cutoff.
        for sample in trajectory.samples[2:]:
            depth = sample.y / floor
            band = min(9, max(0, int(depth * 10)))
            if band not in bands:
                bands.add(band)
                result.append(
                    CalibrationObservation(
                        trajectory.round_id,
                        sample.frame,
                        depth,
                        predict_probability(model, trajectory, sample.frame),
                        trajectory.outcome == "right",
                    )
                )
    return tuple(result)


def trace_uncertainty(
    model: PathClassifier,
    trajectory: Trajectory,
    points: tuple[ProbabilityPoint, ...],
    reference: tuple[CalibrationObservation, ...],
    *,
    quantization: float = 0.1,
) -> TraceUncertainty:
    """
    Quantify two distinct uncertainty sources without replacing the original model probabilities.

    Args:
        model (PathClassifier): Frozen classifier associated with every plotted point.
        trajectory (Trajectory): Caller-owned original trajectory.
        points (tuple[ProbabilityPoint, ...]): Unchanged probabilities and explicit prefix frames.
        reference (tuple[CalibrationObservation, ...]): Training-excluded real calibration evidence.
        quantization (float): Assumed full coordinate-rounding step in pixels.

    Returns:
        TraceUncertainty: Frame-aligned input-sensitivity and retrospective calibration evidence.
    """
    return TraceUncertainty(
        tuple(rounding_probability_bounds(model, trajectory, point.frame, quantization=quantization) for point in points),
        calibration_band(reference, points, exclude_round=trajectory.round_id),
    )


def depth_bounds(predictions: tuple[DepthPrediction, ...], *, seed: int = 7) -> tuple[DepthBounds, ...]:
    """
    Estimate score uncertainty using each independent drop once at every depth.

    Args:
        predictions (tuple[DepthPrediction, ...]): One observed first-crossing forecast per drop and depth.
        seed (int): Explicit bootstrap seed, offset by the fixed depth index.

    Returns:
        tuple[DepthBounds, ...]: Sampling intervals for the standard nine thresholds, preserving missing evidence.

    Raises:
        ValueError: If a drop is represented twice at one threshold.
    """
    if len({(item.round_id, item.depth) for item in predictions}) != len(predictions):
        raise ValueError("Depth intervals require one forecast per independent drop and threshold")
    result = []
    for index, depth in enumerate(DEPTH_THRESHOLDS):
        selected = tuple(item for item in predictions if item.depth == depth)
        correct = sum((item.probability_right >= 0.5) == item.outcome_right for item in selected)
        brier = tuple((item.probability_right - float(item.outcome_right)) ** 2 for item in selected)
        result.append(DepthBounds(depth, binomial_interval(correct, len(selected)), mean_interval(brier, seed=(seed + index) % 2**32)))
    return tuple(result)
