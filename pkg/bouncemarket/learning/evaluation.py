"""
Score fixed models while excluding known training identities and motion.
"""

from __future__ import annotations

import numpy as np
import torch

from bouncemarket.learning.examples import _rows
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.network import PathClassifier
from bouncemarket.trajectories.records import Trajectory

__all__ = ["evaluate_model"]


def evaluate_model(
    model: PathClassifier,
    rounds: tuple[Trajectory, ...],
    training_ids: tuple[str, ...],
    *,
    include_training: bool = False,
) -> dict[str, object]:
    """
    Evaluate only complete examples that were not used to train this model.

    Args:
        model (PathClassifier): Trained prefix classifier on its selected backend.
        rounds (tuple[Trajectory, ...]): Candidate historical or newly collected examples.
        training_ids (tuple[str, ...]): Exact round identities used for fitting.
        include_training (bool): Explicitly score the supplied partition for a labeled resubstitution study.

    Returns:
        dict[str, object]: Held-out metrics and per-round play-by-play probabilities.

    Raises:
        ValueError: If no complete unseen round is available.
    """
    held_out = tuple(
        trajectory
        for trajectory in rounds
        if trajectory.complete
        and (
            include_training
            or (trajectory.round_id not in training_ids and motion_fingerprint(trajectory) not in model.training_fingerprints)
        )
    )
    if not held_out:
        raise ValueError("Evaluation requires complete rounds excluded from training")
    features, labels = _rows(held_out, model.specification)
    with torch.inference_mode():
        probability = torch.sigmoid(model.forward(torch.tensor(features, device=model.output_bias.device))).cpu().numpy()
    predictions = []
    for trajectory in held_out:
        predictions.append(
            {
                "round_id": trajectory.round_id,
                "outcome": trajectory.outcome,
                "prefixes": [
                    {"frame": frame, "probability_right": predict_probability(model, trajectory, frame)}
                    for frame in sorted({max(2, int((len(trajectory.samples) - 1) * fraction)) for fraction in (0.1, 0.25, 0.5, 0.75, 0.9)})
                ],
            }
        )
    return {
        "rounds": len(held_out),
        "prefixes": len(labels),
        "training_overlap": any(
            trajectory.round_id in training_ids or motion_fingerprint(trajectory) in model.training_fingerprints for trajectory in held_out
        ),
        "evaluation_scope": "supplied partition; may include training data" if include_training else "unseen whole rounds",
        "training_motion_binding": model.training_fingerprint_contract,
        "source_counts": {
            source: sum(trajectory.source == source for trajectory in held_out) for source in ("live", "historical", "synthetic")
        },
        "round_ids": [trajectory.round_id for trajectory in held_out],
        "accuracy": float(np.mean((probability >= 0.5) == (labels >= 0.5))),
        "brier_score": float(np.mean((probability - labels) ** 2)),
        "classes_present": sorted({trajectory.outcome for trajectory in held_out if trajectory.outcome is not None}),
        "play_by_play": predictions,
    }
