"""
Evaluate resident position classifiers on projected observable coordinates in one bounded batch.
"""

from __future__ import annotations

import torch

from bouncemarket.game.board import Board
from bouncemarket.learning.kernels import right_probability
from bouncemarket.learning.network import PathClassifier
from bouncemarket.physics.opportunities import OpportunityProjection

__all__ = ["projected_probabilities"]


def projected_probabilities(model: PathClassifier, board: Board, projection: OpportunityProjection) -> tuple[tuple[float, ...], ...]:
    """
    Apply the unchanged outcome NN to rounded projected x/y without retraining or terminal labels.

    Args:
        model (PathClassifier): Resident position-only model; the caller retains exclusive training/adoption ownership.
        board (Board): Geometry defining the existing normalized feature contract.
        projection (OpportunityProjection): Only open-market future states, with one entry per requested member.

    Returns:
        tuple[tuple[float, ...], ...]: Right probabilities in original member/time order, including empty unresolved members.

    Raises:
        ValueError: If the model uses derivative inputs or produces invalid probabilities.
    """
    if model.specification.kind != "position":
        raise ValueError("Within-round timing requires a position-only outcome model")
    coordinates = [
        (round(state.x, 1) / board.width, round(state.y, 1) / board.height) for path in projection.paths for state in path.states
    ]
    if not coordinates:
        return tuple(() for _ in projection.paths)
    features = torch.tensor(coordinates, dtype=torch.float32, device=model.output_bias.device)
    with torch.inference_mode():
        values = right_probability(model.forward(features))
        if not bool(torch.isfinite(values).all()) or bool(((values < 0) | (values > 1)).any()):
            raise ValueError("Projected outcome probabilities must be finite and between zero and one")
        probabilities: list[float] = values.cpu().tolist()
    offset = 0
    result = []
    for path in projection.paths:
        count = len(path.states)
        result.append(tuple(probabilities[offset : offset + count]))
        offset += count
    return tuple(result)
