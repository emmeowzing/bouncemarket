"""
Publish scored live observations while retaining their original report shape.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from pathlib import Path

import cattrs

from bouncemarket.studies.live.records import LiveEvaluation, OnlinePrediction
from bouncemarket.trajectories.records import Trajectory

__all__ = ["write_report"]

_LOGGER = logging.getLogger(__name__)


def write_report(
    evaluation: LiveEvaluation,
    predictions: tuple[OnlinePrediction, ...],
    completed: Mapping[str, Trajectory],
    output: Path,
    *,
    training_contract: str,
    artifacts: dict[str, str],
) -> dict[str, object]:
    """
    Exclusively save the existing online JSON contract with partial evidence retained.

    Args:
        evaluation (LiveEvaluation): Previously scored unseen observations.
        predictions (tuple[OnlinePrediction, ...]): All committed predictions, including unsettled or excluded observations.
        completed (Mapping[str, Trajectory]): All independently completed drops.
        output (Path): Owned session directory for the new online-evaluation.json.
        training_contract (str): Model training-motion binding version.
        artifacts (dict[str, str]): Already produced live figure digests.

    Returns:
        dict[str, object]: Original small-sample report fields and publication evidence.
    """
    report: dict[str, object] = {
        "complete_rounds": len(completed),
        "unseen_rounds": len(evaluation.eligible),
        "training_overlap_excluded": len(completed) - len(evaluation.eligible),
        "training_motion_binding": training_contract,
        "eligible_round_ids": sorted(evaluation.eligible),
        "committed_predictions": len(predictions),
        "scored_predictions": len(evaluation.predictions),
        "accuracy": evaluation.accuracy,
        "brier_score": evaluation.brier_score,
        "by_depth": cattrs.unstructure(list(evaluation.by_depth)),
        "predictions": cattrs.unstructure(list(predictions)),
        "settlements": {key: item.outcome for key, item in completed.items()},
        "artifacts": artifacts,
        "scope": (
            "Online predictions committed before settlement; prefix scores share drops. "
            "Two or three drops provide limited accuracy evidence."
        ),
        "depth_measurement": "First actually received prediction at or beyond each threshold, one per independently settled unseen drop",
    }
    with (output / "online-evaluation.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    _LOGGER.info("Scored %d online predictions from %d unseen complete live drops", len(evaluation.predictions), len(evaluation.eligible))
    return report
