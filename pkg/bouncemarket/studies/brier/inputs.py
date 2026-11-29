"""
Read bounded committed online forecast evidence with explicit exclusions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

if TYPE_CHECKING:
    from bouncemarket.studies.brier.records import ForecastSeries

__all__ = ["load_online_forecasts"]


def load_online_forecasts(path: Path, *, max_bytes: int, label: str = "Committed live NN") -> tuple[ForecastSeries, str]:
    """
    Project a bounded online report into strict scored records without rerunning the model.

    Args:
        path (Path): Existing online-evaluation JSON report.
        max_bytes (int): Positive source-byte budget.
        label (str): Plot label identifying the fixed online model.

    Returns:
        tuple[ForecastSeries, str]: Eligible committed forecasts and exact report-byte digest.

    Raises:
        ValueError: If input is oversized, malformed, or lacks IDs needed to exclude training overlap.
    """
    from bouncemarket.studies.brier.records import ForecastSeries, ScoredForecast
    from bouncemarket.trajectories.serialization import record_converter

    if max_bytes < 1:
        raise ValueError("Use a positive source-byte budget")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("Online forecast report exceeds the selected source-byte budget")
    try:
        payload: object = json.loads(data)
        if not isinstance(payload, dict):
            raise ValueError("Invalid report object")
        predictions = payload.get("predictions")
        settlements = payload.get("settlements")
        excluded = payload.get("training_overlap_excluded", 0)
        if (
            not isinstance(predictions, list)
            or not isinstance(settlements, dict)
            or type(excluded) is not int
            or excluded < 0
            or any(type(value) is not str or value not in ("left", "right") for value in settlements.values())
        ):
            raise ValueError("Invalid report fields")
        eligible = payload.get("eligible_round_ids")
        if eligible is None:
            if excluded:
                raise ValueError("Report omits eligible IDs for excluded training rounds")
            eligible = list(settlements)
        if (
            not isinstance(eligible, list)
            or any(type(key) is not str or key not in settlements for key in eligible)
            or len(set(eligible)) != len(eligible)
            or len(settlements) - len(eligible) != excluded
        ):
            raise ValueError("Invalid eligible round selection")
        selected = []
        eligible_ids = set(eligible)
        converter = record_converter()
        for observation in predictions:
            if not isinstance(observation, dict) or type(observation.get("round_id")) is not str:
                raise ValueError("Invalid prediction object")
            key = observation["round_id"]
            point = observation.get("point")
            if not isinstance(point, dict):
                raise ValueError("Invalid prediction point")
            if key not in eligible_ids:
                continue
            selected.append(
                converter.structure(
                    {
                        "round_id": key,
                        "frame": point.get("frame"),
                        "seconds": point.get("seconds"),
                        "probability_right": point.get("probability_right"),
                        "outcome": int(settlements[key] == "right"),
                    },
                    ScoredForecast,
                )
            )
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid online forecast report; preserve explicit eligible IDs when training overlap was excluded") from error
    return ForecastSeries(label, tuple(selected), "online_committed"), hashlib.sha256(data).hexdigest()
