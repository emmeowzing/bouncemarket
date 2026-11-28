"""
Load bounded physical calibration reports without executable serialization.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

if TYPE_CHECKING:
    from bouncemarket.physics.calibration.records import Calibration

__all__ = ["load_calibration"]


def load_calibration(path: Path) -> Calibration:
    """
    Read a bounded saved physical fit without accepting executable serialization.

    Args:
        path (Path): Fit JSON or study JSON containing a calibration object.

    Returns:
        Calibration: Strict finite candidate coefficients and training identities.

    Raises:
        ValueError: If the file is oversized or its calibration record is malformed.
    """
    from bouncemarket.physics.calibration.records import Calibration
    from bouncemarket.trajectories.serialization import record_converter

    with path.open("rb") as stream:
        data = stream.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Calibration report exceeds eight MiB")
    try:
        payload = json.loads(data)
        return record_converter().structure(payload.get("calibration", payload), Calibration)
    except (ValueError, TypeError, AttributeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid calibration report") from error
