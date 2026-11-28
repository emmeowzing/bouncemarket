"""
Load and publish bounded trajectory JSON with strict scalar conversion.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import cattrs

from bouncemarket.storage import publish_bytes
from bouncemarket.trajectories.records import Trajectory

__all__ = ["load_trajectory", "record_converter", "save_trajectory"]

_LOGGER = logging.getLogger(__name__)


_MAX_BYTES = 8 * 1024 * 1024


def _strict_int(value: object, target: type[int]) -> int:
    """
    Reject coercible integer inputs during local record loading.

    Args:
        value (object): JSON value.
        target (type[int]): Converter target type.

    Returns:
        int: An actual JSON integer.

    Raises:
        ValueError: If the value is not an integer.
    """
    if type(value) is not int:
        raise ValueError("Expected an integer")
    return value


def _strict_float(value: object, target: type[float]) -> float:
    """
    Accept finite JSON numbers without string or boolean coercion.

    Args:
        value (object): JSON value.
        target (type[float]): Converter target type.

    Returns:
        float: A finite numerical value.

    Raises:
        ValueError: If the value is not a finite number.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


def _strict_bool(value: object, target: type[bool]) -> bool:
    """
    Reject truthiness coercion in lifecycle evidence.

    Args:
        value (object): JSON value.
        target (type[bool]): Converter target type.

    Returns:
        bool: An actual JSON boolean.

    Raises:
        ValueError: If the value is not a boolean.
    """
    if type(value) is not bool:
        raise ValueError("Expected a boolean")
    return value


def load_trajectory(path: Path) -> Trajectory:
    """
    Read one bounded local example with strict numerical conversion.

    Args:
        path (Path): Existing round JSON file.

    Returns:
        Trajectory: Validated immutable round data.

    Raises:
        ValueError: If the record is oversized, malformed, or violates a lifecycle invariant.
    """
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("Trajectory exceeds 8 MiB")
    converter = record_converter()
    try:
        trajectory = converter.structure(json.loads(data), Trajectory)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid stored trajectory; check its format and lifecycle evidence") from error
    _LOGGER.info("Loaded %s trajectory with %d frames", trajectory.source, len(trajectory.samples))
    return trajectory


def record_converter() -> cattrs.Converter:
    """
    Create the shared strict converter for persisted numerical and lifecycle records.

    Returns:
        cattrs.Converter: A fresh converter with strict finite numbers and actual booleans.
    """
    converter = cattrs.Converter(forbid_extra_keys=True)
    converter.register_structure_hook(int, _strict_int)
    converter.register_structure_hook(float, _strict_float)
    converter.register_structure_hook(bool, _strict_bool)
    return converter


def save_trajectory(trajectory: Trajectory, path: Path) -> str:
    """
    Save one new example exclusively without overwriting earlier evidence.

    Args:
        trajectory (Trajectory): Validated round to retain.
        path (Path): New JSON destination whose parent already exists.

    Returns:
        str: SHA-256 of the exact stored JSON bytes.

    Raises:
        ValueError: If the encoded example exceeds its readable format bound.
    """
    data = (json.dumps(cattrs.unstructure(trajectory), indent=2, allow_nan=False) + "\n").encode()
    if len(data) > _MAX_BYTES:
        raise ValueError("Encoded trajectory exceeds eight MiB")
    digest = publish_bytes(data, path)
    _LOGGER.info("Saved %s example with %d frames; complete=%s", trajectory.source, len(trajectory.samples), trajectory.complete)
    return digest
