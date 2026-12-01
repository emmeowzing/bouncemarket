"""
Own argument parsing and cancellation for one isolated live-training batch.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
from pathlib import Path
from threading import Event

import cattrs

from bouncemarket.learning.limits import MAX_TRAINING_REQUEST_BYTES
from bouncemarket.learning.online_worker import TrainingRequest, run_request
from bouncemarket.trajectories.serialization import record_converter

__all__ = ["main"]

_LOGGER = logging.getLogger(__name__)


def _load_request(path: Path) -> TrainingRequest:
    """
    Load one bounded worker contract with strict scalar conversion.

    Args:
        path (Path): Explicit immutable local request JSON.

    Returns:
        TrainingRequest: Validated typed fields for the worker's workload admission.

    Raises:
        ValueError: If the source is oversized or its fields violate the declared contract.
    """
    with path.open("rb") as stream:
        data = stream.read(MAX_TRAINING_REQUEST_BYTES + 1)
    if len(data) > MAX_TRAINING_REQUEST_BYTES:
        _LOGGER.error("Rejected online training request: control envelope exceeds %d bytes", MAX_TRAINING_REQUEST_BYTES)
        raise ValueError("Online training request exceeds the four-MiB control budget")
    try:
        return record_converter().structure(json.loads(data), TrainingRequest)
    except cattrs.ClassValidationError as error:
        _LOGGER.error("Rejected online training request: control fields violate the declared schema")
        raise ValueError("Invalid online training request") from error


def main() -> int:
    """
    Own a one-shot local worker, diagnostics and cooperative termination.

    Returns:
        int: Zero on completed publication, 130 on cancellation or two on a reported worker failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    _LOGGER.info("Starting one-shot local training worker")
    stopped = Event()
    signal.signal(signal.SIGTERM, lambda signum, frame: stopped.set())
    signal.signal(signal.SIGINT, lambda signum, frame: stopped.set())
    try:
        request = _load_request(arguments.request)
        run_request(request, stopped)
    except InterruptedError:
        _LOGGER.info("Cancelled isolated trainer before candidate admission")
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        _LOGGER.error("Isolated trainer failed (%s); incumbent remains active", type(error).__name__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
