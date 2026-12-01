"""
Verify worker control envelopes admit the supported packaged cohort without initializing training or account state.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from attrs import asdict, evolve
from bouncemarket.cli import online_worker
from bouncemarket.learning.limits import MAX_TRAINING_REQUEST_BYTES
from bouncemarket.learning.online_worker import TrainingRequest, encode_training_request


def test_worker_reader_admits_a_packaged_size_control_envelope(tmp_path: Path) -> None:
    """
    Exercise the actual reader with the promoted model's cohort shape and realistic bounded local path lengths.

    Args:
        tmp_path (Path): Owned synthetic request destination, with no data loading or accelerator work.

    Returns:
        None: A control envelope above the former one-MiB limit preserves every fitting, validation and anchor reference.
    """
    root = "/synthetic/benchmark-learning/" + "s" * 90
    request = TrainingRequest(
        tuple(f"{root}/round-{index:06d}.json" for index in range(5635)),
        tuple(f"{root}/validation-{index:06d}.json" for index in range(1875)),
        f"{root}/incumbent.json",
        f"{root}/candidate.json",
        f"{root}/result.json",
        "cpu",
        200,
        anchors=tuple(f"synthetic-anchor-{index:06d}-" + "a" * 40 for index in range(5625)),
    )
    payload = (json.dumps(asdict(request), indent=2) + "\n").encode()
    assert len(payload) > 1024 * 1024
    path = tmp_path / "request.json"
    path.write_bytes(payload)
    assert online_worker._load_request(path) == request
    assert encode_training_request(request) == payload


def test_worker_control_envelopes_remain_bounded_on_both_sides(tmp_path: Path) -> None:
    """
    Reject oversized producer data and reader input before source files or accelerators are opened.

    Args:
        tmp_path (Path): Owned malformed input, independent of any live request or account.

    Returns:
        None: Writer and reader preserve the same finite limit while normal tiny requests remain compatible.
    """
    request = TrainingRequest(("training",) * 4, ("validation",), "incumbent", "candidate", "result", "cpu", 1)
    oversized = evolve(request, incumbent="x" * MAX_TRAINING_REQUEST_BYTES)
    with pytest.raises(ValueError, match="four-MiB control budget"):
        encode_training_request(oversized)
    path = tmp_path / "oversized.json"
    path.write_bytes(b" " * (MAX_TRAINING_REQUEST_BYTES + 1))
    with pytest.raises(ValueError, match="four-MiB control budget"):
        online_worker._load_request(path)
