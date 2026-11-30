"""
Load strict finite portable model weights and training provenance from JSON.
"""

from __future__ import annotations

import json
from importlib.resources import as_file, files
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np
import torch

from bouncemarket.learning.devices import resolve_device, selected_device
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT
from bouncemarket.learning.limits import MAX_MODEL_BYTES
from bouncemarket.learning.lineage import checkpoint_metadata, read_lineage
from bouncemarket.learning.network import LEGACY_NETWORK, NetworkSpec, PathClassifier
from bouncemarket.trajectories.serialization import record_converter

__all__ = ["load_model"]

if TYPE_CHECKING:
    from bouncemarket.learning.lineage import LineageSnapshot


def load_model(
    path: Path | None = None, *, device: str | None = None, lineage: LineageSnapshot | None = None
) -> tuple[PathClassifier, tuple[str, ...]]:
    """
    Validate portable JSON tensor shapes on CPU, then place the model on the requested device.

    Args:
        path (Path | None): Previously saved model JSON within the shared eight-MiB budget; None selects the packaged portable default.
        device (str | None): Explicit runtime backend, or None for the central process selection; JSON remains portable.
        lineage (LineageSnapshot | None): Already verified owner-issued prefix for a live adoption; None verifies the companion file.

    Returns:
        tuple[PathClassifier, tuple[str, ...]]: Device-resident model and its declared training-exclusion identities.

    Raises:
        ValueError: If metadata, keys, tensor shapes, or numerical values are invalid.
    """
    if path is None:
        with as_file(files("bouncemarket").joinpath("assets/default-model.json")) as default:
            return load_model(default, device=device, lineage=lineage)
    with path.open("rb") as stream:
        data = stream.read(MAX_MODEL_BYTES + 1)
    if len(data) > MAX_MODEL_BYTES:
        raise ValueError("Model exceeds the portable JSON byte budget")
    payload = json.loads(data)
    if (
        not isinstance(payload, dict)
        or type(payload.get("version")) is not int
        or payload.get("version") not in {1, 2, 3, 4}
        or payload.get("device") != "cpu"
        or payload.get("feature_contract") not in {"prefix-x-y-vx-vy-normalized-v1", "causal-prefix-polynomial-v2"}
        or not isinstance(payload.get("weights"), dict)
        or not isinstance(payload.get("training_rounds"), list)
        or any(not isinstance(value, str) for value in payload["training_rounds"])
    ):
        raise ValueError("Invalid CPU model metadata")
    specification = FeatureSpec()
    fingerprints: tuple[str, ...] = ()
    if payload["version"] in {2, 3, 4}:
        if payload["feature_contract"] != "causal-prefix-polynomial-v2" or "features" not in payload:
            raise ValueError("Invalid model feature contract")
        try:
            specification = record_converter().structure(payload["features"], FeatureSpec)
        except (ValueError, TypeError, cattrs.ClassValidationError) as error:
            raise ValueError("Invalid model feature specification") from error
        raw_fingerprints = payload.get("training_motion_sha256")
        if (
            not isinstance(raw_fingerprints, list)
            or len(raw_fingerprints) != len(payload["training_rounds"])
            or any(
                not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                for value in raw_fingerprints
            )
        ):
            raise ValueError("Invalid model training-motion fingerprints")
        fingerprints = tuple(raw_fingerprints)
    elif payload["feature_contract"] != "prefix-x-y-vx-vy-normalized-v1":
        raise ValueError("Invalid legacy model feature contract")
    network = LEGACY_NETWORK
    if payload["version"] in {3, 4}:
        try:
            network = record_converter().structure(payload.get("network"), NetworkSpec)
        except (ValueError, TypeError, cattrs.ClassValidationError) as error:
            raise ValueError("Invalid model network specification") from error
    model = PathClassifier(0, specification, network)
    model.training_fingerprints = fingerprints
    contract = payload.get("motion_fingerprint_contract", "legacy-json-motion-v1" if fingerprints else "unavailable")
    if (
        not isinstance(contract, str)
        or contract not in {MOTION_FINGERPRINT_CONTRACT, "legacy-json-motion-v1", "unavailable"}
        or (not fingerprints and contract != "unavailable")
    ):
        raise ValueError("Unsupported training-motion fingerprint contract")
    model.training_fingerprint_contract = contract
    identities = tuple(payload["training_rounds"])
    if payload["version"] == 4:
        checkpoint = checkpoint_metadata(payload.get("online"))
        snapshot = lineage if lineage is not None else read_lineage(path.parent, checkpoint.lineage)
        validation_ids = payload.get("test_rounds")
        if not isinstance(validation_ids, list) or any(type(value) is not str for value in validation_ids):
            raise ValueError("Online checkpoints require their fixed validation identities")
        if (
            snapshot.reference != checkpoint.lineage
            or contract != MOTION_FINGERPRINT_CONTRACT
            or tuple(item.round_id for item in checkpoint.training) != identities
            or tuple(item.round_id for item in checkpoint.validation) != tuple(validation_ids)
            or any(
                (entry := snapshot.entry(identity)) is None or entry.motion_sha256 != fingerprint
                for identity, fingerprint in zip(identities, fingerprints, strict=True)
            )
            or any(snapshot.entry(item.round_id) is not None for item in checkpoint.validation)
        ):
            raise ValueError("Online checkpoint fitting inputs differ from its frozen cumulative lineage")
        model.training_lineage = snapshot
        model.training_fingerprints = snapshot.fingerprints
        identities = snapshot.identities
    state: dict[str, torch.Tensor] = {}
    expected = model.state_dict()
    if set(payload["weights"]) != set(expected):
        raise ValueError("Model tensor keys differ from the supported classifier")
    for name, tensor in expected.items():
        try:
            raw_values = np.asarray(payload["weights"][name], dtype=object)
            if any(type(value) not in {int, float} for value in raw_values.flat):
                raise ValueError("Model weights must be JSON numbers")
            values = raw_values.astype(np.float32)
        except (ValueError, TypeError) as error:
            raise ValueError("Model contains invalid tensor values") from error
        if values.shape != tuple(tensor.shape) or not np.isfinite(values).all():
            raise ValueError("Model contains invalid tensor values or shapes")
        state[name] = torch.tensor(values, dtype=torch.float32, device="cpu")
    model.load_state_dict(state, strict=True)
    model.to(resolve_device(device) if device is not None else selected_device())
    model.eval()
    return model, identities
