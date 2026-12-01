"""
Retain actual cascade parameter updates from a chronological saved-drop training replay.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import torch
from attrs import frozen

from bouncemarket.learning.examples import _rows
from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.learning.network import train_classifier
from bouncemarket.storage import publish_bytes
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["LayerState", "WeightSnapshot", "WeightHistory", "train_history", "read_history", "write_history"]

_LOGGER = logging.getLogger(__name__)
_MAX_HISTORY = 32 * 1024 * 1024
_CASCADE = (2, 32, 16, 8, 2, 1)


@frozen
class LayerState:
    """
    Preserve one affine layer in the model's source-neuron by destination-neuron orientation.

    Attributes:
        weights (tuple[tuple[float, ...], ...]): Finite matrix, with one row per source neuron.
        biases (tuple[float, ...]): Finite offset for each destination neuron.
    """

    weights: tuple[tuple[float, ...], ...]
    biases: tuple[float, ...]

    def __attrs_post_init__(self) -> None:
        """
        Reject empty, ragged, oversized or nonfinite affine tensors.

        Returns:
            None: Validates retained scalar values before rendering or reuse.

        Raises:
            ValueError: If the matrix and bias domains disagree.
        """
        if (
            not 1 <= len(self.weights) <= 32
            or not 1 <= len(self.biases) <= 32
            or any(len(row) != len(self.biases) for row in self.weights)
            or any(not math.isfinite(value) for row in self.weights for value in row)
            or any(not math.isfinite(value) for value in self.biases)
        ):
            raise ValueError("Weight history requires finite rectangular matrices and matching biases")


@frozen
class WeightSnapshot:
    """
    Bind one observed model state to the exact number of newly admitted training drops.

    Attributes:
        drop (int): Zero for the original frozen weights; otherwise the one-based replay admission.
        round_id (str): Empty initially, otherwise the newly admitted complete trajectory.
        training_drops (int): Original training count plus admissions so far.
        training_prefixes (int): Actual number of causal examples used for this fit.
        cross_entropy (float): Post-update mean training loss on the current growing cohort.
        layers (tuple[LayerState, ...]): Every learned connection and bias, without thresholding.
    """

    drop: int
    round_id: str
    training_drops: int
    training_prefixes: int
    cross_entropy: float
    layers: tuple[LayerState, ...]


@frozen
class WeightHistory:
    """
    Preserve replay controls, input identities and every real parameter checkpoint.

    Attributes:
        version (int): Supported snapshot format, currently one.
        source_revision (str): Exact committed implementation selected before training.
        recorded_at (str): Actual UTC run time supplied by the command boundary.
        initial_model_sha256 (str): Bytes of the untouched winning model.
        confirmation_report_sha256 (str): Original frozen comparison report, retained separately.
        input_sha256 (str): Ordered original-training and replay trajectory digest.
        original_ids (tuple[str, ...]): Original fitting cohort, pinned in every update.
        replay_ids (tuple[str, ...]): Complete recorded drops in original settlement order.
        validation_ids (tuple[str, ...]): Original validation cohort excluded from every fit.
        epochs_per_drop (int): Fixed full-cohort Adam iteration count per admitted drop.
        seed (int): Explicit private initialization seed, with initial tensors copied before fitting.
        torch_version (str): Executed tensor runtime version.
        snapshots (tuple[WeightSnapshot, ...]): Initial state followed by one state after every drop.
    """

    version: int
    source_revision: str
    recorded_at: str
    initial_model_sha256: str
    confirmation_report_sha256: str
    input_sha256: str
    original_ids: tuple[str, ...]
    replay_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    epochs_per_drop: int
    seed: int
    torch_version: str
    snapshots: tuple[WeightSnapshot, ...]

    def __attrs_post_init__(self) -> None:
        """
        Require complete chronological coverage and the same exact cascade shape in every snapshot.

        Returns:
            None: Validates the complete replay contract without fitting or inference.

        Raises:
            ValueError: If controls, source bindings, admission order or tensor shapes are inconsistent.
        """
        identities = (*self.original_ids, *self.replay_ids, *self.validation_ids)
        digests = (self.initial_model_sha256, self.confirmation_report_sha256, self.input_sha256)
        if (
            self.version != 1
            or len(self.source_revision) != 40
            or any(character not in "0123456789abcdef" for character in self.source_revision)
            or any(len(value) != 64 or any(character not in "0123456789abcdef" for character in value) for value in digests)
            or not self.recorded_at
            or not self.torch_version
            or not 1 <= self.epochs_per_drop <= 1000
            or not 0 <= self.seed <= 2**32 - 2
            or not 1 <= len(self.replay_ids) <= 100
            or not self.original_ids
            or len(set(identities)) != len(identities)
            or any(not identity for identity in identities)
            or len(self.snapshots) != len(self.replay_ids) + 1
        ):
            raise ValueError("Weight history needs bounded controls, unique cohorts and complete source bindings")

        # A saved frame can never claim weights from a future admission or silently omit a layer.
        for number, snapshot in enumerate(self.snapshots):
            if (
                snapshot.drop != number
                or snapshot.round_id != (self.replay_ids[number - 1] if number else "")
                or snapshot.training_drops != len(self.original_ids) + number
                or not snapshot.training_drops <= snapshot.training_prefixes <= 5 * snapshot.training_drops
                or not math.isfinite(snapshot.cross_entropy)
                or snapshot.cross_entropy < 0
                or len(snapshot.layers) != len(_CASCADE) - 1
                or any(
                    (len(layer.weights), len(layer.biases)) != (left, right)
                    for layer, left, right in zip(snapshot.layers, _CASCADE, _CASCADE[1:], strict=False)
                )
            ):
                raise ValueError("Weight snapshots must cover every chronological admission with exact cascade tensors")


def _snapshot(model: PathClassifier, rounds: tuple[Trajectory, ...], drop: int, round_id: str) -> WeightSnapshot:
    """
    Copy all learned affine values and calculate current-cohort training loss.

    Args:
        model (PathClassifier): Owned CPU research model in evaluation mode.
        rounds (tuple[Trajectory, ...]): Only original and already admitted training trajectories.
        drop (int): Newly admitted drop count.
        round_id (str): Current drop identity, or empty for the initial state.

    Returns:
        WeightSnapshot: Immutable scalar copies independent of later tensor mutation.
    """
    features, labels = _rows(rounds, model.specification)
    with torch.inference_mode():
        loss = float(torch.nn.functional.binary_cross_entropy_with_logits(model(torch.tensor(features)), torch.tensor(labels)).item())
    weights = (model.hidden_weight, *model.additional_weights, model.output_weight)
    biases = (model.hidden_bias, *model.additional_biases, model.output_bias)
    layers = tuple(
        LayerState(
            tuple(tuple(float(value) for value in row) for row in weight.detach().cpu().numpy()),
            tuple(float(value) for value in bias.detach().cpu().numpy()),
        )
        for weight, bias in zip(weights, biases, strict=True)
    )
    return WeightSnapshot(drop, round_id, len(rounds), len(labels), loss, layers)


def train_history(
    initial_model: PathClassifier,
    original: tuple[Trajectory, ...],
    replay: tuple[Trajectory, ...],
    *,
    validation_ids: tuple[str, ...],
    initial_sha256: str,
    confirmation_sha256: str,
    source_revision: str,
    recorded_at: str,
    epochs: int = 200,
    seed: int = 7,
) -> WeightHistory:
    """
    Learn one recorded drop at a time from copied winning weights, pinning the original training cohort.

    Each update uses five causal prefixes per trajectory where available, full-cohort optimization and fresh optimizer state.
    It neither accesses future replay labels during a fit nor mutates the caller's model. No validation or deployment selection occurs.

    Args:
        initial_model (PathClassifier): Exact winning cascade loaded on CPU.
        original (tuple[Trajectory, ...]): Original training examples, retained in every growing fit.
        replay (tuple[Trajectory, ...]): One through 100 unique complete drops, already ordered by settlement.
        validation_ids (tuple[str, ...]): Explicit fixed validation exclusions.
        initial_sha256 (str): Digest of the initial portable model bytes.
        confirmation_sha256 (str): Digest of the preserved original comparison report.
        source_revision (str): Reviewed implementation revision supplied by the command boundary.
        recorded_at (str): Explicit UTC run timestamp.
        epochs (int): One through 1000 optimization iterations after each drop.
        seed (int): Valid private model-construction seed; copied weights determine actual starts.

    Returns:
        WeightHistory: Exact initial and post-drop parameter states with training-only losses.

    Raises:
        ValueError: If model placement, cohorts, motion, controls or shape are unsupported.
    """
    rounds = (*original, *replay)
    if (
        initial_model.layer_widths != _CASCADE
        or initial_model.network.input_basis != "affine"
        or initial_model.network.activation != "tanh"
        or initial_model.network.optimizer != "adam"
        or initial_model.output_bias.device.type != "cpu"
        or not 1 <= len(replay) <= 100
        or not original
        or not 1 <= epochs <= 1000
        or not 0 <= seed <= 2**32 - 2
        or len({item.round_id for item in rounds}) != len(rounds)
        or len({motion_fingerprint(item) for item in rounds}) != len(rounds)
        or set(validation_ids).intersection(item.round_id for item in rounds)
        or any(not item.complete or len(item.samples) < 3 for item in rounds)
    ):
        raise ValueError("Replay requires the CPU winning cascade and unique complete, disjoint original and recorded drops")
    model = initial_model
    snapshots = [_snapshot(model, original, 0, "")]

    # Only the settled prefix of the replay joins training; each returned model owns copied tensors and a fresh Adam optimizer.
    for number, trajectory in enumerate(replay, 1):
        training = (*original, *replay[:number])
        features, labels = _rows(training, model.specification)
        model = train_classifier(
            features,
            labels,
            seed=seed,
            epochs=epochs,
            specification=model.specification,
            network=model.network,
            device="cpu",
            initial_model=model,
        )
        snapshots.append(_snapshot(model, training, number, trajectory.round_id))
        _LOGGER.info("Captured learned weights after drop %d/%d; training_drops=%d", number, len(replay), len(training))
    return WeightHistory(
        1,
        source_revision,
        recorded_at,
        initial_sha256,
        confirmation_sha256,
        dataset_fingerprint(rounds),
        tuple(item.round_id for item in original),
        tuple(item.round_id for item in replay),
        validation_ids,
        epochs,
        seed,
        str(torch.__version__),
        tuple(snapshots),
    )


def write_history(history: WeightHistory, path: Path) -> str:
    """
    Exclusively retain complete numerical snapshots in a bounded compressed JSON artifact.

    Args:
        history (WeightHistory): Validated actual training record.
        path (Path): New gzip destination beneath the owned study data directory.

    Returns:
        str: SHA-256 of the exact compressed artifact.

    Raises:
        ValueError: If the serialized history exceeds its documented read budget.
    """
    payload = json.dumps(cattrs.unstructure(history), separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > _MAX_HISTORY:
        raise ValueError("Weight history exceeds the 32-MiB decompressed byte budget")
    return publish_bytes(gzip.compress(payload, mtime=0), path)


def read_history(path: Path) -> WeightHistory:
    """
    Read bounded retained snapshots without fitting, scoring or refreshing source evidence.

    Args:
        path (Path): Existing regular gzip history file.

    Returns:
        WeightHistory: Strict typed and validated parameter history.

    Raises:
        ValueError: If the file is oversized, malformed or internally inconsistent.
    """
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_HISTORY:
        raise ValueError("Select a regular weight history within the 32-MiB byte budget")
    try:
        with gzip.open(path, "rb") as stream:
            payload = stream.read(_MAX_HISTORY + 1)
        if len(payload) > _MAX_HISTORY:
            raise ValueError("Decompressed weight history exceeds 32 MiB")
        return record_converter().structure(json.loads(payload), WeightHistory)
    except (OSError, EOFError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid retained weight history") from error
