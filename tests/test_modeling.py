"""
Verify whole-round learning, safe weights, and replayable synthetic examples.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cattrs
import pytest
from attrs import evolve
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.datasets import dataset_rounds, split_rounds
from bouncemarket.learning.evaluation import evaluate_model
from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT, motion_fingerprint
from bouncemarket.learning.inference import predict_probability
from bouncemarket.learning.network import LEGACY_NETWORK, NETWORK_SETTINGS, NetworkSpec, PathClassifier
from bouncemarket.learning.training import train_model
from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.physics.simulation import simulate_dataset
from bouncemarket.trajectories.records import Sample
from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory

from tests.support import analytic_round


def test_static_network_map_and_saved_architecture_are_independent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Train configurable widths and algorithms while preserving older model interpretation after defaults change.

    Args:
        tmp_path (Path): Isolated safe JSON model outputs.
        monkeypatch (pytest.MonkeyPatch): Scoped static architecture and algorithm choices.

    Returns:
        None: Multiple layers, activation, optimizer, CPU weights and legacy loading retain their exact contracts.
    """
    rounds = tuple(analytic_round(f"architecture-{index}", x=30 + 20 * index) for index in range(4))
    legacy_path = tmp_path / "legacy.json"
    train_model(rounds, legacy_path, epochs=1, network=LEGACY_NETWORK)
    legacy = json.loads(legacy_path.read_text())
    legacy["version"] = 2
    del legacy["network"]
    legacy_path.write_text(json.dumps(legacy))
    monkeypatch.setitem(NETWORK_SETTINGS, "hidden_layers", (16, 8))
    monkeypatch.setitem(NETWORK_SETTINGS, "activation", "relu")
    monkeypatch.setitem(NETWORK_SETTINGS, "optimizer", "sgd")
    path = tmp_path / "custom.json"
    report = train_model(rounds, path, epochs=2)
    assert report["version"] == 3
    model, _ = load_model(path)
    assert model.network == NetworkSpec((16, 8), "relu", "sgd", 0.02)
    assert model.output_weight.shape == (8, 1)
    assert len(model.additional_weights) == 1
    probability = predict_probability(model, rounds[0], 10)
    monkeypatch.setitem(NETWORK_SETTINGS, "hidden_layers", (7, 5, 3))
    restored, _ = load_model(path)
    assert predict_probability(restored, rounds[0], 10) == probability
    old, _ = load_model(legacy_path)
    assert old.hidden_weight.shape[1] == 32 and old.network.activation == "tanh"
    with pytest.raises(ValueError, match="parameter"):
        PathClassifier(7, network=NetworkSpec((512, 512), "gelu", "adam", 0.02))
    with pytest.raises(ValueError, match="widths"):
        NetworkSpec((), "relu", "adam", 0.02)


def test_motion_identity_survives_integer_geometry_json_roundtrip(tmp_path: Path) -> None:
    """
    Keep native integer-valued float fields from bypassing renamed-training exclusion after storage.

    Args:
        tmp_path (Path): Isolated stored round and model artifacts.

    Returns:
        None: Normalization preserves round-trip identity and existing canonical float hashes.
    """
    original = analytic_round()
    path = tmp_path / "round.json"
    save_trajectory(original, path)
    restored = load_trajectory(path)
    renamed = evolve(restored, round_id="renamed", source="live")
    assert motion_fingerprint(original) == motion_fingerprint(renamed)
    payload = {"board": cattrs.unstructure(restored.board), "fps": restored.fps, "samples": cattrs.unstructure(restored.samples)}
    prior_canonical = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    assert motion_fingerprint(restored) == prior_canonical
    rounds = tuple(analytic_round(f"train-{index}", x=30 + 20 * index) for index in range(4))
    model_path = tmp_path / "model.json"
    train_model(rounds, model_path, epochs=1)
    model, training_ids = load_model(model_path)
    assert model.training_fingerprint_contract == MOTION_FINGERPRINT_CONTRACT
    legacy = json.loads(model_path.read_text())
    del legacy["motion_fingerprint_contract"]
    model_path.write_text(json.dumps(legacy))
    old_model, old_ids = load_model(model_path)
    assert old_model.training_fingerprint_contract == "legacy-json-motion-v1"
    assert old_ids == training_ids
    legacy["motion_fingerprint_contract"] = ["unsupported"]
    model_path.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="fingerprint contract"):
        load_model(model_path)
    legacy["version"] = 1
    legacy["feature_contract"] = "prefix-x-y-vx-vy-normalized-v1"
    legacy["motion_fingerprint_contract"] = MOTION_FINGERPRINT_CONTRACT
    model_path.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="fingerprint contract"):
        load_model(model_path)


def test_whole_round_split_and_safe_model(tmp_path: Path) -> None:
    """
    Keep related prefixes in one partition and round-trip finite CPU JSON weights.

    Args:
        tmp_path (Path): Isolated model and dataset directory.

    Returns:
        None: Partition disjointness, replay equality, and no executable serialization are asserted.
    """
    rounds = tuple(analytic_round(f"synthetic-{index}", x=30 + 20 * index, vx=0) for index in range(8))
    training, testing = split_rounds(rounds, 7)
    assert set(item.round_id for item in training).isdisjoint(item.round_id for item in testing)
    assert len(training) + len(testing) == len(rounds)
    path = tmp_path / "model.json"
    report = train_model(rounds, path, epochs=5)
    assert report["device"] == "cpu"
    assert len(str(report["input_sha256"])) == 64
    model, training_ids = load_model(path)
    evaluation = evaluate_model(model, rounds, training_ids)
    assert evaluation["training_overlap"] is False
    assert evaluation["rounds"] == len(testing)
    first = testing[0]
    probability = predict_probability(model, first, 10)
    changed = evolve(
        first, samples=tuple(sample if sample.frame <= 10 else Sample(sample.frame, sample.x + 5, sample.y) for sample in first.samples)
    )
    assert predict_probability(model, changed, 10) == probability
    with pytest.raises(ValueError, match="excluded"):
        evaluate_model(model, training, training_ids)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["weights"]["hidden_weight"] = [[float("nan")]]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="tensor"):
        load_model(path)


def test_dataset_excludes_partial_examples(tmp_path: Path) -> None:
    """
    Preserve incomplete evidence while excluding it from supervised labels.

    Args:
        tmp_path (Path): Isolated dataset directory.

    Returns:
        None: Only verified complete rounds enter fitting and evaluation.
    """
    complete = analytic_round()
    partial = evolve(
        complete, round_id="synthetic-partial", complete=False, result_added=False, outcome=None, incomplete_reason="Interrupted"
    )
    save_trajectory(complete, tmp_path / "round-complete.json")
    save_trajectory(partial, tmp_path / "round-partial.json")
    assert dataset_rounds(tmp_path) == (complete,)
    with pytest.raises(ValueError, match="four"):
        split_rounds((complete,), 7)


@pytest.mark.parametrize("invalid", [True, "0.0", None])
def test_model_rejects_coercible_non_numbers(tmp_path: Path, invalid: object) -> None:
    """
    Reject JSON types that NumPy could otherwise silently convert to weights.

    Args:
        tmp_path (Path): Isolated model destination.
        invalid (object): Non-numerical JSON scalar inserted into an otherwise valid tensor.

    Returns:
        None: A shape-preserving malformed model is rejected before tensor construction.
    """
    rounds = tuple(analytic_round(f"synthetic-{index}", x=30 + 20 * index, vx=0) for index in range(4))
    path = tmp_path / "model.json"
    train_model(rounds, path, epochs=1)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["weights"]["hidden_weight"][0][0] = invalid
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="tensor"):
        load_model(path)


def test_synthetic_batches_preserve_existing_examples(tmp_path: Path) -> None:
    """
    Keep earlier trajectories identical when an independently seeded batch grows.

    Args:
        tmp_path (Path): Isolated synthetic output directories.

    Returns:
        None: Determinism, append invariance, and retained upstream parameter truth are asserted.
    """
    board = analytic_round().board
    first = simulate_dataset(board, tmp_path / "first", rounds=2, parameters=PhysicsParameters(gravity=200))
    larger = simulate_dataset(board, tmp_path / "larger", rounds=3, parameters=PhysicsParameters(gravity=200))
    assert first == larger[:2]
    assert all(item.complete for item in first)
    metadata = json.loads((tmp_path / "first/simulation.json").read_text(encoding="utf-8"))
    assert metadata["parameters"] == {"gravity": 200, "restitution": 0.85, "nudge": 0.003}
    with pytest.raises(ValueError, match="empty"):
        simulate_dataset(board, tmp_path / "first", rounds=2)


def test_model_rejects_insufficient_or_duplicate_rounds(tmp_path: Path) -> None:
    """
    Reject training sets that cannot establish an independent round holdout.

    Args:
        tmp_path (Path): Isolated model destination.

    Returns:
        None: No misleading trained artifact is produced from invalid examples.
    """
    example = analytic_round()
    with pytest.raises(ValueError, match="four"):
        train_model((example,), tmp_path / "invalid.json")
    with pytest.raises(ValueError, match="unique"):
        train_model((example,) * 4, tmp_path / "duplicate.json")
