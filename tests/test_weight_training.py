"""
Verify causal saved-drop fitting, immutable weight history and actual-state animation replay.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import cattrs
import pytest
import torch
from attrs import evolve
from bouncemarket.learning.examples import _rows
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.network import PathClassifier, train_classifier
from bouncemarket.studies.weight_training import WeightHistory, read_history, train_history, write_history
from bouncemarket.visualization.weights import render_weights
from PIL import GifImagePlugin, Image

from tests.support import analytic_round


def _history() -> tuple[PathClassifier, WeightHistory]:
    """
    Build a small genuine CPU replay using the full winning cascade shape.

    Returns:
        tuple[PathClassifier, WeightHistory]: Untouched starting model and three post-admission parameter states.
    """
    model = PathClassifier(7, FeatureSpec("position", 3))
    original = tuple(analytic_round(f"original-{index}", x=x) for index, x in enumerate((20, 150)))
    replay = tuple(analytic_round(f"replay-{index}", x=x) for index, x in enumerate((30, 140, 50)))
    return model, train_history(
        model,
        original,
        replay,
        validation_ids=("excluded-validation",),
        initial_sha256="a" * 64,
        confirmation_sha256="b" * 64,
        source_revision="c" * 40,
        recorded_at="2026-11-30T05:00:00+00:00",
        epochs=2,
    )


def test_weight_replay_preserves_input_model_and_exact_first_update() -> None:
    """
    Compare the first captured update with a separately invoked fit that has never received future drops.

    Returns:
        None: Initial weights stay unchanged and causal first-update values match independently.
    """
    model, history = _history()
    pristine = PathClassifier(7, FeatureSpec("position", 3))
    assert all(torch.equal(value, pristine.state_dict()[name]) for name, value in model.state_dict().items())
    training = tuple(analytic_round(name, x=x) for name, x in (("original-0", 20), ("original-1", 150), ("replay-0", 30)))
    features, labels = _rows(training, model.specification)
    independently_fitted = train_classifier(
        features, labels, seed=7, epochs=2, specification=model.specification, network=model.network, device="cpu", initial_model=pristine
    )
    assert history.snapshots[1].layers[0].weights == tuple(
        tuple(float(value) for value in row) for row in independently_fitted.hidden_weight.detach().numpy()
    )
    assert [snapshot.training_drops for snapshot in history.snapshots] == [2, 3, 4, 5]
    assert history.snapshots[0].layers != history.snapshots[-1].layers
    assert sum(len(row) for layer in history.snapshots[0].layers for row in layer.weights) == 722
    assert sum(len(layer.biases) for layer in history.snapshots[0].layers) == 59
    assert _history()[1] == history


def test_weight_history_rejects_partial_order_and_ragged_tensors(tmp_path: Path) -> None:
    """
    Round-trip every scalar and reject altered chronology, missing layers and malformed stored matrices.

    Args:
        tmp_path (Path): Exclusive synthetic snapshot destination.

    Returns:
        None: Valid compressed history is exact and unsupported histories fail before rendering.
    """
    _, history = _history()
    path = tmp_path / "history.json.gz"
    assert write_history(history, path) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert read_history(path) == history
    with pytest.raises(FileExistsError):
        write_history(history, path)
    with pytest.raises(ValueError, match="chronological"):
        evolve(history, snapshots=(history.snapshots[0], history.snapshots[2], history.snapshots[1], history.snapshots[3]))
    with pytest.raises(ValueError, match="chronological"):
        evolve(history, snapshots=(evolve(history.snapshots[0], layers=history.snapshots[0].layers[:-1]), *history.snapshots[1:]))
    payload = cattrs.unstructure(history)
    payload["snapshots"][1]["layers"][0]["weights"][0].pop()
    corrupt = tmp_path / "corrupt.json.gz"
    corrupt.write_bytes(gzip.compress(json.dumps(payload).encode()))
    with pytest.raises(ValueError, match="Invalid retained"):
        read_history(corrupt)


def test_weight_training_excludes_validation_and_duplicate_motion() -> None:
    """
    Reject cohort leakage and duplicate physics before admitting any replay labels to fitting.

    Returns:
        None: Unsupported motion and validation membership remain terminal input errors.
    """
    model = PathClassifier(7, FeatureSpec("position", 3))
    original = (analytic_round("original", x=20),)
    with pytest.raises(ValueError, match="disjoint"):
        train_history(
            model,
            original,
            (analytic_round("replay", x=20),),
            validation_ids=(),
            initial_sha256="a" * 64,
            confirmation_sha256="b" * 64,
            source_revision="c" * 40,
            recorded_at="2026-11-30T05:00:00+00:00",
        )
    with pytest.raises(ValueError, match="disjoint"):
        train_history(
            model,
            original,
            (analytic_round("validation", x=150),),
            validation_ids=("validation",),
            initial_sha256="a" * 64,
            confirmation_sha256="b" * 64,
            source_revision="c" * 40,
            recorded_at="2026-11-30T05:00:00+00:00",
        )


def test_saved_weight_render_preserves_every_checkpoint_and_scale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Encode actual saved states and retain global scale/timing receipts without any fitting during rendering.

    Args:
        tmp_path (Path): Owned synthetic GIF and history root.
        monkeypatch (pytest.MonkeyPatch): Prevents an accidental training call during saved-data rendering.

    Returns:
        None: GIF metadata, frame count, every scalar, source receipts and exclusive output are preserved.
    """
    _, history = _history()
    path = tmp_path / "history.json.gz"
    digest = write_history(history, path)

    def forbidden(*args: object, **kwargs: object) -> None:
        """
        Reject fitting after the numerical history has been frozen.

        Args:
            *args (object): Unexpected positional training inputs.
            **kwargs (object): Unexpected keyword training inputs.

        Returns:
            None: Never returns normally.

        Raises:
            AssertionError: If saved rendering attempts to train.
        """
        raise AssertionError("Saved rendering must not refit")

    monkeypatch.setattr("bouncemarket.studies.weight_training.train_classifier", forbidden)
    output = tmp_path / "render"
    artifacts = render_weights(read_history(path), output, history_sha256=digest)
    assert set(artifacts) == {"cascade-weights.gif", "cascade-weights-final.png"}
    with Image.open(output / "cascade-weights.gif") as animation:
        assert isinstance(animation, GifImagePlugin.GifImageFile)
        assert animation.n_frames == len(history.snapshots)
        assert animation.size == (1400, 1000)
        assert animation.info["duration"] == 1200
        animation.seek(animation.n_frames - 1)
        assert animation.info["duration"] == 2400
    receipt = json.loads((output / "data/weights-plot-receipt.json").read_text())
    assert receipt["history_sha256"] == digest and receipt["connections"] == 722 and receipt["biases"] == 59
    maximum = max(
        abs(value) for snapshot in history.snapshots for layer in snapshot.layers for row in (*layer.weights, layer.biases) for value in row
    )
    assert receipt["signed_scale"] == [-maximum, maximum]
    assert receipt["color_scale"] == "symmetric-log" and receipt["linear_threshold"] == 0.1
    assert receipt["interpolated_frames"] == 0
    with pytest.raises(ValueError, match="unused"):
        render_weights(history, output, history_sha256=digest)
    with pytest.raises(ValueError, match="duration"):
        render_weights(history, tmp_path / "bad-timing", history_sha256=digest, duration_ms=45)


def test_weight_lookup_uses_third_level_parser_and_rejects_invalid_indices(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Exercise bounded numerical scalar lookup through the public lazy CLI hierarchy.

    Args:
        tmp_path (Path): Existing synthetic saved study.
        capsys (pytest.CaptureFixture[str]): Captures the structured numerical result.

    Returns:
        None: Parent output ownership and exact tensor orientation survive three-level dispatch.
    """
    from bouncemarket.cli.app import main

    _, history = _history()
    (tmp_path / "data").mkdir()
    write_history(history, tmp_path / "data/weight-history.json.gz")
    command = ["architecture-study", "--output", str(tmp_path), "weights", "results"]
    assert main([*command, "--drop", "1", "--connection", "0", "1", "2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["connection"]["weight"] == history.snapshots[1].layers[0].weights[1][2]
    assert result["training_drops"] == 3
    assert main([*command, "--drop", "999"]) == 2
    assert main([*command, "--connection", "99", "0", "0"]) == 2
    assert main([*command, "--connection", "0", "99", "0"]) == 2
