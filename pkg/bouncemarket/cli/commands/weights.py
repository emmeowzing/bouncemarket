"""
Compose lazy saved-drop weight-training, numerical lookup and animation replay commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Train a separate copy of the frozen winner on the selected chronological confirmation prefix.

    Args:
        arguments (argparse.Namespace): Existing confirmation/development roots, fixed fitting controls and new output.

    Returns:
        int: Zero after numerical history and its GIF are retained.

    Raises:
        ValueError: If source is dirty, inputs differ from the frozen model or the selected cohort is incomplete.
    """
    import subprocess
    from datetime import UTC, datetime

    import torch

    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.learning.fingerprints import dataset_fingerprint
    from bouncemarket.storage import publish_bytes
    from bouncemarket.studies.cascade_confirmation import read_confirmation
    from bouncemarket.studies.weight_training import train_history, write_history
    from bouncemarket.visualization.weights import render_weights

    if subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout:
        raise ValueError("Commit reviewed weight-study source before training")
    if not 1 <= arguments.rounds <= 100 or not 1 <= arguments.epochs <= 1000:
        raise ValueError("Select one through 100 recorded drops and one through 1000 epochs per drop")
    if not 40 <= arguments.frame_ms <= 2000 or arguments.frame_ms % 10:
        raise ValueError("Select a GIF frame duration from 40 through 2000 in ten-millisecond units")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    report = read_confirmation(arguments.source_study)
    if not report.collection_succeeded or len(report.pairs) != report.plan.target or len(report.pairs) < arguments.rounds:
        raise ValueError("Weight training requires the normally completed recorded confirmation cohort")
    initial_path = arguments.source_study / "data/candidate.json"
    initial_bytes = initial_path.read_bytes()
    if hashlib.sha256(initial_bytes).hexdigest() != report.plan.candidate_sha256:
        raise ValueError("The frozen winning model changed after confirmation verification")
    payload = json.loads(initial_bytes)
    model, original_ids = load_model(initial_path, device="cpu")
    development = {item.round_id: item for item in combine_datasets((arguments.development,), max_bytes=arguments.dataset_byte_budget)}
    validation_ids = tuple(payload["test_rounds"])
    if not set((*original_ids, *validation_ids)) <= development.keys():
        raise ValueError("Supply the exact original training and validation trajectories")
    original = tuple(development[key] for key in original_ids)
    validation = tuple(development[key] for key in validation_ids)
    if dataset_fingerprint((*original, *validation)) != payload["input_sha256"]:
        raise ValueError("Original model cohort differs from its frozen source digest")
    records = {
        item.round_id: item
        for item in combine_datasets(
            tuple(sorted((arguments.source_study / "data").glob("segment-*"))), max_bytes=arguments.dataset_byte_budget
        )
    }
    replay = tuple(records[pair.round_id] for pair in report.pairs[: arguments.rounds])
    arguments.output.mkdir(parents=True, exist_ok=False)
    data = arguments.output / "data"
    data.mkdir()
    publish_bytes(initial_bytes, data / "initial-model.json")
    torch.set_num_threads(1)
    logging.info("Starting retrospective cascade training replay; recorded_drops=%d, orders=0", len(replay))
    history = train_history(
        model,
        original,
        replay,
        validation_ids=validation_ids,
        initial_sha256=hashlib.sha256(initial_bytes).hexdigest(),
        confirmation_sha256=hashlib.sha256((arguments.source_study / "data/confirmation-report.json").read_bytes()).hexdigest(),
        source_revision=revision,
        recorded_at=datetime.now(UTC).isoformat(),
        epochs=arguments.epochs,
        seed=7,
    )
    digest = write_history(history, data / "weight-history.json.gz")
    artifacts = render_weights(history, arguments.output, history_sha256=digest, duration_ms=arguments.frame_ms)
    print(
        json.dumps(
            {
                "learned_drops": len(replay),
                "snapshots": len(history.snapshots),
                "artifacts": artifacts,
                "default_promoted": False,
                "orders": 0,
            }
        )
    )
    return 0


def _results(arguments: argparse.Namespace) -> int:
    """
    Query one saved checkpoint and an optional exact connection without fitting or rendering.

    Args:
        arguments (argparse.Namespace): Existing history, bounded checkpoint and optional matrix indices.

    Returns:
        int: Zero after a compact numerical result.

    Raises:
        ValueError: If checkpoint or connection indices are outside the retained domain.
    """
    from bouncemarket.studies.weight_training import read_history

    history = read_history(arguments.output / "data/weight-history.json.gz")
    drop = len(history.replay_ids) if arguments.drop is None else arguments.drop
    if not 0 <= drop < len(history.snapshots):
        raise ValueError("Select a retained drop checkpoint, including zero for the starting weights")
    snapshot = history.snapshots[drop]
    connection = None
    if arguments.connection is not None:
        layer_index, source, destination = arguments.connection
        if not 0 <= layer_index < len(snapshot.layers):
            raise ValueError("Connection layer is outside the retained architecture")
        layer = snapshot.layers[layer_index]
        if not 0 <= source < len(layer.weights) or not 0 <= destination < len(layer.biases):
            raise ValueError("Connection neuron index is outside the selected layer")
        connection = {
            "layer": layer_index,
            "source": source,
            "destination": destination,
            "weight": layer.weights[source][destination],
            "bias": layer.biases[destination],
        }
    logging.info("Read saved weight checkpoint %d; no training or inference repeated", drop)
    print(
        json.dumps(
            {
                "scope": "retrospective training replay; no new independent evaluation",
                "drop": drop,
                "replay_drops": len(history.replay_ids),
                "training_drops": snapshot.training_drops,
                "training_prefixes": snapshot.training_prefixes,
                "cross_entropy": snapshot.cross_entropy,
                "epochs_per_drop": history.epochs_per_drop,
                "layer_shapes": [[len(layer.weights), len(layer.biases)] for layer in snapshot.layers],
                "connection": connection,
                "source_revision": history.source_revision,
            },
            allow_nan=False,
        )
    )
    return 0


def _render(arguments: argparse.Namespace) -> int:
    """
    Regenerate the animation from saved numerical checkpoints without repeating training.

    Args:
        arguments (argparse.Namespace): Existing study, new rendering destination and frame duration.

    Returns:
        int: Zero after new GIF, PNG and provenance receipt outputs.
    """
    from bouncemarket.studies.weight_training import read_history
    from bouncemarket.visualization.weights import render_weights

    path = arguments.output / "data/weight-history.json.gz"
    history = read_history(path)
    print(
        json.dumps(
            {
                "artifacts": render_weights(
                    history,
                    arguments.destination,
                    history_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    duration_ms=arguments.frame_ms,
                ),
                "refitted": False,
            }
        )
    )
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register a third-level study tree with lazy run, lookup and saved-render handlers.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Architecture-study subcommand registry.

    Returns:
        None: Adds the weights subtree; output and byte budget remain owned by ancestors.
    """
    group = commands.add_parser("weights", help="animate actual training of a research copy on recorded confirmation drops")
    leaves = group.add_subparsers(dest="weights_command", required=True)
    run = leaves.add_parser("run", help="train on recorded drops in settlement order and save every weight checkpoint")
    run.add_argument("--source-study", type=Path, default=Path("studies/cascade-confirmation"))
    run.add_argument("--development", type=Path, default=Path("studies/cascade-accuracy/data"))
    run.add_argument("--rounds", type=int, default=100)
    run.add_argument("--epochs", type=int, default=200, help="full growing-cohort Adam epochs per admitted drop")
    run.add_argument("--frame-ms", type=int, default=160)
    run.set_defaults(handler=_run)
    results = leaves.add_parser("results", help="query retained parameter checkpoints without training")
    results.add_argument("--drop", type=int, help="zero for initial weights; defaults to the last checkpoint")
    results.add_argument(
        "--connection", type=int, nargs=3, metavar=("LAYER", "SOURCE", "DESTINATION"), help="zero-based exact scalar lookup"
    )
    results.set_defaults(handler=_results)
    render = leaves.add_parser("render", help="regenerate the GIF using only saved parameter states")
    render.add_argument("--destination", type=Path, required=True)
    render.add_argument("--frame-ms", type=int, default=160)
    render.set_defaults(handler=_render)
