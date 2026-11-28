"""
Compose bounded matrix execution and read-only local evidence queries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Resolve observer, source and settings once before the collect-fit-test pipeline.

    Args:
        arguments (argparse.Namespace): Owned output, existing observer and predeclared experiment budgets.

    Returns:
        int: Zero only after the complete later live matrix is scored and retained.
    """
    import subprocess

    import torch

    from bouncemarket.cli.configuration import player_config
    from bouncemarket.learning.network import NETWORK_SETTINGS
    from bouncemarket.studies.matrix.orchestration import run_matrix
    from bouncemarket.studies.matrix.records import MatrixSettings

    torch.set_num_threads(1)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    settings = MatrixSettings(
        training_rounds=arguments.training_rounds,
        test_rounds=arguments.test_rounds,
        depths=tuple(arguments.depths),
        width=arguments.width,
        seeds=tuple(arguments.seeds),
        epochs=arguments.epochs,
        activation=arguments.activation or NETWORK_SETTINGS["activation"],
        optimizer=arguments.optimizer or NETWORK_SETTINGS["optimizer"],
        learning_rate=arguments.learning_rate if arguments.learning_rate is not None else NETWORK_SETTINGS["learning_rate"],
        prediction_stride=arguments.prediction_stride,
        connection_seconds=arguments.connection_seconds,
        total_seconds=arguments.total_seconds,
        dataset_byte_budget=arguments.dataset_byte_budget,
    )
    report = run_matrix(player_config(arguments), arguments.output, settings, source_revision=revision)
    print(
        json.dumps(
            {"training_rounds": len(report.frozen.training_ids), "test_rounds": len(report.decisions), "methods": len(report.scores)}
        )
    )
    return 0


def _status(arguments: argparse.Namespace) -> int:
    """
    Query retained progress without connecting to the game or resuming any phase.

    Args:
        arguments (argparse.Namespace): Existing output and bounded progress tail.

    Returns:
        int: Zero after current local state is emitted as JSON.
    """
    import cattrs

    from bouncemarket.studies.matrix.records import MatrixManifest
    from bouncemarket.studies.matrix.storage import read_progress, read_record

    path = arguments.output / "data/specification.json"
    if not path.exists():
        print(json.dumps({"state": "not-started", "results_available": False}))
        return 0
    manifest = read_record(path, MatrixManifest)
    history = read_progress(arguments.output, tail=arguments.tail)
    print(
        json.dumps(
            {
                "source_revision": manifest.source_revision,
                "settings": cattrs.unstructure(manifest.settings),
                "recent_progress": cattrs.unstructure(history),
                "results_available": (arguments.output / "data/matrix-report.json").exists(),
            }
        )
    )
    return 0


def _results(arguments: argparse.Namespace) -> int:
    """
    Query a bounded page of variation scores without refreshing or modifying evidence.

    Args:
        arguments (argparse.Namespace): Existing output, optional label prefix and result page bounds.

    Returns:
        int: Zero with available scores; one while the complete later cohort is still pending.

    Raises:
        ValueError: If page bounds are invalid.
    """
    import cattrs

    from bouncemarket.studies.matrix.records import MatrixReport
    from bouncemarket.studies.matrix.storage import read_record

    if arguments.offset < 0 or not 1 <= arguments.limit <= 250:
        raise ValueError("Select a nonnegative offset and one through 250 result rows")
    path = arguments.output / "data/matrix-report.json"
    if not path.exists():
        print(json.dumps({"available": False, "reason": "The full training and later live test must finish before accuracy is reported"}))
        return 1
    report = read_record(path, MatrixReport)
    selected = tuple(score for score in report.scores if score.key.startswith(arguments.method_prefix))
    bindings = {method.key: method for method in report.frozen.methods}
    matched = {score.key: score for score in report.matched_scores}
    page = selected[arguments.offset : arguments.offset + arguments.limit]
    print(
        json.dumps(
            {
                "available": True,
                "training_rounds": len(report.frozen.training_ids),
                "test_rounds": len(report.decisions),
                "common_rounds": len(report.common_round_ids),
                "total_methods": len(selected),
                "offset": arguments.offset,
                "rows": [
                    {
                        "method": cattrs.unstructure(bindings[score.key]),
                        "score": cattrs.unstructure(score),
                        "matched": cattrs.unstructure(matched[score.key]),
                    }
                    for score in page
                ],
            },
            allow_nan=False,
        )
    )
    return 0


def _render(arguments: argparse.Namespace) -> int:
    """
    Regenerate only saved matrix presentation into an explicitly selected destination.

    Args:
        arguments (argparse.Namespace): Existing study and optional new rendering directory.

    Returns:
        int: Zero after complete saved-score tables and figures are retained.
    """
    from bouncemarket.studies.matrix.records import MatrixReport
    from bouncemarket.studies.matrix.rendering import render_matrix
    from bouncemarket.studies.matrix.storage import read_record

    report = read_record(arguments.output / "data/matrix-report.json", MatrixReport)
    artifacts = render_matrix(report, arguments.destination or arguments.output)
    print(json.dumps({"artifacts": artifacts, "refitted": False, "collected": False}))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Mount a lazy command subtree whose leaves own execution and side effects.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning root parser.

    Returns:
        None: Adds independent run, status, results and render handlers without scientific imports.
    """
    matrix = commands.add_parser(
        "matrix-study", help="collect real training drops, freeze a depth/feature matrix and test later live drops"
    )
    matrix.add_argument("--output", type=Path, required=True, help="new study or unchanged study to resume; place before the subcommand")
    leaves = matrix.add_subparsers(dest="matrix_command", required=True)
    run = leaves.add_parser("run", help="resume collect-first training and a later shared live test; never places orders")
    run.add_argument("--base-url", required=True)
    run.add_argument("--player-key", type=Path)
    run.add_argument("--training-rounds", type=int, default=1000)
    run.add_argument("--test-rounds", type=int, default=100)
    run.add_argument("--depths", type=int, nargs="+", default=list(range(1, 11)))
    run.add_argument("--width", type=int, default=32)
    run.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 43])
    run.add_argument("--epochs", type=int, default=200)
    run.add_argument("--activation", choices=("tanh", "relu", "gelu"))
    run.add_argument("--optimizer", choices=("adam", "sgd"))
    run.add_argument("--learning-rate", type=float)
    run.add_argument("--prediction-stride", type=int, default=60)
    run.add_argument("--connection-seconds", type=float, default=3600.0)
    run.add_argument("--total-seconds", type=float, default=43200.0)
    run.set_defaults(handler=_run)
    status = leaves.add_parser("status", help="read bounded saved progress without network access or resumption")
    status.add_argument("--tail", type=int, default=5)
    status.set_defaults(handler=_status)
    results = leaves.add_parser("results", help="read a bounded page of completed variation scores")
    results.add_argument("--method-prefix", default="")
    results.add_argument("--offset", type=int, default=0)
    results.add_argument("--limit", type=int, default=50)
    results.set_defaults(handler=_results)
    render = leaves.add_parser("render", help="render saved scores without collecting or fitting")
    render.add_argument("--destination", type=Path, help="new directory for presentation-only regeneration")
    render.set_defaults(handler=_render)
