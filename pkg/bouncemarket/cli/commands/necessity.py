"""
Declare a lazy physics-first study with bounded offline execution and read-only evidence queries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Resolve source, clocks and CPU policy once before a stored-drop ablation.

    Args:
        arguments (argparse.Namespace): Explicit datasets, new study and predeclared compute/decision choices.

    Returns:
        int: Zero only after all held-out comparisons and saved-data figures are retained.
    """
    import subprocess
    import time
    from datetime import UTC, datetime

    import torch

    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.studies.necessity.operations import run_study
    from bouncemarket.studies.necessity.records import NecessitySettings
    from bouncemarket.studies.necessity.rendering import render_report

    torch.set_num_threads(1)
    settings = NecessitySettings(
        times=tuple(arguments.times),
        primary_seconds=arguments.primary_seconds,
        forecast_seconds=arguments.forecast_ms / 1000,
        total_seconds=arguments.seconds,
        call_cost=arguments.cost,
        minimum_edge=arguments.minimum_edge,
        seed=arguments.seed,
        epochs=arguments.epochs,
        minimum_test_drops=arguments.minimum_test_drops,
    )
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    rounds = combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget)
    report = run_study(
        rounds,
        arguments.output,
        settings,
        source_revision=revision,
        clock=time.perf_counter,
        timestamp=lambda: datetime.now(UTC).isoformat(),
        allow_synthetic=arguments.allow_synthetic,
    )
    artifacts = render_report(report, arguments.output)
    print(
        json.dumps(
            {
                "conclusion": report.conclusion,
                "test_drops": sum(item.partition == "test" for item in report.specification.sources),
                "methods": len(report.fit.methods),
                "artifacts": artifacts,
                "orders_submitted": 0,
            }
        )
    )
    return 0


def _status(arguments: argparse.Namespace) -> int:
    """
    Inspect retained phase evidence without loading credentials or resuming a study.

    Args:
        arguments (argparse.Namespace): Selected study root.

    Returns:
        int: Zero after a bounded local phase summary is emitted.
    """
    from bouncemarket.studies.necessity.storage import study_status

    print(json.dumps(study_status(arguments.output)))
    return 0


def _results(arguments: argparse.Namespace) -> int:
    """
    Read completed scores and optional method-prefix filters without replaying source motion.

    Args:
        arguments (argparse.Namespace): Existing report root and optional stable method-key prefix.

    Returns:
        int: Zero for completed evidence, one while a complete report is unavailable.
    """
    import cattrs

    from bouncemarket.studies.necessity.storage import read_report

    path = arguments.output / "data/necessity-report.json"
    if not path.is_file():
        print(json.dumps({"available": False, "reason": "A complete held-out comparison has not been published"}))
        return 1
    report = read_report(path)
    print(
        json.dumps(
            {
                "available": True,
                "conclusion": report.conclusion,
                "settings": cattrs.unstructure(report.specification.settings),
                "methods": [cattrs.unstructure(item) for item in report.fit.methods if item.key.startswith(arguments.method_prefix)],
                "metrics": [cattrs.unstructure(item) for item in report.metrics if item.method.startswith(arguments.method_prefix)],
                "gains": [
                    cattrs.unstructure(item)
                    for item in report.gains
                    if item.candidate.startswith(arguments.method_prefix) or item.reference.startswith(arguments.method_prefix)
                ],
                "material_selection": report.fit.material_selection,
            },
            allow_nan=False,
        )
    )
    return 0


def _render(arguments: argparse.Namespace) -> int:
    """
    Restyle only saved measurements and weights into a new presentation directory.

    Args:
        arguments (argparse.Namespace): Existing complete study and new output destination.

    Returns:
        int: Zero after artifact receipts are retained without numerical replay or fitting.
    """
    from bouncemarket.studies.necessity.rendering import render_report
    from bouncemarket.studies.necessity.storage import read_report

    report = read_report(arguments.output / "data/necessity-report.json")
    artifacts = render_report(report, arguments.destination)
    print(json.dumps({"artifacts": artifacts, "retrained": False, "recollected": False, "forecasts_recomputed": False}))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Mount independent execution and evidence leaves without importing physics, tensor or plotting runtimes.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Root command registry.

    Returns:
        None: Registers run, status, results and saved-report rendering under one shared output selector.
    """
    command = commands.add_parser("necessity-study", help="test whether a shared contact NN improves decisions over zero-weight physics")
    command.add_argument("--output", type=Path, required=True, help="owned study root; place before the subcommand")
    leaves = command.add_subparsers(dest="necessity_command", required=True)
    run = leaves.add_parser("run", help="fit and compare stored independent drops; no collection, orders or default-model replacement")
    run.add_argument(
        "--dataset", type=Path, action="append", required=True, help="stored round directory; repeat for combined independent sources"
    )
    run.add_argument("--times", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0])
    run.add_argument("--primary-seconds", type=float, default=3.0)
    run.add_argument("--forecast-ms", type=float, default=100.0, help="equal cooperative compute allowance per physics update")
    run.add_argument("--seconds", type=float, default=300.0, help="total fitting and replay budget")
    run.add_argument("--cost", type=float, default=0.5, help="hypothetical binary-contract cost, not an observed quote")
    run.add_argument("--minimum-edge", type=float, default=0.02)
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--epochs", type=int, default=200)
    run.add_argument("--minimum-test-drops", type=int, default=20)
    run.add_argument(
        "--allow-synthetic", action="store_true", help="admit a separate all-synthetic control; never mixes synthetic and real drops"
    )
    run.set_defaults(handler=_run)
    status = leaves.add_parser("status", help="read local phase evidence without resuming work")
    status.set_defaults(handler=_status)
    results = leaves.add_parser("results", help="read completed scores without collection, fitting or numerical replay")
    results.add_argument("--method-prefix", default="")
    results.set_defaults(handler=_results)
    render = leaves.add_parser("render", help="render saved measurements without numerical replay or training")
    render.add_argument("--destination", type=Path, required=True)
    render.set_defaults(handler=_render)
