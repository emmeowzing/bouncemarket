"""
Compose lazy hybrid-study execution, architecture lookup and read-only evidence operations.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Resolve explicit clocks, CPU policy and retained-source inputs once before the bounded offline depth comparison.

    Args:
        arguments (argparse.Namespace): Original report, owned output and predeclared fitting/inference settings.

    Returns:
        int: Zero only after complete retained-data scores, selected artifact and every saved-data figure are published locally.
    """
    import subprocess
    import time
    from datetime import UTC, datetime

    import torch

    from bouncemarket.physics.server.hypotheses import HypothesisSettings
    from bouncemarket.studies.hybrid.operations import run_hybrid_study
    from bouncemarket.studies.hybrid.records import HybridSettings
    from bouncemarket.studies.hybrid.rendering import render_hybrid_report

    torch.set_num_threads(1)
    settings = HybridSettings(
        depths=tuple(arguments.depths),
        seeds=tuple(arguments.seeds),
        epochs=arguments.epochs,
        forecast_seconds=arguments.forecast_ms / 1000,
        total_seconds=arguments.seconds,
        hypotheses=HypothesisSettings(candidates=arguments.candidates, history_frames=arguments.history_frames),
    )
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    report = run_hybrid_study(
        arguments.source_report,
        arguments.output,
        settings,
        source_revision=revision,
        timestamp=lambda: datetime.now(UTC).isoformat(),
        clock=time.perf_counter,
        max_bytes=arguments.dataset_byte_budget,
    )
    artifacts = render_hybrid_report(report, arguments.output, evidence=arguments.output)
    print(
        json.dumps(
            {
                "conclusion": report.conclusion,
                "selected": report.selected,
                "figures": len(artifacts),
                "default_promoted": report.default_promoted,
                "network_access": False,
                "orders": 0,
            },
            allow_nan=False,
        )
    )
    return 0


def _architectures(arguments: argparse.Namespace) -> int:
    """
    Compile exact-capacity shapes without importing tensor or plotting runtimes.

    Args:
        arguments (argparse.Namespace): Explicit requested depths and common fitted-scalar budget.

    Returns:
        int: Zero after deterministic architecture/count evidence is emitted.
    """
    from bouncemarket.studies.hybrid.architectures import contact_parameter_count, matched_contact_architecture

    shapes = [matched_contact_architecture(depth, arguments.parameters) for depth in arguments.depths]
    logging.info("Compiled %d exactly matched contact architectures without fitting", len(shapes))
    print(json.dumps({"architectures": [{"hidden_layers": shape, "parameters": contact_parameter_count(shape)} for shape in shapes]}))
    return 0


def _status(arguments: argparse.Namespace) -> int:
    """
    Query saved phase evidence without resuming fitting or refreshing any source.

    Args:
        arguments (argparse.Namespace): Selected owned study root.

    Returns:
        int: Zero after a bounded local phase summary.
    """
    from bouncemarket.studies.hybrid.storage import hybrid_status

    logging.info("Reading retained hybrid phase evidence")
    print(json.dumps(hybrid_status(arguments.output)))
    return 0


def _results(arguments: argparse.Namespace) -> int:
    """
    Query bounded saved metrics by phase and method prefix without inference, fitting or collection.

    Args:
        arguments (argparse.Namespace): Existing study, explicit filters and maximum result rows.

    Returns:
        int: Zero after validated saved metrics are emitted.

    Raises:
        ValueError: If the requested result limit is unsupported.
    """
    import cattrs

    from bouncemarket.studies.hybrid.storage import read_hybrid_report

    if not 1 <= arguments.limit <= 1000:
        raise ValueError("Select one through one thousand saved metric rows")
    report = read_hybrid_report(arguments.output / "data/hybrid-report.json")
    metrics = tuple(item for item in report.metrics if item.phase == arguments.phase and item.method.startswith(arguments.method_prefix))
    logging.info("Read completed hybrid evidence; returning %d/%d matching metric rows", min(len(metrics), arguments.limit), len(metrics))
    print(
        json.dumps(
            {
                "selected": report.selected,
                "calibration_scale": report.calibration_scale,
                "conclusion": report.conclusion,
                "metrics": cattrs.unstructure(metrics[: arguments.limit]),
                "matching_rows": len(metrics),
                "paired_gains": report.paired_gains,
                "default_promoted": report.default_promoted,
            },
            allow_nan=False,
        )
    )
    return 0


def _render(arguments: argparse.Namespace) -> int:
    """
    Render saved numerical evidence and predeclared measured examples without repeating simulations or training.

    Args:
        arguments (argparse.Namespace): Existing complete study and new presentation destination.

    Returns:
        int: Zero after all figures and exact artifact receipts are retained.
    """
    from bouncemarket.studies.hybrid.rendering import render_hybrid_report
    from bouncemarket.studies.hybrid.storage import read_hybrid_report

    report = read_hybrid_report(arguments.output / "data/hybrid-report.json")
    artifacts = render_hybrid_report(report, arguments.destination, evidence=arguments.output)
    print(json.dumps({"figures": len(artifacts), "retrained": False, "forecasts_recomputed": False, "recollected": False}))
    return 0


def _finish(arguments: argparse.Namespace) -> int:
    """
    Complete validated saved main forecasts with dense illustrations and diagnostics, preserving the original experiment.

    Args:
        arguments (argparse.Namespace): Existing incomplete study, original partition report and exclusive completion label.

    Returns:
        int: Zero after the complete report and saved-data figures are retained without refitting or repeating main forecasts.
    """
    import subprocess
    import time
    from datetime import UTC, datetime

    import torch

    from bouncemarket.studies.hybrid.completion import finish_hybrid_study
    from bouncemarket.studies.hybrid.rendering import render_hybrid_report

    torch.set_num_threads(1)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    report = finish_hybrid_study(
        arguments.source_report,
        arguments.output,
        source_revision=revision,
        timestamp=lambda: datetime.now(UTC).isoformat(),
        clock=time.perf_counter,
        attempt=arguments.attempt,
        max_bytes=arguments.dataset_byte_budget,
    )
    artifacts = render_hybrid_report(report, arguments.output, evidence=arguments.output)
    print(
        json.dumps(
            {
                "conclusion": report.conclusion,
                "figures": len(artifacts),
                "refitted": False,
                "main_forecasts_repeated": False,
                "default_promoted": False,
            },
            allow_nan=False,
        )
    )
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Mount standalone lazy run, query, exact-capacity lookup and presentation operations under one study owner.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Root parser command registry.

    Returns:
        None: Adds deterministic bounded operations without loading scientific libraries for help or architecture lookup.
    """
    command = commands.add_parser("hybrid-study", help="compare native contact-network depth, state hypotheses and pre-close outcomes")
    command.add_argument("--output", type=Path, default=Path("studies/hybrid-contact"), help="study root; place before the subcommand")
    leaves = command.add_subparsers(dest="hybrid_command", required=True)
    run = leaves.add_parser("run", help="reuse retained real whole-drop partitions; no collection or orders")
    run.add_argument("--source-report", type=Path, required=True)
    run.add_argument("--depths", type=int, nargs="+", default=tuple(range(1, 11)))
    run.add_argument("--seeds", type=int, nargs="+", default=(7, 19, 43))
    run.add_argument("--epochs", type=int, default=200)
    run.add_argument("--forecast-ms", type=float, default=100.0)
    run.add_argument("--candidates", type=int, default=64)
    run.add_argument("--history-frames", type=int, default=30)
    run.add_argument("--seconds", type=float, default=3600.0, help="overall local measurement, fitting and replay budget")
    run.set_defaults(handler=_run)
    architectures = leaves.add_parser("architectures", help="query exact-capacity shapes without fitting or scientific imports")
    architectures.add_argument("--depths", type=int, nargs="+", default=tuple(range(1, 11)))
    architectures.add_argument("--parameters", type=int, default=125)
    architectures.set_defaults(handler=_architectures)
    status = leaves.add_parser("status", help="read retained phase evidence without resuming")
    status.set_defaults(handler=_status)
    results = leaves.add_parser("results", help="query completed metrics without inference or fitting")
    results.add_argument("--phase", default="test")
    results.add_argument("--method-prefix", default="")
    results.add_argument("--limit", type=int, default=100)
    results.set_defaults(handler=_results)
    render = leaves.add_parser("render", help="render saved scores and measured examples without numerical replay")
    render.add_argument("--destination", type=Path, required=True)
    render.set_defaults(handler=_render)
    finish = leaves.add_parser("finish", help="complete validated saved main forecasts without refitting or repeating them")
    finish.add_argument("--source-report", type=Path, required=True)
    finish.add_argument("--attempt", default="001", help="new exclusive completion label; preserves earlier partial attempts")
    finish.set_defaults(handler=_finish)
