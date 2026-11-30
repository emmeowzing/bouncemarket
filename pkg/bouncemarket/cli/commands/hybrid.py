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


def _refine(arguments: argparse.Namespace) -> int:
    """
    Refine existing frozen contact laws on separate recorded cohorts without acquisition, orders or default mutation.

    Args:
        arguments (argparse.Namespace): Existing report, new captures/market events and bounded comparison controls.

    Returns:
        int: Zero after a complete numerical report, even when the candidate does not qualify for promotion.

    Raises:
        ValueError: If the checkout is dirty and cannot identify the committed experiment source.
    """
    import subprocess
    import time
    from datetime import UTC, datetime

    import torch

    from bouncemarket.learning.devices import selected_device
    from bouncemarket.studies.hybrid.records import RefinementSettings
    from bouncemarket.studies.hybrid.refinement import refine_contact_methods

    if subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout:
        raise ValueError("Commit the reviewed refinement source before running its source-bound comparison")
    if selected_device().type != "cpu":
        raise ValueError("Use --device cpu for the matched contact/default inference comparison")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    torch.set_num_threads(1)
    report = refine_contact_methods(
        arguments.prior_report,
        tuple(arguments.data),
        tuple(arguments.market_events),
        arguments.output,
        RefinementSettings(
            selection_rounds=arguments.selection_rounds,
            calibration_rounds=arguments.calibration_rounds,
            forecast_seconds=arguments.forecast_ms / 1000,
            total_seconds=arguments.seconds,
            methods=tuple(arguments.methods),
            candidate_counts=tuple(arguments.candidates or ()),
            history_windows=tuple(arguments.history_frames or ()),
            anchor_policies=tuple(arguments.anchor_policies),
        ),
        source_revision=revision,
        timestamp=lambda: datetime.now(UTC).isoformat(),
        clock=time.perf_counter,
        max_bytes=arguments.dataset_byte_budget,
    )
    import cattrs

    from bouncemarket.visualization.summaries import render_refinement_summary

    figures = render_refinement_summary(report, arguments.output)

    print(
        json.dumps(
            {
                "selected": report.selected,
                "decision": cattrs.unstructure(report.decision),
                "default_changed": False,
                "network_access": False,
                "orders": 0,
                "figures": len(figures),
            },
            allow_nan=False,
        )
    )
    return 0


def _refinement_results(arguments: argparse.Namespace) -> int:
    """
    Query validated refinement evidence without replaying motion or changing the selected candidate/default.

    Args:
        arguments (argparse.Namespace): Saved refinement root, phase, method prefix and maximum row count.

    Returns:
        int: Zero after bounded saved metrics and the actual qualification outcome are emitted.

    Raises:
        ValueError: If the requested row count is outside its supported range.
    """
    import cattrs

    from bouncemarket.studies.hybrid.refinement import read_refinement_report

    if not 1 <= arguments.limit <= 1000:
        raise ValueError("Select one through one thousand saved refinement metric rows")
    report = read_refinement_report(arguments.output / "refinement-report.json")
    metrics = tuple(item for item in report.metrics if item.phase == arguments.phase and item.method.startswith(arguments.method_prefix))
    logging.info("Read refinement evidence; returning %d/%d matching metric rows", min(len(metrics), arguments.limit), len(metrics))
    print(
        json.dumps(
            {
                "selected": report.selected,
                "metrics": cattrs.unstructure(metrics[: arguments.limit]),
                "matching_rows": len(metrics),
                "decision": cattrs.unstructure(report.decision),
                "default_changed": False,
            },
            allow_nan=False,
        )
    )
    return 0


def _refinement_export(arguments: argparse.Namespace) -> int:
    """
    Export reviewed saved comparison evidence and its plot without private account events or another forecast run.

    Args:
        arguments (argparse.Namespace): Exact original inputs and an unused owning-study export destination.

    Returns:
        int: Zero after public evidence and exact artifact receipts are retained.
    """
    from bouncemarket.studies.hybrid.refinement import export_refinement

    artifacts = export_refinement(
        arguments.output,
        arguments.prior_report,
        tuple(arguments.data),
        tuple(arguments.market_events),
        arguments.destination,
        max_bytes=arguments.dataset_byte_budget,
    )
    print(json.dumps({"artifacts": len(artifacts), "recomputed": False, "orders": 0}))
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
    refine = leaves.add_parser("refine", help="improve frozen contact inference on separate recorded cohorts; no collection or orders")
    refine.add_argument("--prior-report", type=Path, required=True)
    refine.add_argument("--data", type=Path, nargs="+", required=True, help="new capture directories in explicit capture order")
    refine.add_argument(
        "--market-events",
        type=Path,
        nargs="+",
        required=True,
        help="matching retained automation JSONL streams; only public quotes enter replay",
    )
    refine.add_argument(
        "--methods",
        nargs="+",
        choices=("published-physics", "native-shallow", "raw-shallow", "selected"),
        default=("published-physics", "native-shallow", "raw-shallow", "selected"),
    )
    refine.add_argument(
        "--candidates", type=int, nargs="+", help="explicit finite state populations; otherwise retain the prior population"
    )
    refine.add_argument("--history-frames", type=int, nargs="+", help="explicit history limits; otherwise retain the prior history")
    refine.add_argument("--anchor-policies", nargs="+", choices=("original", "recent-recovery"), default=("original", "recent-recovery"))
    refine.add_argument("--selection-rounds", type=int, default=20)
    refine.add_argument("--calibration-rounds", type=int, default=10)
    refine.add_argument("--forecast-ms", type=float, default=100.0)
    refine.add_argument("--seconds", type=float, default=1200.0)
    refine.set_defaults(handler=_refine)
    refinement_results = leaves.add_parser("refinement-results", help="query saved refinement scores and qualification without replay")
    refinement_results.add_argument("--phase", choices=("selection", "calibration", "confirmation"), default="confirmation")
    refinement_results.add_argument("--method-prefix", default="")
    refinement_results.add_argument("--limit", type=int, default=100)
    refinement_results.set_defaults(handler=_refinement_results)
    export = leaves.add_parser("refinement-export", help="export completed comparison plots, public rounds and sanitized announcements")
    export.add_argument("--prior-report", type=Path, required=True)
    export.add_argument("--data", type=Path, nargs="+", required=True)
    export.add_argument("--market-events", type=Path, nargs="+", required=True)
    export.add_argument("--destination", type=Path, required=True)
    export.set_defaults(handler=_refinement_export)
