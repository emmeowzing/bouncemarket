"""
Expose lazy offline boundary comparisons and read-only saved-evidence queries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Resolve source identity, clocks and predeclared choices at the command boundary.

    Args:
        arguments (argparse.Namespace): Earlier cohort report, new output and bounded numerical settings.

    Returns:
        int: Zero after retained measurements and simulation-free figures are complete.
    """
    import subprocess
    import time
    from datetime import UTC, datetime

    from bouncemarket.studies.boundary.operations import run_study
    from bouncemarket.studies.boundary.records import BoundarySettings
    from bouncemarket.studies.boundary.rendering import render_report

    settings = BoundarySettings(
        times=tuple(arguments.times),
        budgets=tuple(value / 1000 for value in arguments.budgets_ms),
        primary_seconds=arguments.primary_seconds,
        primary_budget=arguments.primary_ms / 1000,
        total_seconds=arguments.seconds,
    )
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    report = run_study(
        arguments.cohort_report,
        arguments.output,
        settings,
        source_revision=revision,
        clock=time.perf_counter,
        timestamp=lambda: datetime.now(UTC).isoformat(),
    )
    artifacts = render_report(report, arguments.output)
    print(json.dumps({"conclusion": report.conclusion, "artifacts": artifacts, "orders_submitted": 0, "rounds_collected": 0}))
    return 0


def _query(arguments: argparse.Namespace) -> int:
    """
    Inspect bounded local evidence without resuming computation or refreshing sources.

    Args:
        arguments (argparse.Namespace): Existing study root and selected query leaf.

    Returns:
        int: Zero for a status or completed result; one when requested results remain incomplete.
    """
    import cattrs

    from bouncemarket.studies.boundary.storage import read_report

    path = arguments.output / "data/boundary-report.json"
    if arguments.boundary_command == "status":
        print(
            json.dumps(
                {"complete": path.is_file(), "started": (arguments.output / "data/specification.json").is_file(), "network_access": False}
            )
        )
        return 0
    if not path.is_file():
        print(json.dumps({"available": False, "reason": "Complete boundary evidence has not been retained"}))
        return 1
    report = read_report(path)
    print(
        json.dumps(
            {
                "available": True,
                "conclusion": report.conclusion,
                "metrics": cattrs.unstructure(report.metrics),
                "gains": cattrs.unstructure(report.gains),
            },
            allow_nan=False,
        )
    )
    return 0


def _render(arguments: argparse.Namespace) -> int:
    """
    Export saved measurements without simulation, fitting or new collection.

    Args:
        arguments (argparse.Namespace): Existing report root and new presentation destination.

    Returns:
        int: Zero after the saved-data presentation and receipts are retained.
    """
    from bouncemarket.studies.boundary.rendering import render_report
    from bouncemarket.studies.boundary.storage import read_report

    report = read_report(arguments.output / "data/boundary-report.json")
    artifacts = render_report(report, arguments.destination)
    print(json.dumps({"artifacts": artifacts, "forecasts_recomputed": False, "recollected": False, "retrained": False}))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register explicit numerical execution and independent evidence-query leaves without heavy imports.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Root command registry.

    Returns:
        None: Adds the boundary-study run/status/results/render command family.
    """
    command = commands.add_parser("boundary-study", help="compare launch-boundary resolution and mass-weighted forecasts on stored drops")
    command.add_argument("--output", type=Path, required=True)
    leaves = command.add_subparsers(dest="boundary_command", required=True)
    run = leaves.add_parser("run", help="replay a prior test cohort and validation-only launch zooms; no collection, fitting or orders")
    run.add_argument("--cohort-report", type=Path, required=True, help="earlier necessity report with adjacent retained round copies")
    run.add_argument("--times", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    run.add_argument("--budgets-ms", type=float, nargs="+", default=[25.0, 100.0, 250.0])
    run.add_argument("--primary-seconds", type=float, default=1.0)
    run.add_argument("--primary-ms", type=float, default=100.0)
    run.add_argument("--seconds", type=float, default=300.0)
    run.set_defaults(handler=_run)
    for name in ("status", "results"):
        leaf = leaves.add_parser(name, help="read retained evidence without numerical replay")
        leaf.set_defaults(handler=_query)
    render = leaves.add_parser("render", help="restyle saved measurements without simulation or collection")
    render.add_argument("--destination", type=Path, required=True)
    render.set_defaults(handler=_render)
