"""
Declare bounded offline price, calibration and paper-exposure research with lazy scientific imports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Freeze the declared experiment from a clean source revision before evaluating a later recorded cohort.

    Args:
        arguments (argparse.Namespace): Explicit source directories, original quote streams and bounded cohort counts.

    Returns:
        int: Zero after source-bound numerical evidence and all study figures are retained.

    Raises:
        ValueError: If the source checkout is dirty or the selected device is not CPU.
    """
    import subprocess
    from datetime import UTC, datetime

    import torch

    from bouncemarket.learning.devices import selected_device
    from bouncemarket.studies.opportunity.operations import run_opportunity_study
    from bouncemarket.studies.opportunity.records import OpportunitySettings
    from bouncemarket.studies.opportunity.rendering import render_opportunity_report

    if selected_device().type != "cpu":
        raise ValueError("Opportunity replay requires CPU; the basic NN and its weights remain fixed")
    dirty = subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout
    if dirty:
        raise ValueError("Commit the study implementation before freezing its experiment source")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    torch.set_num_threads(1)
    settings = OpportunitySettings(
        calibration_rounds=arguments.calibration_rounds,
        selection_rounds=arguments.selection_rounds,
        minimum_confirmation=arguments.minimum_confirmation,
        initial_points=arguments.initial_points,
    )
    report = run_opportunity_study(
        tuple(arguments.development),
        tuple(arguments.confirmation),
        tuple(arguments.market_events),
        arguments.output,
        settings,
        source_revision=revision,
        timestamp=lambda: datetime.now(UTC).isoformat(),
        model_path=arguments.model,
        max_bytes=arguments.dataset_byte_budget,
    )
    artifacts = render_opportunity_report(report, arguments.output)
    print(json.dumps({"qualified": report.qualifies, "reasons": report.reasons, "figures": len(artifacts), "orders": 0}))
    return 0


def _status(arguments: argparse.Namespace) -> int:
    """
    Inspect the retained phase without collection, fitting or source refresh.

    Args:
        arguments (argparse.Namespace): Existing or absent named-study root.

    Returns:
        int: Zero after bounded structured status output.
    """
    from bouncemarket.studies.opportunity.operations import study_status

    print(json.dumps(study_status(arguments.output)))
    return 0


def _results(arguments: argparse.Namespace) -> int:
    """
    Recompute saved policy evidence and print one bounded phase and entry scenario.

    Args:
        arguments (argparse.Namespace): Saved study, selected phase and nominal cutoff.

    Returns:
        int: Zero after at most sixteen matched policy summaries.
    """
    from bouncemarket.studies.opportunity.operations import read_opportunity_report

    report = read_opportunity_report(arguments.output)
    rows = report.selection if arguments.phase == "selection" else report.confirmation
    print(
        json.dumps(
            {
                "qualified": report.qualifies,
                "reasons": report.reasons,
                "paired_gain": report.paired_gain,
                "descriptive_bootstrap_interval": report.paired_interval,
                "bounded_conditional_gain_interval": report.bounded_gain_interval,
                "policies": [
                    {
                        "key": item.policy.key,
                        "rounds": item.rounds,
                        "open": item.eligible,
                        "trades": item.trades,
                        "net_points": item.net_points,
                        "maximum_drawdown": item.maximum_drawdown,
                        "final_points": item.final_points,
                    }
                    for item in rows
                    if item.seconds == arguments.seconds
                ],
            },
            allow_nan=False,
        )
    )
    return 0


def _priorities(arguments: argparse.Namespace) -> int:
    """
    Query supported calibration-only targeting scores without refreshing or applying them to training.

    Args:
        arguments (argparse.Namespace): Saved study and bounded result limit.

    Returns:
        int: Zero after explicit supported and missing region counts.

    Raises:
        ValueError: If the requested result limit is outside one through one hundred.
    """
    import cattrs

    from bouncemarket.studies.opportunity.operations import read_opportunity_report

    if not 1 <= arguments.limit <= 100:
        raise ValueError("Use a priority result limit from one through one hundred")
    report = read_opportunity_report(arguments.output)
    supported = sorted(
        (item for item in report.priorities if item.sensitivity is not None),
        key=lambda item: (-(item.sensitivity or 0), item.row, item.column),
    )
    print(
        json.dumps(
            {
                "advisory_only": True,
                "source_phase": "calibration",
                "unsupported_cells": len(report.priorities) - len(supported),
                "cells": cattrs.unstructure(supported[: arguments.limit]),
            },
            allow_nan=False,
        )
    )
    return 0


def _render(arguments: argparse.Namespace) -> int:
    """
    Copy only allowlisted numerical evidence into a new destination and redraw without inference.

    Args:
        arguments (argparse.Namespace): Existing study and unused rendering destination.

    Returns:
        int: Zero after all numerical inputs and plots are retained.
    """
    from bouncemarket.studies.opportunity.rendering import replay_opportunity_report

    print(json.dumps({"artifacts": replay_opportunity_report(arguments.output, arguments.destination), "inference": False}))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register the offline study and its read-only queries without importing scientific runtimes.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning parse-once command registry.

    Returns:
        None: Adds run, status, results, priorities and render leaves.
    """
    command = commands.add_parser("opportunity-study", help="study recorded prices, conservative NN screens and paper exposure")
    command.add_argument("--output", type=Path, default=Path("studies/opportunity-edge"))
    leaves = command.add_subparsers(dest="opportunity_action", required=True)
    run = leaves.add_parser("run", help="freeze development choices and evaluate a separate later recorded cohort")
    run.add_argument("--development", type=Path, nargs="+", required=True)
    run.add_argument("--confirmation", type=Path, nargs="+", required=True)
    run.add_argument("--market-events", type=Path, nargs="+", required=True)
    run.add_argument("--model", type=Path)
    run.add_argument("--calibration-rounds", type=int, default=60)
    run.add_argument("--selection-rounds", type=int, default=30)
    run.add_argument("--minimum-confirmation", type=int, default=20)
    run.add_argument("--initial-points", type=float, default=10.0)
    run.set_defaults(handler=_run)
    leaves.add_parser("status", help="inspect retained state without starting work").set_defaults(handler=_status)
    results = leaves.add_parser("results", help="recompute bounded saved policy summaries")
    results.add_argument("--phase", choices=("selection", "confirmation"), default="confirmation")
    results.add_argument("--seconds", type=float, default=3.0)
    results.set_defaults(handler=_results)
    priorities = leaves.add_parser("priorities", help="query advisory calibration-only targeting scores")
    priorities.add_argument("--limit", type=int, default=20)
    priorities.set_defaults(handler=_priorities)
    render = leaves.add_parser("render", help="redraw allowlisted saved evidence without inference")
    render.add_argument("--destination", type=Path, required=True)
    render.set_defaults(handler=_render)
