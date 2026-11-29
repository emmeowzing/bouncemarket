"""
Declare one explicit local acquisition, training and live-evaluation campaign.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _refresh(arguments: argparse.Namespace) -> int:
    """
    Run every study locally using selected history and one shared later live sample.

    Args:
        arguments (argparse.Namespace): Observer, history selection, workloads and new output directory.

    Returns:
        int: Zero only when the requested independent live test target was reached.

    Raises:
        ValueError: If the named-study destination already contains evidence.
    """
    from bouncemarket.cli.configuration import player_config
    from bouncemarket.studies.refresh import RefreshConfig, run_refresh
    from bouncemarket.visualization.organization import copy_study_inputs
    from bouncemarket.visualization.saved import render_saved_studies

    if arguments.studies_output.exists() and any(arguments.studies_output.iterdir()):
        raise ValueError("Choose an empty named-studies destination before starting the refresh")
    settings = RefreshConfig(
        arguments.output,
        tuple(arguments.share_id),
        arguments.development_rounds,
        arguments.test_rounds,
        arguments.seconds,
        arguments.seed,
        arguments.epochs,
        arguments.prediction_stride,
        arguments.development_dataset,
    )
    report = run_refresh(player_config(arguments), settings)
    datasets = (
        settings.development_dataset or settings.output / "development",
        settings.output / "history",
        settings.output / "live/rounds",
    )
    render_saved_studies(settings.output, datasets, arguments.studies_output)
    copy_study_inputs(arguments.studies_output, datasets, str(report["started_at"])[:10])
    print(json.dumps({"refresh_report": str(arguments.output / "refresh.json"), "target_reached": report["target_reached"]}))
    return 0 if report["target_reached"] else 1


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register the refresh without importing scientific or network runtimes.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds the bounded campaign parser and selected handler.
    """
    command = commands.add_parser("refresh", help="refresh history, train CPU methods, and collect matched live forecasts and local plots")
    command.add_argument("--base-url", required=True)
    command.add_argument("--player-key", type=Path)
    command.add_argument("--share-id", action="append", required=True, help="same selected public historical segment; repeat as needed")
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--studies-output", type=Path, default=Path("studies"), help="empty root for named studies and dated raw data")
    command.add_argument("--development-rounds", type=int, default=20)
    command.add_argument("--test-rounds", type=int, default=10)
    command.add_argument(
        "--development-dataset", type=Path, help="explicit existing live collection instead of acquiring development again"
    )
    command.add_argument("--seconds", type=float, default=1200.0)
    command.add_argument("--seed", type=int, default=7)
    command.add_argument("--epochs", type=int, default=200)
    command.add_argument("--prediction-stride", type=int, default=30)
    command.set_defaults(handler=_refresh)
