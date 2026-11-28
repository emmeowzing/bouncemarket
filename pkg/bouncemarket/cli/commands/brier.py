"""
Configure matched-time Brier studies from declared evidence modes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bouncemarket.studies.brier.records import ForecastSeries
from bouncemarket.studies.brier.inputs import load_online_forecasts
from bouncemarket.studies.brier.replay import replay_forecasts

__all__ = ["configure_brier"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Select the declared evidence mode and render a bounded matched-time decomposition.

    Args:
        arguments (argparse.Namespace): Stored report or models/datasets, grouping, cadence, and output.

    Returns:
        int: Zero for shared evidence, one for an explicitly empty common cohort or interval.

    Raises:
        ValueError: If stored online and retrospective replay inputs are mixed or incomplete.
    """
    from bouncemarket.studies.brier.alignment import time_decomposition
    from bouncemarket.studies.brier.rendering import render_brier_study

    series: tuple[ForecastSeries, ...]
    digests: tuple[str, ...]
    if arguments.input is not None:
        if arguments.dataset or arguments.label and len(arguments.label) != 1:
            raise ValueError("Online report mode accepts one label and no replay datasets")
        method, digest = load_online_forecasts(
            arguments.input,
            max_bytes=arguments.dataset_byte_budget,
            label=arguments.label[0] if arguments.label else "Committed live NN",
        )
        series, digests = (method,), (digest,)
    else:
        if not arguments.dataset:
            raise ValueError("Fixed-model replay requires at least one captured dataset")
        import torch

        # The executable owns process-wide CPU settings; replay receives explicit values.
        torch.set_num_threads(1)
        series, digests = replay_forecasts(
            tuple(arguments.model),
            tuple(arguments.dataset),
            labels=tuple(arguments.label or ()),
            every=arguments.every,
            max_bytes=arguments.dataset_byte_budget,
        )
    study = time_decomposition(series, time_step=arguments.time_step, probability_decimals=arguments.probability_decimals)
    render_brier_study(study, arguments.output, source_sha256=digests)
    print(
        json.dumps(
            {"rounds": len(study.round_ids), "methods": len(study.curves), "study_written": True, "missing_reason": study.missing_reason}
        )
    )
    return 0 if study.curves else 1


def configure_brier(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register one lazy Brier-study leaf without importing PyTorch or Matplotlib.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning root parser registry.

    Returns:
        None: Adds stored online and matched replay modes to the ordinary dispatcher.
    """
    command = commands.add_parser("brier-study", help="plot reliability, resolution, and uncertainty versus round time")
    inputs = command.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="saved online-evaluation.json; no new forecasts are generated")
    inputs.add_argument("--model", type=Path, action="append", help="fixed model for retrospective replay; repeat for matched methods")
    command.add_argument("--dataset", type=Path, action="append", help="captured replay data, required with --model")
    command.add_argument("--label", action="append", help="one label per selected method")
    command.add_argument("--every", type=int, default=15, help="forecast frame stride for retrospective replay")
    command.add_argument("--time-step", type=float, default=0.25, help="shared motion-time checkpoint spacing in seconds")
    command.add_argument("--probability-decimals", type=int, help="explicitly round before decomposition; raw score is retained separately")
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(handler=_run)
