"""
Declare symmetric rare-reversal and public quote decision studies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _corners(arguments: argparse.Namespace) -> int:
    """
    Study both corners using stored independent rounds and optional committed quotes.

    Args:
        arguments (argparse.Namespace): Original cohorts, fixed CPU model, thresholds and named output.

    Returns:
        int: Zero after local figures and evidence are written.
    """
    import torch

    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.studies.corners import render_corner_study

    torch.set_num_threads(1)
    report = render_corner_study(
        combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget),
        arguments.model,
        arguments.output,
        quotes_path=arguments.quotes,
        side_fraction=arguments.side_fraction,
        depth_fraction=arguments.depth_fraction,
    )
    print(json.dumps({"independent_rounds": report["independent_rounds"], "symmetric_counts": report["symmetric_counts"]}))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register a lightweight symmetric-corner analysis command.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds the stored-evidence corner study.
    """
    command = commands.add_parser("corner-study", help="study symmetric lower-corner reversals and pre-close quote decisions")
    command.add_argument("--dataset", type=Path, action="append", required=True)
    command.add_argument("--model", type=Path, required=True)
    command.add_argument("--quotes", type=Path)
    command.add_argument("--output", type=Path, default=Path("studies/corner-cases"))
    command.add_argument("--side-fraction", type=float, default=0.65)
    command.add_argument("--depth-fraction", type=float, default=0.65)
    command.set_defaults(handler=_corners)
