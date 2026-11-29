"""
Configure and execute the bounded synthetic CPU study.
"""

from __future__ import annotations

import argparse
import json

from bouncemarket.cli.configuration import _positive_integer

__all__ = ["configure"]


def _study(arguments: argparse.Namespace) -> int:
    """
    Run a bounded CPU study after command selection.

    Args:
        arguments (argparse.Namespace): Parsed study options.

    Returns:
        int: Zero after writing a JSON report to stdout.
    """
    import cattrs
    import torch

    from bouncemarket.studies.synthetic import StudyConfig, run_study

    # Own process-wide thread configuration at the executable boundary.
    torch.set_num_threads(arguments.threads)
    config = StudyConfig(arguments.seed, arguments.train_samples, arguments.test_samples, arguments.epochs)
    result = run_study(config)
    print(json.dumps(cattrs.unstructure(result), indent=2, allow_nan=False))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    study = commands.add_parser("study", help="evaluate a synthetic CPU classifier")
    study.add_argument("--seed", type=int, default=7)
    study.add_argument("--train-samples", type=int, default=1024)
    study.add_argument("--test-samples", type=int, default=256)
    study.add_argument("--epochs", type=int, default=100)
    study.add_argument("--threads", type=_positive_integer, default=1)
    study.set_defaults(handler=_study)
