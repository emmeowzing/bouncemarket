"""
Declare offline minimal-neural comparison and explicit saved-report rendering without eager scientific imports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _minimal(arguments: argparse.Namespace) -> int:
    """
    Resolve CPU policy and retained source once before fitting or re-rendering the two separate tiny-neural roles.

    Args:
        arguments (argparse.Namespace): Prior report or saved minimal report, new output and bounded study settings.

    Returns:
        int: Zero after both tracks and their explicit uncertainty evidence are retained.

    Raises:
        ValueError: If a replay destination or required retained file is invalid.
    """
    import subprocess
    from datetime import UTC, datetime

    import torch

    from bouncemarket.storage import publish_bytes
    from bouncemarket.studies.minimal.operations import run_minimal_study
    from bouncemarket.studies.minimal.records import MinimalSettings
    from bouncemarket.studies.minimal.rendering import render_minimal_report
    from bouncemarket.studies.minimal.storage import read_minimal_report

    torch.set_num_threads(1)
    if arguments.report is not None:
        report = read_minimal_report(arguments.report)
        if arguments.output.exists() and any(arguments.output.iterdir()):
            raise ValueError("Choose a new empty minimal-neural replay directory")
        data = arguments.output / "data"
        data.mkdir(parents=True, exist_ok=True)
        source = arguments.report.parent
        names = (
            "minimal-report.json",
            "specification.json",
            "frozen-models.json",
            *(f"{prefix}-{item.key}.json" for item in report.classifiers for prefix in ("model", "validation")),
        )
        for name in names:
            path = source / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024**2:
                raise ValueError("Minimal-neural replay requires its original regular retained report and model files")
            publish_bytes(path.read_bytes(), data / name)
    else:
        settings = MinimalSettings(
            tuple(arguments.times),
            arguments.primary_seconds,
            arguments.epochs,
            arguments.seed,
            arguments.bootstrap_samples,
            arguments.quantization,
            arguments.allow_synthetic,
        )
        revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        report = run_minimal_study(
            arguments.source_report,
            arguments.output,
            settings,
            source_revision=revision,
            timestamp=lambda: datetime.now(UTC).isoformat(),
            max_bytes=arguments.dataset_byte_budget,
        )
    artifacts = render_minimal_report(report, arguments.output)
    print(
        json.dumps(
            {
                "conclusion": report.conclusion,
                "figures_and_receipts": len(artifacts),
                "output": str(arguments.output),
                "network_access": False,
                "orders": False,
            }
        )
    )
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register the two-track offline comparison without importing Torch, SciPy or Matplotlib.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds explicit run and saved-report inputs to the supported CLI.
    """
    command = commands.add_parser(
        "minimal-study", help="compare tiny standalone trajectory classifiers and a separate five-parameter contact NN"
    )
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-report", type=Path, help="retained necessity-report.json with original owned round copies")
    source.add_argument("--report", type=Path, help="saved minimal-report.json; render without fitting")
    command.add_argument("--output", type=Path, default=Path("studies/minimal-nn"))
    command.add_argument("--times", type=float, nargs="+", default=(1.0, 2.0, 3.0, 4.0))
    command.add_argument("--primary-seconds", type=float, default=3.0)
    command.add_argument("--epochs", type=int, default=200)
    command.add_argument("--seed", type=int, default=7)
    command.add_argument("--bootstrap-samples", type=int, default=1000)
    command.add_argument("--quantization", type=float, default=0.1)
    command.add_argument("--allow-synthetic", action="store_true", help="admit a separate all-synthetic control explicitly")
    command.set_defaults(handler=_minimal)
