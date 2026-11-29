"""
Declare bounded neural backend diagnostics without loading tensor runtimes for help.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Resolve the measurement clock and execute requested local backends without training.

    Args:
        arguments (argparse.Namespace): Explicit devices, workloads and optional new report destination.

    Returns:
        int: Zero after completed synchronized measurements and optional exclusive JSON publication.
    """
    import time
    from datetime import UTC, datetime

    import cattrs
    import torch

    from bouncemarket.learning.benchmark import benchmark_neural
    from bouncemarket.storage import publish_bytes
    from bouncemarket.trajectories.serialization import load_trajectory

    torch.set_num_threads(arguments.threads)
    report = benchmark_neural(
        tuple(arguments.devices),
        tuple(arguments.batches),
        clock=time.perf_counter,
        recorded_utc=datetime.now(UTC).isoformat(),
        iterations=arguments.iterations,
        warmup=arguments.warmup,
        model_path=arguments.model,
        necessity_report=arguments.necessity_report,
        trajectory=load_trajectory(arguments.trajectory) if arguments.trajectory is not None else None,
    )
    data = json.dumps(cattrs.unstructure(report), indent=2, allow_nan=False)
    if arguments.output is not None:
        publish_bytes(data.encode() + b"\n", arguments.output)
    print(data)
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register explicit inference timing with separate batch and transfer scopes.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Existing root command registry.

    Returns:
        None: Adds a lazy bounded benchmark leaf with no game or paid-runner side effects.
    """
    command = commands.add_parser("benchmark-neural", help="measure completed CPU, Metal or CUDA inference separately from physics")
    command.add_argument("--devices", nargs="+", choices=("cpu", "mps", "cuda"), default=["cpu"])
    command.add_argument("--batches", nargs="+", type=int, default=[1, 64, 4096])
    command.add_argument("--iterations", type=int, default=100)
    command.add_argument("--warmup", type=int, default=20)
    command.add_argument("--threads", type=int, choices=range(1, 17), default=1)
    command.add_argument("--model", type=Path)
    command.add_argument("--necessity-report", type=Path, help="benchmark the actual frozen contact models from this report")
    command.add_argument("--trajectory", type=Path, help="also time causal-prefix feature extraction and scalar prediction")
    command.add_argument("--output", type=Path, help="new JSON report; existing evidence is never overwritten")
    command.set_defaults(handler=_run)
