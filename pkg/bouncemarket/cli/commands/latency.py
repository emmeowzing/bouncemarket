"""
Expose receive-to-decision latency measurements and two saved-data views through independent lazy leaves.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Measure retained causal observations on explicit local backends with preloaded frozen weights.

    Args:
        arguments (argparse.Namespace): Existing dataset/model inputs, explicit devices and bounded frame budget.

    Returns:
        int: Zero after raw trace, source receipts and both saved-data plots are published locally.

    Raises:
        ValueError: If source is dirty or no retained input is selected.
    """
    import subprocess
    from datetime import UTC, datetime
    from time import perf_counter_ns

    import cattrs
    import torch

    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.studies.latency import run_latency
    from bouncemarket.trajectories.serialization import load_trajectory
    from bouncemarket.visualization.latency import render_latency

    if subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout:
        raise ValueError("Commit reviewed source before measuring pipeline latency")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if not arguments.dataset and not arguments.trajectory:
        raise ValueError("Select at least one existing dataset or trajectory")
    rounds = (
        combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget)
        if arguments.dataset
        else tuple(load_trajectory(path) for path in arguments.trajectory)
    )
    if arguments.test_study is not None:
        from bouncemarket.learning.fingerprints import dataset_fingerprint
        from bouncemarket.studies.stochastic.storage import read_study

        plan, _ = read_study(arguments.test_study)
        if dataset_fingerprint(rounds) != plan.input_sha256:
            raise ValueError("Latency test selection requires the exact original replay-study dataset")
        inventory = {item.round_id: item for item in rounds}
        rounds = tuple(inventory[parent] for parent in plan.test_ids)
    torch.set_num_threads(arguments.threads)
    report = run_latency(
        rounds,
        arguments.output,
        model_path=arguments.model,
        devices=tuple(arguments.devices),
        frames=arguments.frames,
        clock=perf_counter_ns,
        recorded_at=datetime.now(UTC).isoformat(),
        source_revision=revision,
        buffer_frames=arguments.buffer_frames,
    )
    artifacts = render_latency(arguments.output / "data/frame-latency.jsonl", arguments.output / "figures")
    print(
        json.dumps({"devices": cattrs.unstructure(report.summary.devices), "figures": artifacts, "source_revision": revision, "orders": 0})
    )
    return 0


def _read(arguments: argparse.Namespace) -> int:
    """
    Query or render retained trace evidence without running a model or contacting the game.

    Args:
        arguments (argparse.Namespace): Explicit trace path and bounded query or new rendering destination.

    Returns:
        int: Zero after compact structured evidence or both artifact digests are emitted.

    Raises:
        ValueError: If frame paging is outside its supported domain.
    """
    import cattrs

    from bouncemarket.studies.latency import read_latency_report, read_timings, timing_summary

    if arguments.latency_action == "render":
        from bouncemarket.visualization.latency import render_latency

        payload: object = render_latency(arguments.trace, arguments.destination)
    else:
        timings = read_timings(arguments.trace)
        if arguments.latency_action == "frames":
            if not 0 <= arguments.offset or not 1 <= arguments.limit <= 100:
                raise ValueError("Use nonnegative frame offsets and one through 100 rows")
            selected = tuple(item for item in timings if arguments.device is None or item.device == arguments.device)
            payload = {
                "matching_frames": len(selected),
                "frames": cattrs.unstructure(selected[arguments.offset : arguments.offset + arguments.limit]),
            }
        else:
            report_path = arguments.trace.with_name("latency-report.json")
            payload = read_latency_report(report_path).to_wire() if report_path.exists() else timing_summary(timings)
    logging.info("Read saved latency %s without inference or network work", arguments.latency_action)
    print(json.dumps(cattrs.unstructure(payload), allow_nan=False))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register independent local measurement and read-only trace leaves without importing scientific runtimes.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning root command registry.

    Returns:
        None: Declares explicit CPU/Metal/CUDA measurements and bounded saved-data queries.
    """
    parser = commands.add_parser("latency-study", help="Plot completed receive-to-decision stages and absolute frame latency spread")
    parser.add_argument("--output", type=Path, default=Path("build/pipeline-latency"))
    actions = parser.add_subparsers(dest="latency_action", required=True)
    run = actions.add_parser("run", help="Replay stored public frames through preloaded CPU/GPU models without orders or network")
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", type=Path, action="append")
    inputs.add_argument("--trajectory", type=Path, action="append")
    run.add_argument("--model", type=Path)
    run.add_argument(
        "--test-study", type=Path, help="verify the original dataset and replay the named study's held-out drops in its exact order"
    )
    run.add_argument("--devices", nargs="+", choices=("cpu", "mps", "cuda"), default=["cpu"])
    run.add_argument("--frames", type=int, default=1000)
    run.add_argument("--buffer-frames", type=int, default=120)
    run.add_argument("--threads", type=int, choices=range(1, 17), default=1)
    run.set_defaults(handler=_run)
    for name in ("results", "frames", "render"):
        leaf = actions.add_parser(name, help=f"Read saved latency {name} without model execution")
        leaf.add_argument("--trace", type=Path, required=True)
        if name == "render":
            leaf.add_argument("--destination", type=Path, required=True)
        elif name == "frames":
            leaf.add_argument("--device", choices=("cpu", "mps", "cuda"))
            leaf.add_argument("--offset", type=int, default=0)
            leaf.add_argument("--limit", type=int, default=10)
        leaf.set_defaults(handler=_read)
