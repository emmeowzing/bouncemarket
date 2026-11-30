"""
Expose bounded stochastic replay studies and saved evidence through lazy command handlers.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Admit clean committed source and execute one predeclared offline future/input study.

    Args:
        arguments (argparse.Namespace): Existing generated archive, fixed budgets and explicit owned destinations.

    Returns:
        int: Zero after frozen fits, mechanical evidence, scores and saved-data rendering complete.

    Raises:
        ValueError: If source is dirty or the dataset is outside the repository.
    """
    import subprocess
    from datetime import UTC, datetime
    from time import perf_counter

    import torch
    from bouncemarket_collector.upstream import verify_source

    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.learning.devices import selected_device
    from bouncemarket.studies.stochastic.experiment import archive_origin, build_plan, run_experiment
    from bouncemarket.studies.stochastic.plots import render_study
    from bouncemarket.studies.stochastic.provenance import study_sources
    from bouncemarket.studies.stochastic.records import ReplaySettings

    if subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout:
        raise ValueError("Commit reviewed experiment source before running the replay study")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    dataset = arguments.dataset.resolve()
    if not dataset.is_relative_to(Path.cwd().resolve()):
        raise ValueError("Select a repository-owned generated archive")
    definition = verify_source(arguments.source_cache)
    generation, archive = archive_origin(dataset, definition)
    settings = ReplaySettings(
        snapshot_drops=arguments.snapshot_drops,
        replays=arguments.replays,
        contact_pairs=arguments.contact_pairs,
        seeds=tuple(arguments.seeds),
        epochs=arguments.epochs,
        seed=arguments.seed,
        workers=arguments.workers,
        bootstrap_samples=arguments.bootstrap_samples,
    )
    rounds = combine_datasets((dataset,), max_bytes=arguments.dataset_byte_budget)
    plan = build_plan(
        rounds,
        generation=generation,
        definition=definition,
        settings=settings,
        source_revision=revision,
        recorded_at=datetime.now(UTC).isoformat(),
        source_hashes=study_sources(),
        archive_sha256=archive,
        dataset_reference=dataset.relative_to(Path.cwd().resolve()).as_posix(),
    )
    torch.set_num_threads(1)
    report = run_experiment(
        rounds,
        plan,
        arguments.output,
        source=arguments.source_cache,
        cache_root=arguments.cache_root,
        device=selected_device().type,
        clock=perf_counter,
        cancelled=lambda: bool(arguments.cancellation.requested),
        begin_cleanup=arguments.cancellation.begin_cleanup,
    )
    artifacts = render_study(arguments.output, arguments.output / "figures")
    if arguments.latency:
        from time import perf_counter_ns

        from bouncemarket.studies.latency import run_latency
        from bouncemarket.visualization.latency import render_latency

        inventory = {item.round_id: item for item in rounds}
        testing = tuple(inventory[parent] for parent in plan.test_ids)
        velocity = next(item for item in report.models if item.method == "velocity" and item.seed == plan.settings.seeds[0])
        latency_output = arguments.output / "latency"
        run_latency(
            testing,
            latency_output,
            model_path=arguments.output / velocity.path,
            devices=tuple(arguments.latency_devices),
            frames=arguments.latency_frames,
            clock=perf_counter_ns,
            recorded_at=datetime.now(UTC).isoformat(),
            source_revision=revision,
        )
        render_latency(latency_output / "data/frame-latency.jsonl", latency_output / "figures")
    print(
        json.dumps(
            {
                "source_revision": revision,
                "models": len(report.models),
                "replay_parents": len(plan.replay_ids),
                "cache_scope": report.cache_scope,
                "figures": artifacts,
                "orders": 0,
                "default_promoted": False,
            }
        )
    )
    return 0


def _query(arguments: argparse.Namespace) -> int:
    """
    Read bounded verified evidence without collection, fitting or mechanical simulation.

    Args:
        arguments (argparse.Namespace): Selected saved query and bounded row filters.

    Returns:
        int: Zero after compact JSON evidence is emitted.

    Raises:
        ValueError: If paging or requested model ownership is invalid.
    """
    import cattrs

    from bouncemarket.studies.stochastic.storage import owned_path, read_record, read_study

    if not 1 <= arguments.limit <= 100 or arguments.offset < 0:
        raise ValueError("Use one through 100 rows and a nonnegative offset")
    plan, report = read_study(arguments.output)
    if arguments.replay_action == "results":
        rows = cattrs.unstructure(report)
        # Raw predictions and model tensors have separate bounded queries; this response contains summaries only.
        selected = rows[arguments.section]
        payload: object = {
            "scope": report.scope,
            "total": len(selected),
            "rows": selected[arguments.offset : arguments.offset + arguments.limit],
        }
    elif arguments.replay_action == "snapshots":
        from bouncemarket.studies.stochastic.records import ParentReplay

        parents = read_record(owned_path(arguments.output, "data/mechanical-replays.json"), tuple[ParentReplay, ...])
        matched = [
            item.snapshot
            for parent in parents
            if parent.parent_id.startswith(arguments.parent_prefix)
            for item in parent.snapshots
            if arguments.depth is None or item.snapshot.depth == arguments.depth
        ]
        payload = {"total": len(matched), "snapshots": cattrs.unstructure(matched[arguments.offset : arguments.offset + arguments.limit])}
    else:
        from bouncemarket.learning.artifacts import load_model
        from bouncemarket.studies.stochastic.temporal import load_temporal

        runs = [item for item in report.models if item.method == arguments.method and item.seed == arguments.model_seed]
        if len(runs) != 1:
            raise ValueError("Select exactly one retained model and initialization")
        path = owned_path(arguments.output, runs[0].path)
        if arguments.method == "temporal":
            temporal, _ = load_temporal(path)
            tensors = [(name, tensor.detach().cpu().reshape(-1).tolist()) for name, tensor in temporal.named_parameters()]
        else:
            model, _ = load_model(path, device="cpu")
            tensors = [(name, tensor.detach().cpu().reshape(-1).tolist()) for name, tensor in model.named_parameters()]
        scalars = [(name, index, value) for name, values in tensors for index, value in enumerate(values)]
        payload = {
            "model": cattrs.unstructure(runs[0]),
            "total_scalars": len(scalars),
            "parameters": scalars[arguments.offset : arguments.offset + arguments.limit],
        }
    logging.info("Read bounded saved %s evidence from %d original test parents", arguments.replay_action, len(plan.test_ids))
    print(json.dumps(payload, allow_nan=False))
    return 0


def _render(arguments: argparse.Namespace) -> int:
    """
    Render existing numerical evidence into a new directory without inference or simulation.

    Args:
        arguments (argparse.Namespace): Saved source and new output directory.

    Returns:
        int: Zero after six artifact bindings are emitted.
    """
    from bouncemarket.studies.stochastic.plots import render_study

    print(json.dumps(render_study(arguments.output, arguments.destination)))
    return 0


def _status(arguments: argparse.Namespace) -> int:
    """
    Inspect existing resumable mechanical cache records without mutation.

    Args:
        arguments (argparse.Namespace): Exact scope, prefix and bounded paging.

    Returns:
        int: Zero after existing cache summaries are emitted.
    """
    from bouncemarket.studies.stochastic.cache import cache_inventory

    print(
        json.dumps(
            cache_inventory(
                arguments.cache_root, arguments.cache_scope, prefix=arguments.parent_prefix, offset=arguments.offset, limit=arguments.limit
            )
        )
    )
    return 0


def _verify(arguments: argparse.Namespace) -> int:
    """
    Check exact original and resumed native arithmetic without fitting or network access.

    Args:
        arguments (argparse.Namespace): Verified source cache and bounded launch-case count.

    Returns:
        int: Zero after original frames and three continuation suffixes per launch agree exactly.

    Raises:
        ValueError: If workload, source or any continuation violates its declared contract.
    """
    from bouncemarket_collector.generation import GenerationSettings, launch_inputs
    from bouncemarket_collector.replay import continuation_draws, simulate_state, state_at_frame, verify_launch
    from bouncemarket_collector.upstream import verify_source

    from bouncemarket.game.layout import canonical_board

    if not 1 <= arguments.cases <= 128:
        raise ValueError("Use one through 128 native acceptance launches")
    definition = verify_source(arguments.source_cache)
    settings = GenerationSettings(seed=arguments.seed)
    continuations = 0
    logging.info("Checking %d exact native launch/continuation cases", arguments.cases)
    for index in range(arguments.cases):
        launch = launch_inputs(settings, index, canonical_board().width)
        trace = verify_launch(arguments.source_cache, definition, settings, launch)
        for frame in sorted({1, len(trace.frames) // 2, len(trace.frames) - 2}):
            state = state_at_frame(trace, frame, definition)
            resumed = simulate_state(
                arguments.source_cache, definition, settings, state, continuation_draws(trace, state, launch.nudge_seed)
            )
            if (
                resumed.frames != trace.frames[frame:]
                or resumed.outcome != trace.outcome
                or resumed.terminal != trace.terminal
                or resumed.contacts != tuple(contact for contact in trace.contacts if contact.step > state.step)
            ):
                raise ValueError("Native continuation differs from the exact original frame/state/contact suffix")
            continuations += 1
    print(json.dumps({"launches": arguments.cases, "exact_continuations": continuations, "upstream_revision": definition.revision}))
    logging.info("Verified all original full-state paths and continuation suffixes")
    return 0


def _promote(arguments: argparse.Namespace) -> int:
    """
    Apply an explicitly requested retained-checkpoint promotion without game or Git effects.

    Args:
        arguments (argparse.Namespace): Saved study, original dataset, expected baseline and explicit model destination.

    Returns:
        int: Zero after guarded replacement and retained model/selection receipts.
    """
    from datetime import UTC, datetime

    import cattrs

    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.studies.stochastic.promotion import promote_position

    receipt = promote_position(
        arguments.output,
        arguments.destination,
        combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget),
        expected_sha256=arguments.expected_baseline_sha256,
        recorded_at=datetime.now(UTC).isoformat(),
    )
    print(json.dumps(cattrs.unstructure(receipt), allow_nan=False))
    return 0


def _default_plots(arguments: argparse.Namespace) -> int:
    """
    Render the explicitly promoted checkpoint from its retained model and prediction evidence.

    Args:
        arguments (argparse.Namespace): Completed study and new presentation destination.

    Returns:
        int: Zero after exact weights, topology and original-test plot receipts are emitted.
    """
    from bouncemarket.studies.stochastic.default_plots import render_default

    print(json.dumps(render_default(arguments.output, arguments.destination)))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register one lightweight study group with independent lazy leaves.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning root command registry.

    Returns:
        None: Adds declarations without importing scientific runtimes.
    """
    parser = commands.add_parser("replay-study", help="Measure future pin randomness and causal motion-input comparisons")
    parser.add_argument("--output", type=Path, default=Path("build/stochastic-replay"))
    parser.add_argument("--source-cache", type=Path, default=Path(".cache/collector/upstream"))
    parser.add_argument("--cache-root", type=Path, default=Path(".cache/stochastic-replay"))
    actions = parser.add_subparsers(dest="replay_action", required=True)
    promote = actions.add_parser("promote", help="Atomically promote the validation-selected position checkpoint, preserving prior bytes")
    promote.add_argument("--dataset", type=Path, action="append", required=True)
    promote.add_argument("--destination", type=Path, default=Path("pkg/bouncemarket/assets/default-model.json"))
    promote.add_argument("--expected-baseline-sha256", required=True)
    promote.set_defaults(handler=_promote)
    default_plots = actions.add_parser(
        "default-plots", help="Render exact promoted weights, topology and retained test scores without fitting"
    )
    default_plots.add_argument("--destination", type=Path, required=True)
    default_plots.set_defaults(handler=_default_plots)
    verify = actions.add_parser("verify-engine", help="Check exact original and resumed native physics without fitting")
    verify.add_argument("--cases", type=int, default=8)
    verify.add_argument("--seed", type=int, default=7)
    verify.set_defaults(handler=_verify)
    run = actions.add_parser("run", help="Fit all causal-input controls and replay a fixed independent test subset")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--dataset-byte-budget", type=int, default=2 * 1024**3)
    run.add_argument("--snapshot-drops", type=int, default=128)
    run.add_argument("--replays", type=int, default=128)
    run.add_argument("--contact-pairs", type=int, default=16)
    run.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 43])
    run.add_argument("--epochs", type=int, default=200)
    run.add_argument("--seed", type=int, default=43)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--bootstrap-samples", type=int, default=1000)
    run.add_argument("--latency", action="store_true", help="also trace preloaded velocity MLP receive-to-decision stages")
    run.add_argument("--latency-devices", nargs="+", choices=("cpu", "mps", "cuda"), default=["cpu", "mps"])
    run.add_argument("--latency-frames", type=int, default=1000)
    run.set_defaults(handler=_run)
    for name in ("results", "snapshots", "parameters", "status"):
        query = actions.add_parser(name, help=f"Read bounded saved {name} without recomputation")
        query.add_argument("--limit", type=int, default=10)
        query.add_argument("--offset", type=int, default=0)
        if name in {"status", "snapshots"}:
            query.add_argument("--parent-prefix", default="")
        if name == "status":
            query.add_argument("--cache-scope", required=True)
            query.set_defaults(handler=_status)
        else:
            query.set_defaults(handler=_query)
        if name == "results":
            query.add_argument(
                "--section",
                choices=(
                    "models",
                    "partition_scores",
                    "paired_gains",
                    "ceilings",
                    "expected_scores",
                    "contacts",
                    "noise_off",
                    "convergence",
                    "velocity",
                ),
                default="ceilings",
            )
        elif name == "snapshots":
            query.add_argument("--depth", type=float)
        elif name == "parameters":
            query.add_argument("--method", choices=("position", "velocity", "temporal"), required=True)
            query.add_argument("--model-seed", type=int, default=7)
    render = actions.add_parser("render", help="Redraw only existing saved evidence into a new directory")
    render.add_argument("--destination", type=Path, required=True)
    render.set_defaults(handler=_render)
