"""
Compose independent collection commands with shared audit logging and cancellation.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from bouncemarket_collector.history_commands import configure

__all__ = ["main"]


def _source(arguments: argparse.Namespace) -> int:
    """
    Fetch explicitly selected source or verify its cached identity without generation.

    Args:
        arguments (argparse.Namespace): Source operation and ignored cache destination.

    Returns:
        int: Zero after exact source verification and structured provenance output.
    """
    import cattrs

    from bouncemarket_collector.upstream import fetch_source, verify_source

    lock = fetch_source(arguments.source_cache) if arguments.source_operation == "fetch" else verify_source(arguments.source_cache)
    logging.info("Verified pinned upstream source %s", lock.revision)
    print(json.dumps(cattrs.unstructure(lock)))
    return 0


def _generate(arguments: argparse.Namespace) -> int:
    """
    Generate offline drops into an exclusively owned cache and publish bounded archives.

    Args:
        arguments (argparse.Namespace): Source/cache paths, target, physical settings and worker/shard budgets.

    Returns:
        int: Zero after the complete requested unique-drop count and verified-source archive receipt.

    Raises:
        ValueError: If cache ownership or runtime source guards fail.
    """
    import fcntl
    import subprocess
    from time import perf_counter

    import cattrs
    from bouncemarket.storage import publish_bytes
    from bouncemarket.trajectories.history_archives import pack_store
    from bouncemarket.trajectories.history_store import HistoryStore

    from bouncemarket_collector.generation import GenerationSettings, generate_history
    from bouncemarket_collector.upstream import generation_sources, verify_source

    lock = verify_source(arguments.source_cache)
    bindings = generation_sources()
    settings = GenerationSettings(
        arguments.seed,
        lock.gravity if arguments.gravity is None else arguments.gravity,
        lock.bounce if arguments.bounce is None else arguments.bounce,
        lock.nudge if arguments.nudge is None else arguments.nudge,
    )
    arguments.cache.parent.mkdir(parents=True, exist_ok=True)
    with arguments.cache.with_suffix(".lock").open("a") as owner:
        try:
            fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another collector owns this cache; wait for it or select a different cache") from error
        store = HistoryStore(arguments.cache)
        try:
            started = perf_counter()
            result = generate_history(arguments.source_cache, settings, store, records=arguments.records, workers=arguments.workers)
            elapsed = perf_counter() - started
            verify_source(arguments.source_cache)
            if generation_sources() != bindings:
                raise ValueError("Collection implementation changed during generation; cached drops remain available for review")
            manifest = pack_store(store, arguments.output, requested_records=arguments.records, max_shard_bytes=arguments.max_shard_bytes)
        finally:
            store.close()
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True)
    receipt = {
        "source": "synthetic",
        "upstream": cattrs.unstructure(lock),
        "settings": cattrs.unstructure(settings),
        "implementation_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "implementation_source_sha256": bindings,
        "workers": arguments.workers,
        "generation_wall_seconds": elapsed,
        "new_motion_seconds": int(result["new_frames"]) / lock.served_hz,
        "result": result,
        "archive": cattrs.unstructure(manifest),
        "network_during_generation": False,
        "namespace_adapter": "Only the upstream board import is redirected; upstream arithmetic and rounding are unchanged.",
        "deployment_scope": "Pinned public upstream defaults; this does not establish the deployed server's current configuration.",
    }
    publish_bytes((json.dumps(receipt, indent=2) + "\n").encode(), arguments.output / "generation.json")
    print(json.dumps(receipt))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """
    Parse one selected collection leaf without importing generation or fitting during help.

    Args:
        argv (Sequence[str] | None): Explicit arguments or process arguments by default.

    Returns:
        int: Shared command status with INFO/DEBUG stderr audit logs and JSON stdout.
    """
    from bouncemarket.cli.app import run
    from bouncemarket.cli.parser import configure_globals

    parser = argparse.ArgumentParser(description="Direct offline upstream drops and explicit public replay acquisition.")
    configure_globals(parser)
    parser.set_defaults(command="collector")
    leaves = parser.add_subparsers(dest="collector_command", required=True)
    source = leaves.add_parser("source", help="explicitly fetch or verify the two pinned pure game modules")
    source_leaves = source.add_subparsers(dest="source_operation", required=True)
    for operation in ("fetch", "info"):
        leaf = source_leaves.add_parser(operation)
        leaf.add_argument("--source-cache", type=Path, default=Path(".cache/collector/upstream"))
        leaf.set_defaults(handler=_source)
    generate = leaves.add_parser("generate", help="generate independent upstream drops offline, without real-time waiting")
    generate.add_argument("--source-cache", type=Path, default=Path(".cache/collector/upstream"))
    generate.add_argument("--cache", type=Path, default=Path(".cache/collector/generated.sqlite3"))
    generate.add_argument("--records", type=int, default=10000)
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--workers", type=int, default=4)
    generate.add_argument("--gravity", type=float)
    generate.add_argument("--bounce", type=float)
    generate.add_argument("--nudge", type=float)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--max-shard-bytes", type=int, default=100 * 1024 * 1024)
    generate.set_defaults(handler=_generate)
    configure(leaves)
    return run(parser, argv)
