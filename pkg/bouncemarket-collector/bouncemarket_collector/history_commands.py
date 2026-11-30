"""
Declare shared cached-history acquisition, packing and bounded query commands.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

__all__ = ["configure", "configure_pull"]


def _pull(arguments: argparse.Namespace) -> int:
    """
    Cache supplied public cards and publish the actual complete-drop inventory.

    Args:
        arguments (argparse.Namespace): Explicit source, bounded target, cache and archive destination.

    Returns:
        int: Zero on target completion, or one after publishing honest partial evidence.

    Raises:
        ValueError: If the cached numerical inventory exceeds the selected allocation budget.
    """
    import cattrs
    from bouncemarket.trajectories.history_archives import pack_history
    from bouncemarket.trajectories.history_store import HistoryStore

    from bouncemarket_collector.history import public_ids, pull_history

    store = HistoryStore(arguments.cache)
    try:
        result: dict[str, object] = dict(
            pull_history(
                arguments.base_url, public_ids(arguments.manifest), store, records=arguments.records, page_size=arguments.page_size
            )
        )
        _, size = store.inventory()
        if size > arguments.dataset_byte_budget:
            raise ValueError("Cached history exceeds the selected aggregate numerical-byte budget")
        records = tuple(store.records(limit=arguments.records))
        if records:
            result["archive"] = cattrs.unstructure(
                pack_history(
                    records,
                    arguments.output,
                    requested_records=arguments.records,
                    source_exhausted=bool(result["source_exhausted"]),
                    max_shard_bytes=arguments.max_shard_bytes,
                )
            )
        print(json.dumps(result))
    finally:
        store.close()
    return 1 if result["source_exhausted"] else 0


def _pack(arguments: argparse.Namespace) -> int:
    """
    Archive explicitly selected complete datasets without remote reads.

    Args:
        arguments (argparse.Namespace): Existing source directories and a new archive destination.

    Returns:
        int: Zero after exact-count complete archives are published.
    """
    import cattrs
    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.trajectories.history_archives import pack_history

    records = combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget)
    manifest = pack_history(records, arguments.output, requested_records=len(records), max_shard_bytes=arguments.max_shard_bytes)
    print(json.dumps(cattrs.unstructure(manifest)))
    return 0


def _info(arguments: argparse.Namespace) -> int:
    """
    Query a cache or verified archive page without implicit acquisition.

    Args:
        arguments (argparse.Namespace): Existing source and explicit bounded page filter.

    Returns:
        int: Zero after metadata-only structured results.

    Raises:
        ValueError: If the page or aggregate allocation budget is invalid.
    """
    from bouncemarket.trajectories.history_archives import read_history
    from bouncemarket.trajectories.history_store import HistoryStore

    if not 1 <= arguments.limit <= 1000 or arguments.offset < 0:
        raise ValueError("Use a query limit of 1-1000 and nonnegative offset")
    if arguments.source.suffix == ".sqlite3":
        store = HistoryStore(arguments.source, readonly=True)
        try:
            total, _ = store.inventory()
            records = tuple(store.records(limit=arguments.limit, offset=arguments.offset, prefix=arguments.prefix))
        finally:
            store.close()
    else:
        all_records = read_history(arguments.source, max_bytes=arguments.dataset_byte_budget)
        total = len(all_records)
        records = tuple(record for record in all_records if record.round_id.startswith(arguments.prefix))[
            arguments.offset : arguments.offset + arguments.limit
        ]
    logging.info("Read history page: %d records; no source refresh", len(records))
    print(
        json.dumps(
            {
                "total_records": total,
                "records": [
                    {"round_id": item.round_id, "frames": len(item.samples), "source": item.source, "outcome": item.outcome}
                    for item in records
                ],
            }
        )
    )
    return 0


def configure_pull(parser: argparse.ArgumentParser) -> None:
    """
    Mount the same lazy pull leaf in the root group and standalone launcher.

    Args:
        parser (argparse.ArgumentParser): Fresh leaf parser with ancestor-owned global options.

    Returns:
        None: Adds explicit public-ID, cache, record and archive controls.
    """
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/public-share-ids.json"))
    parser.add_argument("--records", type=int, default=10000, help="complete independent drops, never frames or prefixes")
    parser.add_argument("--page-size", type=int, default=1000, help="local page of supplied IDs; no public remote index is implied")
    parser.add_argument("--cache", type=Path, default=Path(".cache/history/public.sqlite3"))
    parser.add_argument("--output", type=Path, required=True, help="new tarball directory beneath datasets/")
    parser.add_argument("--max-shard-bytes", type=int, default=100 * 1024 * 1024)
    parser.set_defaults(handler=_pull)


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register composable history operations without loading SQLite or scientific runtimes.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Parent registry.

    Returns:
        None: Adds required pull, pack and info children.
    """
    group = commands.add_parser("history", help="cache known public IDs, pack complete drops and query archives")
    leaves = group.add_subparsers(dest="history_command", required=True)
    configure_pull(leaves.add_parser("pull", help="pull only supplied published IDs into a resumable cache"))
    pack = leaves.add_parser("pack", help="pack selected local datasets into bounded SQLite tarballs")
    pack.add_argument("--dataset", type=Path, action="append", required=True)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--max-shard-bytes", type=int, default=100 * 1024 * 1024)
    pack.set_defaults(handler=_pack)
    info = leaves.add_parser("info", help="query retained records without network refresh")
    info.add_argument("--source", type=Path, required=True)
    info.add_argument("--limit", type=int, default=20)
    info.add_argument("--offset", type=int, default=0)
    info.add_argument("--prefix", default="")
    info.set_defaults(handler=_info)
