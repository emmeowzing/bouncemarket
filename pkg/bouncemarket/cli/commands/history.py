"""
Configure known public replay and historical dataset imports.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _import_replay(arguments: argparse.Namespace) -> int:
    """
    Save a public historical example with player and trade fields discarded.

    Args:
        arguments (argparse.Namespace): Explicit game origin, public share ID, and new file destination.

    Returns:
        int: Zero after validated historical motion and settlement are saved.
    """
    from bouncemarket.game.replays import fetch_replay
    from bouncemarket.trajectories.serialization import save_trajectory

    trajectory = fetch_replay(arguments.base_url, arguments.share_id)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    digest = save_trajectory(trajectory, arguments.output)
    print(json.dumps({"frames": len(trajectory.samples), "complete": trajectory.complete, "sha256": digest}))
    return 0


def _import_history(arguments: argparse.Namespace) -> int:
    """
    Import an explicit public replay list into a resumable historical dataset.

    Args:
        arguments (argparse.Namespace): Origin, repeated share IDs or JSON list, and dataset destination.

    Returns:
        int: Zero after all requested replay records are validated and retained.

    Raises:
        ValueError: If the list is missing, malformed, oversized, or conflicts with an existing record.
    """
    import re

    from bouncemarket.game.replays import fetch_replay
    from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory

    identifiers = list(arguments.share_id or [])
    if arguments.manifest is not None:
        with arguments.manifest.open("rb") as stream:
            data = stream.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            raise ValueError("Public replay manifest exceeds one MiB")
        manifest = json.loads(data)
        if not isinstance(manifest, list) or any(not isinstance(value, str) for value in manifest):
            raise ValueError("Public replay manifest must be a JSON list of share-ID strings")
        identifiers.extend(manifest)
    if not identifiers or any(not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", value) for value in identifiers):
        raise ValueError("Supply known public share IDs with --share-id or a JSON --manifest")
    imported = 0
    skipped = 0
    arguments.output.mkdir(parents=True, exist_ok=True)
    for identifier in dict.fromkeys(identifiers):
        destination = arguments.output / f"round-replay-{identifier}.json"
        if destination.exists():
            existing = load_trajectory(destination)
            if not arguments.resume or existing.round_id != f"replay-{identifier}" or not existing.complete:
                raise ValueError("Existing replay destination requires --resume and matching complete evidence")
            skipped += 1
            continue
        trajectory = fetch_replay(arguments.base_url, identifier)
        save_trajectory(trajectory, destination)
        imported += 1
    print(json.dumps({"imported_rounds": imported, "existing_rounds": skipped}))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    historical = commands.add_parser("import-replay", help="import a known public historical replay")
    historical.add_argument("--base-url", required=True)
    historical.add_argument("--share-id", required=True)
    historical.add_argument("--output", type=Path, required=True)
    historical.set_defaults(handler=_import_replay)
    history = commands.add_parser("import-history", help="import a list of known public replay cards into a dataset")
    history.add_argument("--base-url", required=True)
    history.add_argument("--share-id", action="append", help="known public share ID; repeat for multiple rounds")
    history.add_argument("--manifest", type=Path, help="JSON list of known public share IDs")
    history.add_argument("--output", type=Path, required=True)
    history.add_argument("--resume", action="store_true")
    history.set_defaults(handler=_import_history)
