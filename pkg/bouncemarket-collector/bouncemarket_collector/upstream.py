"""
Verify and load reviewed upstream game functions in an isolated module namespace.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import logging
import sys
from functools import cache
from importlib.resources import files
from pathlib import Path
from types import ModuleType

import httpx
from attrs import frozen
from bouncemarket.storage import publish_bytes
from bouncemarket.trajectories.serialization import record_converter

__all__ = ["SourceFile", "SourceLock", "source_lock", "fetch_source", "verify_source", "load_engine", "generation_sources"]

_LOGGER = logging.getLogger(__name__)


def generation_sources() -> dict[str, str]:
    """
    Bind executable collection and storage resources without disclosing local installation paths.

    Returns:
        dict[str, str]: Public package-relative names mapped to their exact runtime SHA-256 digests.
    """
    resources = {
        "bouncemarket_collector": ("cli.py", "generation.py", "upstream.py", "upstream-lock.json"),
        "bouncemarket": (
            "trajectories/history_store.py",
            "trajectories/history_archives.py",
            "trajectories/history_schema.sql",
            "trajectories/history_queries.sql",
            "trajectories/records.py",
            "trajectories/serialization.py",
            "learning/fingerprints.py",
            "game/board.py",
            "game/layout.py",
            "assets/game-board.json",
            "assets/board-provenance.json",
            "storage.py",
        ),
    }
    return {
        f"{package}/{name}": hashlib.sha256(files(package).joinpath(name).read_bytes()).hexdigest()
        for package, names in resources.items()
        for name in names
    }


@frozen
class SourceFile:
    """
    Bind one reviewed upstream source file.

    Attributes:
        name (str): Local fixed cache basename.
        path (str): Public upstream repository path.
        sha256 (str): Exact reviewed UTF-8 source digest.
    """

    name: str
    path: str
    sha256: str


@frozen
class SourceLock:
    """
    Pin source and observation settings without reading server configuration or credentials.

    Attributes:
        repository (str): Public upstream repository.
        revision (str): Immutable source commit.
        files (tuple[SourceFile, ...]): Reviewed pure board and physics modules.
        configuration_blob (str): Reviewed public configuration blob provenance.
        gravity (float): Public default downward acceleration.
        bounce (float): Public default restitution.
        nudge (float): Public default hidden pin-turn scale.
        physics_hz (int): Native fixed integration cadence.
        served_hz (int): Retained position cadence.
        position_decimals (int): Served coordinate rounding precision.
    """

    repository: str
    revision: str
    files: tuple[SourceFile, ...]
    configuration_blob: str
    gravity: float
    bounce: float
    nudge: float
    physics_hz: int
    served_hz: int
    position_decimals: int


def source_lock() -> SourceLock:
    """
    Read the package-owned reviewed source and configuration contract.

    Returns:
        SourceLock: Immutable source identities and public generation defaults.
    """
    return record_converter().structure(json.loads(files("bouncemarket_collector").joinpath("upstream-lock.json").read_bytes()), SourceLock)


def verify_source(directory: Path, *, definition: SourceLock | None = None) -> SourceLock:
    """
    Check cached bytes before importing any upstream code, without network access.

    Args:
        directory (Path): Existing ignored source cache.
        definition (SourceLock | None): Explicit reviewed contract for a controlled library call; None uses the packaged lock.

    Returns:
        SourceLock: Exact reviewed source contract.

    Raises:
        ValueError: If cached source is absent, changed, linked or oversized.
    """
    lock = definition if definition is not None else source_lock()
    for entry in lock.files:
        path = directory / entry.name
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 64 * 1024:
            raise ValueError("Fetch the pinned upstream source with bouncemarket-collector source fetch before generation")
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry.sha256:
            raise ValueError("Cached upstream source digest differs from the reviewed lock")
    return lock


def fetch_source(directory: Path, *, client: httpx.Client | None = None) -> SourceLock:
    """
    Fetch only two pinned public source files, preserving existing matching cache bytes.

    Args:
        directory (Path): Ignored cache destination, separate from published source and datasets.
        client (httpx.Client | None): Optional caller-owned credential-free transport.

    Returns:
        SourceLock: Verified source lock after bounded reads.

    Raises:
        ValueError: If a response is oversized or differs from its reviewed SHA-256.
    """
    lock = source_lock()
    directory.mkdir(parents=True, exist_ok=True)
    owned = client is None
    transport = client if client is not None else httpx.Client(trust_env=False)
    try:
        for entry in lock.files:
            path = directory / entry.name
            if path.exists():
                continue
            _LOGGER.info("Fetching pinned upstream %s", entry.name)
            url = f"https://raw.githubusercontent.com/{lock.repository}/{lock.revision}/{entry.path}"
            payload = bytearray()
            with transport.stream("GET", url, timeout=20, follow_redirects=False) as response:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    if len(payload) + len(chunk) > 64 * 1024:
                        raise ValueError("Upstream source exceeds 64 KiB")
                    payload.extend(chunk)
            if hashlib.sha256(payload).hexdigest() != entry.sha256:
                raise ValueError("Downloaded upstream source differs from the reviewed SHA-256")
            publish_bytes(bytes(payload), path)
    finally:
        if owned:
            transport.close()
    return verify_source(directory)


@cache
def load_engine(directory: Path, definition: SourceLock) -> ModuleType:
    """
    Import the actual pinned physics function without starting the upstream application.

    Args:
        directory (Path): Already fetched and verified source cache.
        definition (SourceLock): Reviewed source contract resolved by the orchestration boundary.

    Returns:
        ModuleType: Upstream simulate_drop and positions functions with only their board import redirected.

    Raises:
        ValueError: If the reviewed import cannot be isolated from the prediction package.
    """
    verify_source(directory, definition=definition)
    name = "bouncemarket_collector._upstream_board"
    specification = importlib.util.spec_from_file_location(name, directory / "board.py")
    if specification is None or specification.loader is None:
        raise ValueError("Cannot load the verified upstream board")
    board = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(board)
    from bouncemarket.game.board import Board
    from bouncemarket.game.layout import require_canonical_layout

    observed = record_converter().structure(
        {
            "width": board.WIDTH,
            "height": board.HEIGHT,
            "ball_r": board.BALL_R,
            "pin_r": board.PIN_R,
            "last_row_y": board.LAST_ROW_Y,
            "pins": board.PINS,
            "wall_slant": board.WALL_SLANT,
            "countdown_seconds": 0.0,
        },
        Board,
    )
    require_canonical_layout(observed)
    sys.modules[name] = board
    source = ast.parse((directory / "physics.py").read_bytes())
    imports = [statement for statement in source.body if isinstance(statement, ast.ImportFrom) and statement.module != "__future__"]
    if len(imports) != 1 or imports[0].module != "bouncemarket.game.board":
        raise ValueError("Upstream physics no longer has the reviewed isolated board import")
    # Only namespace routing changes. Arithmetic, randomness, timestep and rounding remain upstream code.
    imports[0].module = name
    module = ModuleType("bouncemarket_collector._upstream_physics")
    exec(compile(source, str(directory / "physics.py"), "exec"), module.__dict__)
    return module
