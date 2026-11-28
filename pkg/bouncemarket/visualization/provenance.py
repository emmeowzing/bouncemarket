"""
Bind rendering evidence to package-relative source resources after code moves.
"""

from __future__ import annotations

import hashlib
from importlib.resources import files
from pathlib import PurePosixPath, PureWindowsPath

__all__ = ["source_digests"]


def source_digests(paths: tuple[str, ...]) -> dict[str, str]:
    """
    Hash explicitly selected packaged Python sources without assuming sibling files.

    Missing package resources propagate their ordinary read errors to the caller.

    Args:
        paths (tuple[str, ...]): Unique POSIX paths relative to the bouncemarket package.

    Returns:
        dict[str, str]: Stable input-path order and exact SHA-256 source bindings.

    Raises:
        ValueError: If a path is absolute, traverses parents, or does not name Python source.
    """
    if len(set(paths)) != len(paths) or any(
        not path
        or PurePosixPath(path).is_absolute()
        or bool(PureWindowsPath(path).drive)
        or ".." in PurePosixPath(path).parts
        or "\\" in path
        or PurePosixPath(path).suffix != ".py"
        for path in paths
    ):
        raise ValueError("Select unique package-relative Python source paths without parent traversal")
    package = files("bouncemarket")
    return {path: hashlib.sha256(package.joinpath(path).read_bytes()).hexdigest() for path in paths}
