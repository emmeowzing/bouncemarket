"""
Publish complete private local files atomically without replacing earlier evidence.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

__all__ = ["publish_bytes", "replace_bytes"]


def publish_bytes(data: bytes, path: Path) -> str:
    """
    Publish fsynced bytes through an exclusive same-directory link.

    Args:
        data (bytes): Complete encoded content; the caller owns validation and size bounds.
        path (Path): New file destination whose parent directory already exists.

    Returns:
        str: SHA-256 of the exact bytes, stored with private temporary-file permissions.
    """
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".publish-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def replace_bytes(data: bytes, path: Path, *, expected_sha256: str, max_bytes: int) -> str:
    """
    Atomically advance a bounded checkpoint inside an exclusively owned session.

    Earlier weights remain in immutable candidate files. Observed conflicting edits are rejected before replacement.

    Args:
        data (bytes): Complete validated replacement bytes.
        path (Path): Existing regular owned checkpoint, never a symbolic link.
        expected_sha256 (str): Digest of the previous checkpoint known by this owner.
        max_bytes (int): Positive bound for both old and new contents.

    Returns:
        str: Digest of the fsynced replacement bytes.

    Raises:
        ValueError: If byte limits, file ownership or the observed previous contents disagree.
    """
    if max_bytes < 1 or len(data) > max_bytes or path.is_symlink() or not path.is_file():
        raise ValueError("Checkpoint replacement requires bounded bytes and an owned regular file")
    with path.open("rb") as previous:
        original = previous.read(max_bytes + 1)
        identity = os.fstat(previous.fileno())
    if len(original) > max_bytes or hashlib.sha256(original).hexdigest() != expected_sha256:
        raise ValueError("Checkpoint changed outside its publishing owner")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            current = path.stat()
            if path.is_symlink() or (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) != (
                identity.st_dev,
                identity.st_ino,
                identity.st_size,
                identity.st_mtime_ns,
            ):
                raise ValueError("Checkpoint changed during replacement preparation")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()
