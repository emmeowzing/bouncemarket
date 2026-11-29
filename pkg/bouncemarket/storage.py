"""
Publish complete private local files atomically without replacing earlier evidence.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

__all__ = ["publish_bytes"]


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
