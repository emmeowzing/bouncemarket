"""
Inspect public board geometry and run offline physics with device-selected neural modeling.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["configure_plot_cache", "env"]

# Resolve process inputs once; consumers receive explicit values from the CLI.
env: dict[str, str] = dict(os.environ)


def configure_plot_cache(directory: Path) -> None:
    """
    Supply an owned Matplotlib cache only when the process has no explicit setting.

    Args:
        directory (Path): Writable cache directory selected by the rendering boundary.

    Returns:
        None: Updates the existing shared environment mapping and child-library environment.
    """
    if "MPLCONFIGDIR" not in env:
        directory.mkdir(parents=True, exist_ok=True)
        env["MPLCONFIGDIR"] = str(directory)
        os.environ["MPLCONFIGDIR"] = str(directory)
