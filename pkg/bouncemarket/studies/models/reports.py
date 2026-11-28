"""
Exclusively publish finite machine-readable model study evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = []


def _save_report(report: dict[str, object], output: Path, name: str) -> None:
    """
    Save one finite machine-readable study report without replacing previous evidence.

    Args:
        report (dict[str, object]): Fully assembled study metadata and measurements.
        output (Path): Owned new study directory.
        name (str): Fixed report filename chosen by this module.

    Returns:
        None: Exclusively creates formatted JSON.
    """
    with (output / name).open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
