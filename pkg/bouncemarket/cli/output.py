"""
Write finite command reports without replacing prior evidence.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

__all__ = []


def _save_report(payload: object, output: Path | None) -> None:
    """
    Emit JSON to stdout or exclusively create the selected report file.

    Args:
        payload (object): Finite JSON-compatible report data.
        output (Path | None): New destination, or None for stdout.

    Returns:
        None: Writes one report without overwriting previous evidence.
    """
    data = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if output is None:
        print(data, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(data)
        logging.info("Saved research report")
