"""
Run the independent collector's maintained command entrypoint.
"""

from __future__ import annotations

from bouncemarket_collector.cli import main

__all__: list[str] = []

if __name__ == "__main__":
    raise SystemExit(main())
