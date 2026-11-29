"""
Run the same command dispatcher through Python's module entrypoint.
"""

from __future__ import annotations

from bouncemarket.cli import main

__all__: list[str] = []

if __name__ == "__main__":
    raise SystemExit(main())
