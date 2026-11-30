"""
Define bounded replay failures without importing simulation or study runtimes.
"""

from __future__ import annotations

__all__ = ["ReplayError"]


class ReplayError(ValueError):
    """
    Report an unsupported source, invalid mechanical state or exhausted replay budget.
    """
