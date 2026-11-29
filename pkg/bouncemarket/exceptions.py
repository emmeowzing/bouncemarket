"""
Define failures that the research command can report without a traceback.
"""

from __future__ import annotations

__all__ = ["BoardError", "GameError"]


class BoardError(ValueError):
    """
    Indicate an unavailable or invalid public board response.
    """


class GameError(ValueError):
    """
    Indicate invalid game data, missing configuration, or a failed player action.
    """
