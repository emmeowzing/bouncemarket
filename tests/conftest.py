"""
Supply synthetic board geometry without retaining live game records.
"""

from __future__ import annotations

import httpx
import pytest


@pytest.fixture(autouse=True)
def block_live_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reject unmocked HTTP before a test can contact any external host.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped real-transport override.

    Returns:
        None: Installed mock transports remain usable; real transport admission fails.
    """

    def reject(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        """
        Fail an attempted real HTTP request without exposing its URL or credentials.

        Args:
            transport (httpx.HTTPTransport): Unmocked synchronous transport.
            request (httpx.Request): Request that must not leave the test process.

        Returns:
            httpx.Response: Never returned.

        Raises:
            AssertionError: Whenever a test attempts live HTTP.
        """
        raise AssertionError("Tests must inject an HTTPX mock transport")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reject)


@pytest.fixture
def board_payload() -> dict[str, object]:
    """
    Construct a fresh public-protocol fixture for each test.

    Returns:
        dict[str, object]: Synthetic geometry with no player information.
    """
    return {
        "width": 100,
        "height": 160,
        "ball_r": 2,
        "pin_r": 1,
        "last_row_y": 120,
        "pins": [[25, 40], [75, 80]],
        "wall_slant": 10,
        "countdown_seconds": 5,
    }


@pytest.fixture
def game_payload() -> dict[str, object]:
    """
    Construct a public drop update without private player fields.

    Returns:
        dict[str, object]: Synthetic prices and buffered ball coordinates.
    """
    return {
        "dropping": True,
        "betting_open": True,
        "prices": {"left": 0.4, "right": 0.6},
        "costs": {"left": 0.41, "right": 0.61},
        "frame": 20,
        "first_position": 21,
        "positions": [[25, 40], [26, 43]],
        "last_bucket": "left",
    }
