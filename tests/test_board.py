"""
Verify bounded read-only transport and strict geometry validation.
"""

from __future__ import annotations

import copy
from http import HTTPStatus

import httpx
import pytest
from bouncemarket.exceptions import BoardError
from bouncemarket.game.board import fetch_board, parse_board


def test_board_extensions_preserve_input(board_payload: dict[str, object]) -> None:
    """
    Accept protocol extensions while preserving caller-owned data.

    Args:
        board_payload (dict[str, object]): Synthetic response fixture.

    Returns:
        None: Assertions verify immutable conversion and preserved input.
    """
    board_payload["extension"] = {"revision": 1}
    original = copy.deepcopy(board_payload)
    board = parse_board(board_payload)
    assert board.pins == ((25.0, 40.0), (75.0, 80.0))
    assert board_payload == original


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("width", 0),
        ("height", True),
        ("ball_r", "2"),
        ("last_row_y", 1000),
        ("wall_slant", 75),
        ("ball_r", 60),
        ("pins", [[20, 30, 40]]),
        ("pins", [[-1, 40]]),
        ("pins", [[20, float("inf")]]),
        ("width", float("nan")),
        ("countdown_seconds", -1),
    ],
)
def test_invalid_geometry(board_payload: dict[str, object], field: str, value: object) -> None:
    """
    Reject malformed and impossible geometry before use.

    Args:
        board_payload (dict[str, object]): Synthetic response fixture.
        field (str): Field to invalidate.
        value (object): Invalid protocol value.

    Returns:
        None: The expected domain diagnostic is asserted.
    """
    board_payload[field] = value
    with pytest.raises(BoardError):
        parse_board(board_payload)


def test_missing_geometry(board_payload: dict[str, object]) -> None:
    """
    Reject incomplete responses with a redacted field diagnostic.

    Args:
        board_payload (dict[str, object]): Synthetic response fixture.

    Returns:
        None: The expected missing-field diagnostic is asserted.
    """
    del board_payload["width"]
    with pytest.raises(BoardError, match="root"):
        parse_board(board_payload)


def test_fetch_is_read_only_and_keeps_client(board_payload: dict[str, object]) -> None:
    """
    Issue one GET request and preserve caller ownership of the injected client.

    Args:
        board_payload (dict[str, object]): Synthetic response fixture.

    Returns:
        None: Requests, parsing, and client ownership are asserted.
    """
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Capture a request and return synthetic geometry.

        Args:
            request (httpx.Request): Request issued by the board reader.

        Returns:
            httpx.Response: Successful synthetic JSON response.
        """
        requests.append(request)
        return httpx.Response(HTTPStatus.OK, json=board_payload)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        board = fetch_board("https://game.example/", client=client)
        assert not client.is_closed
    assert board.width == 100
    assert [(request.method, str(request.url)) for request in requests] == [("GET", "https://game.example/board")]


@pytest.mark.parametrize(
    "origin", ["http://game.example", "https://user:secret@example.com", "https://game.example/path", "https://game.example?q=1"]
)
def test_invalid_origins(origin: str) -> None:
    """
    Refuse origins that can carry credentials or unrelated routes.

    Args:
        origin (str): Invalid origin text.

    Returns:
        None: The origin is rejected before network access.
    """
    with pytest.raises(BoardError, match="HTTPS origin"):
        fetch_board(origin)


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (HTTPStatus.SERVICE_UNAVAILABLE, b"unavailable"),
        (HTTPStatus.FOUND, b"redirect"),
        (HTTPStatus.OK, b"not-json"),
        (HTTPStatus.OK, b"[]"),
        (HTTPStatus.OK, b"x" * (128 * 1024 + 1)),
    ],
    ids=["unavailable", "redirect", "bad-json", "wrong-root", "oversized"],
)
def test_bad_responses(status: HTTPStatus, body: bytes) -> None:
    """
    Reject redirects, service failures, malformed JSON, and oversized bodies.

    Args:
        status (HTTPStatus): Synthetic response status.
        body (bytes): Synthetic response content.

    Returns:
        None: Every invalid response produces a domain failure.
    """
    transport = httpx.MockTransport(lambda request: httpx.Response(status, content=body))
    with httpx.Client(transport=transport) as client, pytest.raises(BoardError):
        fetch_board("https://game.example", client=client)
