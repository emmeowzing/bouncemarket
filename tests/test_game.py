"""
Exercise the observed event protocol and player actions without contacting the game.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from http import HTTPStatus

import bouncemarket.game.client as game_module
import httpx
import pytest
from bouncemarket.exceptions import GameError
from bouncemarket.game.client import buy_share, watch_game
from bouncemarket.game.events import decode_events
from bouncemarket.game.models import PlayerConfig
from hypothesis import given, settings
from hypothesis import strategies as st

_PLAYER = "00000000-0000-4000-8000-000000000001"


@given(width=st.integers(min_value=1, max_value=300))
@settings(max_examples=25)
def test_sse_chunking_and_private_filter(width: int) -> None:
    """
    Preserve public records across byte boundaries while removing private messages.

    Args:
        width (int): Generated HTTP chunk width.

    Returns:
        None: Public output and extension-field exclusion are asserted.
    """
    message = {
        "dropping": False,
        "betting_open": True,
        "prices": {"left": 0.5, "right": 0.5},
        "unexpected_player": "synthetic-private-field",
    }
    wire = (
        b': keepalive\r\n\r\nevent: me\r\ndata: {"name":"synthetic-player"}\r\n\r\n'
        + b"event: game\r\ndata: "
        + json.dumps(message).encode()
        + b"\r\n\r\nevent: card\r\ndata: {}\r\n\r\n"
    )
    records = list(decode_events(wire[index : index + width] for index in range(0, len(wire), width)))
    assert len(records) == 1
    assert records[0].positions == ()
    assert "synthetic-private" not in repr(records)
    assert "synthetic-player" not in repr(records)


@pytest.mark.parametrize(
    "wire",
    [
        b"event: game\ndata: not-json\n\n",
        b"event: game\ndata: {}\n\n",
        b"event: game\ndata: " + b"x" * (128 * 1024) + b"\n\n",
        b"event: me\ndata: " + b"x" * (128 * 1024),
    ],
    ids=["bad-json", "missing-fields", "oversized-game", "oversized-private"],
)
def test_invalid_sse(wire: bytes) -> None:
    """
    Reject malformed public data and oversized records without payload diagnostics.

    Args:
        wire (bytes): Invalid or oversized synthetic stream.

    Returns:
        None: A bounded domain diagnostic is asserted.
    """
    with pytest.raises(GameError) as failure:
        list(decode_events([wire]))
    assert len(str(failure.value)) < 100


@pytest.mark.parametrize("value", [float("nan"), 1.5, "0.4"])
def test_invalid_prices(game_payload: dict[str, object], value: object) -> None:
    """
    Reject nonfinite, out-of-range, and coercible price values.

    Args:
        game_payload (dict[str, object]): Synthetic update fixture.
        value (object): Invalid left-side price.

    Returns:
        None: Invalid wire values fail before projection.
    """
    game_payload["prices"] = {"left": value, "right": 0.5}
    wire = b"event: game\ndata: " + json.dumps(game_payload).encode() + b"\n\n"
    with pytest.raises(GameError):
        list(decode_events([wire]))


def test_stream_count_and_ownership(game_payload: dict[str, object]) -> None:
    """
    Stop at the accepted public event count and leave injected clients open.

    Args:
        game_payload (dict[str, object]): Synthetic update fixture.

    Returns:
        None: URL shape, public limit, and resource ownership are asserted.
    """
    requests: list[httpx.Request] = []
    wire = (b"event: game\ndata: " + json.dumps(game_payload).encode() + b"\n\n") * 3

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Capture the explicitly credentialed synthetic stream request.

        Args:
            request (httpx.Request): Request to the synthetic game origin.

        Returns:
            httpx.Response: Finite synthetic SSE response.
        """
        requests.append(request)
        return httpx.Response(HTTPStatus.OK, headers={"content-type": "text/event-stream"}, content=wire)

    config = PlayerConfig("https://game.example", _PLAYER)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        records = list(watch_game(config, events=2, client=client))
        assert not client.is_closed
    assert len(records) == 2
    assert requests[0].url.path == "/events"
    assert requests[0].url.params["player"] == _PLAYER
    assert _PLAYER not in repr(config)


@pytest.mark.parametrize(("events", "seconds"), [(0, 30.0), (1000001, 30.0), (1, float("inf")), (1, 0.0)])
def test_stream_limits(events: int, seconds: float) -> None:
    """
    Validate budgets before opening a connection.

    Args:
        events (int): Invalid event count or a valid count paired with invalid time.
        seconds (float): Invalid duration or a valid duration paired with invalid count.

    Returns:
        None: Invalid limits fail without network access.
    """
    with pytest.raises(GameError, match="events"):
        list(watch_game(PlayerConfig("https://game.example", _PLAYER), events=events, seconds=seconds))


@pytest.mark.parametrize("content_type", ["application/json", "text/html"])
def test_stream_content_type(content_type: str) -> None:
    """
    Reject successful HTTP responses that are not event streams.

    Args:
        content_type (str): Invalid stream content type.

    Returns:
        None: The protocol mismatch is asserted.
    """
    transport = httpx.MockTransport(lambda request: httpx.Response(HTTPStatus.OK, headers={"content-type": content_type}))
    with httpx.Client(transport=transport) as client, pytest.raises(GameError, match="event stream"):
        list(watch_game(PlayerConfig("https://game.example", _PLAYER), client=client))


def test_single_share_order() -> None:
    """
    Submit exactly one selected share and retain no private response body.

    Returns:
        None: Request count, method, body, and client ownership are asserted.
    """
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Capture a player action without spending any live points.

        Args:
            request (httpx.Request): Synthetic order request.

        Returns:
            httpx.Response: Successful synthetic acceptance response.
        """
        requests.append(request)
        return httpx.Response(HTTPStatus.OK, json={"points": 9.0, "name": "synthetic-private-player"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        buy_share(PlayerConfig("https://game.example", _PLAYER), "left", client=client)
        assert not client.is_closed
    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert json.loads(requests[0].content) == {"player": _PLAYER, "side": "left", "frame": None}


def test_uncertain_order_never_retries() -> None:
    """
    Preserve an unknown order outcome after a transport timeout.

    Returns:
        None: One attempt and an explicit uncertainty diagnostic are asserted.
    """
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Simulate a lost response after a potentially accepted action.

        Args:
            request (httpx.Request): Synthetic order request.

        Returns:
            httpx.Response: Never returned because the read times out.

        Raises:
            httpx.ReadTimeout: To simulate an uncertain server outcome.
        """
        requests.append(request)
        raise httpx.ReadTimeout("synthetic timeout")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client, pytest.raises(GameError, match="unknown"):
        buy_share(PlayerConfig("https://game.example", _PLAYER), "right", client=client)
    assert len(requests) == 1


def test_rejected_order() -> None:
    """
    Keep a definite server rejection separate from a transport uncertainty.

    Returns:
        None: The server-rejection diagnostic is asserted.
    """
    transport = httpx.MockTransport(lambda request: httpx.Response(HTTPStatus.CONFLICT))
    with httpx.Client(transport=transport) as client, pytest.raises(GameError, match="rejected"):
        buy_share(PlayerConfig("https://game.example", _PLAYER), "left", client=client)


@pytest.mark.parametrize("origin", ["http://game.example", "https://game.example/path", "https://name:secret@example.com"])
def test_player_origin_validation(origin: str) -> None:
    """
    Reject malformed player configuration before any side effect.

    Args:
        origin (str): Invalid origin.

    Returns:
        None: Origin validation is asserted.
    """
    with pytest.raises(GameError):
        PlayerConfig(origin, _PLAYER)


def test_missing_player_id() -> None:
    """
    Reject an absent player credential without generating a replacement identity.

    Returns:
        None: A configuration failure is asserted.
    """
    with pytest.raises(GameError, match="UUID"):
        PlayerConfig("https://game.example", "")


def test_deadline_with_only_heartbeats(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Enforce a wall-clock budget when the stream produces no public game events.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped deterministic clock override.

    Returns:
        None: The stream ends without waiting for an event-count limit.
    """

    class Clock:
        """
        Advance beyond the requested budget on the first received chunk.
        """

        def __init__(self) -> None:
            """
            Initialize a deterministic local clock.
            """
            self.values = iter([0.0, 2.0])

        def monotonic(self) -> float:
            """
            Supply the next fixed clock value.

            Returns:
                float: An explicit monotonic timestamp.
            """
            return next(self.values)

    class Heartbeats(httpx.SyncByteStream):
        """
        Supply heartbeat data without public messages.
        """

        def __iter__(self) -> Iterator[bytes]:
            """
            Emit a heartbeat chunk.

            Yields:
                bytes: Synthetic SSE heartbeat data.
            """
            yield b": heartbeat\n\n"

    response = httpx.Response(HTTPStatus.OK, headers={"content-type": "text/event-stream"}, stream=Heartbeats())
    monkeypatch.setattr(game_module, "time", Clock())
    with httpx.Client(transport=httpx.MockTransport(lambda request: response)) as client:
        assert list(watch_game(PlayerConfig("https://game.example", _PLAYER), seconds=1.0, client=client)) == []
        assert response.is_closed


def test_owned_client_closes(game_payload: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Close a client owned by the streaming function after its event limit.

    Args:
        game_payload (dict[str, object]): Synthetic public update.
        monkeypatch (pytest.MonkeyPatch): Scoped client factory override.

    Returns:
        None: Owned client cleanup is asserted.
    """
    wire = b"event: game\ndata: " + json.dumps(game_payload).encode() + b"\n\n"
    response = httpx.Response(HTTPStatus.OK, headers={"content-type": "text/event-stream"}, content=wire)
    client = httpx.Client(transport=httpx.MockTransport(lambda request: response))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    assert len(list(watch_game(PlayerConfig("https://game.example", _PLAYER), events=1))) == 1
    assert client.is_closed
