"""
Project known public replay cards into independent trajectories.
"""

from __future__ import annotations

import json
import logging
import math
import re
from html.parser import HTMLParser
from typing import Literal

import httpx

from bouncemarket.game.board import fetch_board
from bouncemarket.trajectories.records import Sample, Trajectory

__all__ = ["fetch_replay"]

_LOGGER = logging.getLogger(__name__)


class _RecordParser(HTMLParser):
    """
    Extract the public replay metadata script without executing page content.
    """

    def __init__(self) -> None:
        """
        Initialize bounded page extraction state.
        """
        super().__init__()
        self.active = False
        self.data: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """
        Select the public replay record script by its explicit ID.

        Args:
            tag (str): HTML element name.
            attrs (list[tuple[str, str | None]]): Element attributes.

        Returns:
            None: Updates extraction state only.
        """
        self.active = tag == "script" and dict(attrs).get("id") == "record"

    def handle_endtag(self, tag: str) -> None:
        """
        Stop collecting when the selected script ends.

        Args:
            tag (str): HTML element name.

        Returns:
            None: Updates extraction state only.
        """
        if tag == "script":
            self.active = False

    def handle_data(self, data: str) -> None:
        """
        Retain only selected JSON script text for immediate projection.

        Args:
            data (str): Parser text fragment.

        Returns:
            None: Adds the selected fragment to owned memory.
        """
        if self.active:
            self.data.append(data)


def _read_public(client: httpx.Client, url: str) -> bytes:
    """
    Read a public replay resource with a bounded decompressed body.

    Args:
        client (httpx.Client): Caller-owned credential-free client.
        url (str): Validated public replay URL.

    Returns:
        bytes: At most four MiB of response bytes.

    Raises:
        ValueError: If the body exceeds its bound.
    """
    body = bytearray()
    with client.stream("GET", url, timeout=15.0, follow_redirects=False) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            if len(body) + len(chunk) > 4 * 1024 * 1024:
                raise ValueError("Public replay exceeds four MiB")
            body.extend(chunk)
    return bytes(body)


def fetch_replay(base_url: str, share_id: str, *, client: httpx.Client | None = None) -> Trajectory:
    """
    Import only public motion and settlement from a known historical replay.

    Args:
        base_url (str): Explicit HTTPS game origin.
        share_id (str): Public share identifier, without a URL or credentials.
        client (httpx.Client | None): Optional caller-owned transport for replay requests.

    Returns:
        Trajectory: Public path and result with player names and trade history discarded.

    Raises:
        ValueError: If the share identity, metadata, or path is invalid.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", share_id):
        raise ValueError("Use a public share identifier")
    owned = client is None
    transport = client if client is not None else httpx.Client(trust_env=False)
    _LOGGER.info("Reading public historical trajectory")
    try:
        board = fetch_board(base_url, client=transport)
        parser = _RecordParser()
        parser.feed(_read_public(transport, f"{base_url.rstrip('/')}/r/{share_id}").decode("utf-8"))
        metadata = json.loads("".join(parser.data))
        replay = json.loads(_read_public(transport, f"{base_url.rstrip('/')}/r/{share_id}/replay"))
        if not isinstance(metadata, dict) or not isinstance(replay, dict) or not isinstance(replay.get("path"), list):
            raise ValueError("Invalid public replay structure")
        path = replay["path"]
        if not 3 <= len(path) <= 100000 or any(
            not isinstance(point, list)
            or len(point) != 2
            or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in point)
            for point in path
        ):
            raise ValueError("Invalid public replay position data")
        if metadata.get("outcome") not in {"left", "right"} or type(metadata.get("frames")) is not int or metadata["frames"] != len(path):
            raise ValueError("Public replay lacks matching settlement and frame evidence")
        samples = tuple(Sample(index, float(point[0]), float(point[1])) for index, point in enumerate(path))
        outcome: Literal["left", "right"] = "left" if metadata["outcome"] == "left" else "right"
        return Trajectory(
            f"replay-{share_id}",
            "historical",
            board,
            samples,
            start_observed=True,
            result_added=True,
            outcome=outcome,
            complete=True,
        )
    finally:
        if owned:
            transport.close()
