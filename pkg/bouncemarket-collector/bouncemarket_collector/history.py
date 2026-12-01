"""
Own public-ID acquisition separately from prediction and learning.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx
from bouncemarket.exceptions import BoardError
from bouncemarket.game.replays import fetch_replay
from bouncemarket.trajectories.history_store import HistoryStore

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["public_ids", "pull_history"]

_LOGGER = logging.getLogger(__name__)


def public_ids(path: Path) -> tuple[str, ...]:
    """
    Read an explicit public-ID inventory without guessing unknown capability links.

    Args:
        path (Path): JSON list of already published share identifiers.

    Returns:
        tuple[str, ...]: Stable unique supplied identities.

    Raises:
        ValueError: If the list is malformed, empty or exceeds one MiB.
    """
    with path.open("rb") as stream:
        payload = stream.read(1024 * 1024 + 1)
    identifiers = json.loads(payload)
    if (
        len(payload) > 1024 * 1024
        or not isinstance(identifiers, list)
        or not identifiers
        or any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", value) for value in identifiers)
    ):
        raise ValueError("Supply a bounded JSON list of known public replay IDs")
    return tuple(dict.fromkeys(identifiers))


def pull_history(
    base_url: str,
    identifiers: tuple[str, ...],
    cache: HistoryStore,
    *,
    records: int,
    page_size: int = 1000,
    client: httpx.Client | None = None,
    wait: Callable[[float], None] = sleep,
) -> dict[str, int | bool]:
    """
    Acquire only supplied known IDs, preserving successful progress after interruptions.

    Args:
        base_url (str): Explicit public HTTPS game origin.
        identifiers (tuple[str, ...]): Ordered already published replay identities.
        cache (HistoryStore): Caller-owned writable validated cache.
        records (int): Requested number of independent complete drops, from one through 100000.
        page_size (int): Number of supplied IDs processed per local inventory page.
        client (httpx.Client | None): Optional caller-owned credential-free HTTP client.
        wait (Callable[[float], None]): Interruptible wait boundary for bounded GET retries.

    Returns:
        dict[str, int | bool]: Actual cache count, request coverage, reads and source exhaustion.

    Raises:
        ValueError: If limits or retained evidence are invalid.
        httpx.HTTPStatusError: If a permanent or repeatedly transient HTTP status fails.
        httpx.TransportError: If public transport fails repeatedly.
        BoardError: If public board evidence is invalid or its transport repeatedly fails.
    """
    if not 1 <= records <= 100000 or not 1 <= page_size <= 1000:
        raise ValueError("Use 1-100000 complete records and 1-1000 supplied IDs per page")
    origin = urlsplit(base_url)
    if (
        origin.scheme != "https"
        or not origin.netloc
        or origin.username is not None
        or origin.password is not None
        or origin.path not in {"", "/"}
        or origin.query
        or origin.fragment
    ):
        raise ValueError("Use a public HTTPS origin without credentials, query or path")
    cache.bind_scope("public-history:" + hashlib.sha256(base_url.rstrip("/").encode()).hexdigest())
    imported = 0
    visited = 0
    existing, _ = cache.inventory()
    for start in range(0, len(identifiers), page_size):
        if existing >= records:
            break
        _LOGGER.info("Processing supplied public-ID page %d; %d/%d complete drops cached", start // page_size + 1, existing, records)
        for identifier in identifiers[start : start + page_size]:
            if existing >= records:
                break
            visited += 1
            if cache.contains(identifier):
                continue
            # Every retried operation is a credential-free GET; permanent failures are terminal.
            for attempt in range(4):
                try:
                    trajectory = fetch_replay(base_url, identifier, client=client)
                    break
                except (httpx.TransportError, httpx.HTTPStatusError, BoardError) as error:
                    failure = error.__cause__ if isinstance(error, BoardError) else error
                    if not isinstance(failure, (httpx.TransportError, httpx.HTTPStatusError)):
                        raise
                    if isinstance(failure, httpx.HTTPStatusError) and failure.response.status_code not in {429, 500, 502, 503, 504}:
                        raise
                    if attempt == 3:
                        raise
                    delay = float(2**attempt)
                    if isinstance(failure, httpx.HTTPStatusError):
                        retry_after = failure.response.headers.get("Retry-After", "")
                        if retry_after.isdecimal():
                            delay = min(30.0, max(delay, float(retry_after)))
                    _LOGGER.warning("Transient public read failure; retry %d/3 after %.1f seconds", attempt + 1, delay)
                    wait(delay)
            existing += int(cache.add(trajectory, alias=identifier))
            imported += 1
    exhausted = existing < records
    _LOGGER.info("History pull finished: %d/%d complete independent drops; supplied source exhausted=%s", existing, records, exhausted)
    return {
        "records": existing,
        "requested_records": records,
        "source_exhausted": exhausted,
        "fetched_cards": imported,
        "visited_ids": visited,
    }
