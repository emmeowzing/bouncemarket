"""
Verify fresh benchmark naming preserves encrypted recovery and never retries an uncertain remote mutation.
"""

from __future__ import annotations

import logging
import re
import subprocess
from collections.abc import Generator
from pathlib import Path

import httpx
import pytest
from bouncemarket.exceptions import GameError
from bouncemarket.game import benchmark_player
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig


@pytest.mark.parametrize("accepted", (True, False))
@pytest.mark.parametrize("initialized", (True, False))
def test_fresh_name_is_claimed_once_after_recovery_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, accepted: bool, initialized: bool
) -> None:
    """
    Simulate the complete local recovery and remote display-name boundary without GnuPG or live accounts.

    Args:
        tmp_path (Path): Synthetic ciphertext and private output directory.
        monkeypatch (pytest.MonkeyPatch): Deterministic GnuPG, encryption and HTTP capabilities.
        caplog (pytest.LogCaptureFixture): Bounded diagnostic capture for identifier exclusion.
        accepted (bool): Whether the one permitted name request succeeds or loses its response.
        initialized (bool): Whether the required fresh guest stream supplies its first public snapshot.

    Returns:
        None: Existing input is preserved, recovery precedes naming and no credential appears in logs.
    """
    recovery = tmp_path / "original.gpg"
    recovery.write_bytes(b"synthetic-original")
    destination = tmp_path / "fresh.gpg"
    config = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    monkeypatch.setattr(benchmark_player, "load_player_key", lambda path, base_url: config)
    marker = "A" * 40
    monkeypatch.setattr(
        "bouncemarket.game.benchmark_player.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args, 0, b"discarded-synthetic-secret", f"[GNUPG:] DECRYPTION_KEY {marker} {marker} u\n".encode()
        ),
    )
    monkeypatch.setattr("bouncemarket.game.benchmark_player.secrets.token_hex", lambda count: "123456789abc")

    def encrypt(base_url: str, username: str, output: Path, recipient: str) -> None:
        """
        Preserve one synthetic encrypted generation before the remote request.

        Args:
            base_url (str): Synthetic selected origin.
            username (str): Generated bounded display name.
            output (Path): Exclusive encrypted output path.
            recipient (str): Original synthetic trusted key fingerprint.

        Returns:
            None: Writes only synthetic ciphertext.
        """
        assert base_url == config.base_url and re.fullmatch(r"[A-Za-z0-9_-]{1,16}", username)
        assert recipient == marker
        with output.open("xb") as stream:
            stream.write(b"synthetic-encrypted")

    monkeypatch.setattr(benchmark_player, "create_player_key", encrypt)
    requests: list[httpx.Request] = []
    registration = {"closed": False}

    def register(player: PlayerConfig, *, events: int, seconds: float) -> Generator[GameState]:
        """
        Establish and close the required guest stream after recovery and before display-name mutation.

        Args:
            player (PlayerConfig): New synthetic guest identity.
            events (int): Explicit single-public-update admission bound.
            seconds (float): Short bounded connection budget.

        Yields:
            GameState: One public snapshot when guest initialization succeeds.
        """
        assert destination.exists() and player == config and events == 1 and seconds == 10
        try:
            if initialized:
                yield GameState(True, True, MarketPrices(0.5, 0.5))
        finally:
            registration["closed"] = True

    monkeypatch.setattr(benchmark_player, "watch_game", register)

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Require encrypted recovery before acknowledging or interrupting the name request.

        Args:
            request (httpx.Request): Single synthetic display-name claim.

        Returns:
            httpx.Response: Successful acknowledgement when selected.

        Raises:
            httpx.ReadError: Controlled unknown request outcome.
        """
        requests.append(request)
        assert destination.read_bytes() == b"synthetic-encrypted" and request.url.path == "/name" and registration["closed"]
        if not accepted:
            raise httpx.ReadError("Synthetic lost response")
        return httpx.Response(200, json={"private": "ignored"})

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr("bouncemarket.game.benchmark_player.httpx.Client", lambda **kwargs: client)
    with caplog.at_level(logging.INFO):
        if accepted and initialized:
            assert benchmark_player.fresh_player(config.base_url, recovery, destination) == config
        else:
            with pytest.raises(GameError, match="no retry|no name submitted"):
                benchmark_player.fresh_player(config.base_url, recovery, destination)
    assert len(requests) == int(initialized) and recovery.read_bytes() == b"synthetic-original" and destination.exists()
    assert config.player_id not in caplog.text and "bm_123456789abc" not in caplog.text and marker not in caplog.text
