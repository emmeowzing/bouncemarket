"""
Create a fresh recoverable benchmark account and claim its random display name once.
"""

from __future__ import annotations

import logging
import re
import secrets
import subprocess
from contextlib import closing
from pathlib import Path

import httpx

from bouncemarket.exceptions import GameError
from bouncemarket.game.client import watch_game
from bouncemarket.game.models import PlayerConfig
from bouncemarket.game.player_key import create_player_key, load_player_key

__all__ = ["fresh_player"]

_LOGGER = logging.getLogger(__name__)


def fresh_player(base_url: str, recovery_key: Path, output: Path) -> PlayerConfig:
    """
    Encrypt a fresh account, initialize its guest context and claim its name using the existing trusted recovery recipient.

    Args:
        base_url (str): Explicit selected game origin.
        recovery_key (Path): Existing encrypted observer proving access to its trusted recovery recipient.
        output (Path): New ignored owner-only encrypted key destination; existing accounts are preserved.

    Returns:
        PlayerConfig: New bearer identity retained in memory, without printing its name or UUID.

    Raises:
        GameError: If guest registration fails or the single name request is rejected or unknown; the encrypted key remains recoverable.
        ValueError: If the original recovery key, recipient or new encrypted generation is invalid.
    """
    load_player_key(recovery_key, base_url)
    with recovery_key.open("rb") as stream:
        ciphertext = stream.read(1024 * 1024 + 1)
    if len(ciphertext) > 1024 * 1024:
        raise ValueError("Encrypted recovery key exceeds one MiB")
    decrypted = subprocess.run(
        ["gpg", "--batch", "--status-fd", "2", "--max-output", "65536", "--decrypt", "--output", "-"],
        input=ciphertext,
        capture_output=True,
        check=False,
    )
    recipients = [
        line.split()[3]
        for line in decrypted.stderr.decode(errors="replace").splitlines()
        if line.startswith("[GNUPG:] DECRYPTION_KEY ") and len(line.split()) >= 4
    ]
    if decrypted.returncode or len(recipients) != 1 or re.fullmatch("[A-F0-9]{40,64}", recipients[0]) is None:
        raise ValueError("The existing observer must decrypt with exactly one verifiable recovery recipient")
    username = "bm_" + secrets.token_hex(6)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    create_player_key(base_url, username, output, recipients[0])
    config = load_player_key(output, base_url)
    # The published name handler rejects unknown players; one bounded public stream establishes this new guest first.
    with closing(watch_game(config, events=1, seconds=10.0)) as states:
        if next(states, None) is None:
            raise GameError("Fresh benchmark registration produced no public snapshot; encrypted account retained, no name submitted")
    _LOGGER.info("Claiming one fresh random benchmark display name; encrypted recovery inputs saved")
    try:
        with httpx.Client(trust_env=False) as client:
            with client.stream(
                "POST",
                f"{config.base_url.rstrip('/')}/name",
                json={"player": config.player_id, "name": username},
                timeout=10.0,
                follow_redirects=False,
            ) as response:
                response.raise_for_status()
    except httpx.HTTPError as error:
        raise GameError("Benchmark name request failed or its outcome is unknown; encrypted account retained, no retry made") from error
    _LOGGER.info("Server accepted the fresh benchmark display name")
    return config
