"""
Derive a retraceable observer UUID from a configurable username and an encrypted secret salt.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import subprocess
import unicodedata
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from attrs import field, frozen

from bouncemarket.game.models import PlayerConfig
from bouncemarket.storage import publish_bytes

__all__ = ["PlayerSecret", "create_player_key", "derive_player_id", "load_player_key"]

_LOGGER = logging.getLogger(__name__)


@frozen
class PlayerSecret:
    """
    Own the recoverable inputs to a server-scoped pseudonymous player identifier.

    Attributes:
        base_url (str): Explicit game origin bound to the derived identity.
        username (str): Caller-selected key, normalized before derivation.
        salt (str): Secret random salt retained only in encrypted storage or memory.
    """

    base_url: str
    username: str = field(repr=False)
    salt: str = field(repr=False)


def derive_player_id(secret: PlayerSecret) -> str:
    """
    Reproduce a UUID without making a username alone sufficient to recover its bearer value.

    Args:
        secret (PlayerSecret): Explicit server, username, and secret salt inputs.

    Returns:
        str: Deterministic UUIDv5 over an HMAC-SHA256 pseudonym, suitable for this game's player field.

    Raises:
        ValueError: If the username, salt, or origin is invalid.
    """
    username = unicodedata.normalize("NFKC", secret.username).strip().casefold()
    if not username or len(username) > 128 or len(secret.salt.encode("utf-8")) < 32:
        raise ValueError("Use a nonempty username of at most 128 characters and a secret salt of at least 32 UTF-8 bytes")
    origin = secret.base_url.rstrip("/")
    PlayerConfig(origin, str(NAMESPACE_URL))
    message = json.dumps(["bouncemarket-observer-v1", origin, username], separators=(",", ":")).encode()
    pseudonym = hmac.new(secret.salt.encode(), message, hashlib.sha256).hexdigest()
    return str(uuid5(NAMESPACE_URL, pseudonym))


def create_player_key(base_url: str, username: str, output: Path, recipient: str, *, salt: str | None = None) -> None:
    """
    Generate and encrypt retraceable player inputs without persisting plaintext credentials.

    Filesystem and missing-tool failures propagate as OSError.

    Args:
        base_url (str): Explicit game origin.
        username (str): Configurable pseudonym key; does not rename a server account.
        output (Path): New encrypted local file; existing generations are preserved.
        recipient (str): Existing trusted GnuPG public-key fingerprint selected by the owner.
        salt (str | None): Existing secret-manager salt, or None to generate 256 bits of randomness.

    Returns:
        None: Writes only encrypted JSON using exclusive creation and private permissions.

    Raises:
        ValueError: If inputs are invalid, a destination exists, or encryption fails.
    """
    if output.exists():
        raise ValueError("Choose a new player-key path to preserve the current identity")
    secret = PlayerSecret(base_url.rstrip("/"), username, salt if salt is not None else secrets.token_urlsafe(32))
    derive_player_id(secret)
    if not recipient or recipient.startswith("-"):
        raise ValueError("Select an existing trusted GnuPG recipient fingerprint")
    plaintext = json.dumps({"version": 1, "base_url": secret.base_url, "username": secret.username, "salt": secret.salt}).encode()
    _LOGGER.info("Encrypting a new retraceable observer key")
    result = subprocess.run(
        ["gpg", "--batch", "--encrypt", "--recipient", recipient, "--output", "-"],
        input=plaintext,
        capture_output=True,
        check=False,
    )
    if result.returncode or not result.stdout:
        raise ValueError("GnuPG encryption failed; verify the selected recipient and local key access")
    output.parent.mkdir(parents=True, exist_ok=True)
    publish_bytes(result.stdout, output)
    _LOGGER.info("Saved encrypted observer inputs; retain this file and its recipient key for recovery")


def load_player_key(path: Path, base_url: str) -> PlayerConfig:
    """
    Decrypt only the explicitly selected local key and derive its matching server identity.

    Filesystem and missing-tool failures propagate as OSError.

    Args:
        path (Path): Encrypted player-key JSON, at most one MiB.
        base_url (str): Requested game origin; must match the encrypted server binding.

    Returns:
        PlayerConfig: Derived bearer UUID retained in memory with no credential output.

    Raises:
        ValueError: If decryption, record validation, or the server binding fails.
    """
    with path.open("rb") as stream:
        ciphertext = stream.read(1024 * 1024 + 1)
    if len(ciphertext) > 1024 * 1024:
        raise ValueError("Encrypted player key exceeds one MiB")
    result = subprocess.run(
        ["gpg", "--batch", "--max-output", "65536", "--decrypt", "--output", "-"], input=ciphertext, capture_output=True, check=False
    )
    if result.returncode:
        raise ValueError("GnuPG could not decrypt the selected observer key; check local key access")
    payload = json.loads(result.stdout)
    if (
        not isinstance(payload, dict)
        or type(payload.get("version")) is not int
        or payload["version"] != 1
        or set(payload) != {"version", "base_url", "username", "salt"}
        or any(not isinstance(payload.get(name), str) for name in ("base_url", "username", "salt"))
    ):
        raise ValueError("Invalid encrypted observer-key record")
    secret = PlayerSecret(payload["base_url"], payload["username"], payload["salt"])
    if secret.base_url != base_url.rstrip("/"):
        raise ValueError("Observer key belongs to a different game origin")
    return PlayerConfig(secret.base_url, derive_player_id(secret))
