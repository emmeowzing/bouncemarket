"""
Verify salted username derivation, encrypted custody, and runtime credential precedence.
"""

from __future__ import annotations

import argparse
import json
import stat
import subprocess
from pathlib import Path
from uuid import UUID

import pytest
from bouncemarket import env
from bouncemarket.cli.configuration import player_config
from bouncemarket.game.player_key import PlayerSecret, create_player_key, derive_player_id, load_player_key


def test_username_key_is_repeatable_salted_and_server_scoped() -> None:
    """
    Reproduce an observer without making its public username sufficient to derive the UUID.

    Returns:
        None: Normalization, salt changes, server changes, and malformed inputs are checked.
    """
    salt = "synthetic-salt-for-tests-only-00000001"
    original = derive_player_id(PlayerSecret("https://game.example", "Test Observer", salt))
    assert UUID(original).version == 5
    assert derive_player_id(PlayerSecret("https://game.example/", " test observer ", salt)) == original
    assert derive_player_id(PlayerSecret("https://game.example", "another observer", salt)) != original
    assert derive_player_id(PlayerSecret("https://game.example", "Test Observer", salt + "changed")) != original
    assert derive_player_id(PlayerSecret("https://another.example", "Test Observer", salt)) != original
    with pytest.raises(ValueError, match="salt"):
        derive_player_id(PlayerSecret("https://game.example", "Test Observer", "short"))


def test_encrypted_key_round_trip_and_exclusive_creation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Persist only ciphertext and recover the same observer through a bounded GnuPG adapter.

    Args:
        tmp_path (Path): Isolated encrypted-key destination.
        monkeypatch (pytest.MonkeyPatch): Synthetic GnuPG boundary without accessing real keys.

    Returns:
        None: Ciphertext-only storage, private permissions, origin binding, and no overwrite are asserted.
    """
    plaintext = b""

    def run(command: list[str], *, input: bytes, capture_output: bool, check: bool) -> subprocess.CompletedProcess[bytes]:
        """
        Replace the external encryption boundary with explicit synthetic ciphertext.

        Args:
            command (list[str]): Requested GnuPG operation and public flags.
            input (bytes): In-memory plaintext or ciphertext.
            capture_output (bool): Required captured diagnostics mode.
            check (bool): Required explicit return-code inspection mode.

        Returns:
            subprocess.CompletedProcess[bytes]: Reversible synthetic adapter response.
        """
        nonlocal plaintext
        assert capture_output and not check
        if "--encrypt" in command:
            plaintext = input
            return subprocess.CompletedProcess(command, 0, b"synthetic-ciphertext", b"")
        assert "--max-output" in command and input == b"synthetic-ciphertext"
        return subprocess.CompletedProcess(command, 0, plaintext, b"")

    monkeypatch.setattr("bouncemarket.game.player_key.subprocess.run", run)
    output = tmp_path / "observer.gpg"
    create_player_key("https://game.example", "test observer", output, "SYNTHETIC-RECIPIENT")
    assert output.read_bytes() == b"synthetic-ciphertext"
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    payload = json.loads(plaintext)
    config = load_player_key(output, "https://game.example/")
    assert config.player_id == derive_player_id(PlayerSecret(payload["base_url"], payload["username"], payload["salt"]))
    assert config.player_id not in repr(config)
    with pytest.raises(ValueError, match="different"):
        load_player_key(output, "https://another.example")
    with pytest.raises(ValueError, match="preserve"):
        create_player_key("https://game.example", "test observer", output, "SYNTHETIC-RECIPIENT")


def test_explicit_browser_credential_preserves_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep existing browser identity selection explicit, including an invalid empty override.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped central environment inputs.

    Returns:
        None: Browser UUID precedence and missing-versus-empty behavior are asserted.
    """
    arguments = argparse.Namespace(base_url="https://game.example", player_key=Path("not-read.gpg"))
    identifier = "00000000-0000-4000-8000-000000000001"
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", identifier)
    assert player_config(arguments).player_id == identifier
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", "")
    with pytest.raises(ValueError, match="empty"):
        player_config(arguments)
