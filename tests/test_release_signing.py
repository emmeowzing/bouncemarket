"""
Protect signing identity, complete attachment coverage and public release retry boundaries.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from bouncemarket import env

from scripts import release, release_signing, setup_release


def payload(directory: Path) -> str:
    """
    Create synthetic complete artifacts and placeholder bundles without contacting a signer.

    Args:
        directory (Path): Owned empty test destination.

    Returns:
        str: Trusted fixture public-key fingerprint, independent of the generated checksum file.
    """
    directory.mkdir(exist_ok=True)
    names = ("bouncemarket_research-0.1.0-py3-none-any.whl", "bouncemarket_research-0.1.0.tar.gz")
    for name in names:
        (directory / name).write_bytes(name.encode())
    manifest = release.artifact_manifest(directory, "0.1.0", "abc")
    (directory / "release-manifest.json").write_text(json.dumps(manifest))
    (directory / "studies.tar.gz").write_bytes(b"study evidence")
    fingerprint = hashlib.sha256(b"synthetic public key").hexdigest()
    (directory / "provenance.json").write_text(
        json.dumps(
            {
                "repository": "example/research",
                "tag": "v0.1.0",
                "source_revision": "abc",
                "public_key_sha256": fingerprint,
            }
        )
    )
    (directory / "cosign.pub").write_bytes(b"synthetic public key")
    (directory / "cosign.pub.sha256").write_text(fingerprint + "  cosign.pub\n")
    for path in tuple(directory.iterdir()):
        if path.name not in {"cosign.pub", "cosign.pub.sha256"}:
            (directory / (path.name + ".sigstore.json")).write_text(
                json.dumps(
                    {
                        "verificationMaterial": {"tlogEntries": [{"logId": {"keyId": "synthetic-log"}, "logIndex": "42"}]},
                    }
                )
            )
    (directory / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in sorted(directory.iterdir()))
    )
    (directory / "SHA256SUMS.sigstore.json").write_text(json.dumps({"verificationMaterial": {"tlogEntries": []}}))
    return fingerprint


def test_signed_attachment_inventory_and_independent_trust(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reject altered, extra and redirected attachments even when verification is supplied by a controlled signer fixture.

    Args:
        tmp_path (Path): Isolated complete release fixture.
        monkeypatch (pytest.MonkeyPatch): Controlled Cosign boundary without real keys or uploads.

    Returns:
        None: Covers independent trust and payload completeness separately from cryptographic integration.
    """
    fingerprint = payload(tmp_path)
    calls: list[list[str]] = []

    def verify(arguments: list[str]) -> bytes:
        """
        Accept only the expected cryptographic verification boundary.

        Args:
            arguments (list[str]): Bounded public Cosign verification arguments.

        Returns:
            bytes: Empty synthetic successful verifier output.
        """
        assert arguments[:2] == ["cosign", "verify-blob"]
        assert not any("insecure" in value for value in arguments)
        calls.append(arguments)
        return b""

    monkeypatch.setattr(release_signing, "command", verify)
    provenance = release_signing.verify_payload(tmp_path, fingerprint)
    assert provenance["source_revision"] == "abc" and len(calls) == 6
    notes = release_signing.release_notes(tmp_path, provenance)
    assert "synthetic-log" in notes and "42" in notes and "verification bundle" in notes
    assert "/releases/download/v0.1.0/" in notes and "search?logIndex" not in notes
    with pytest.raises(ValueError, match="independently"):
        release_signing.verify_payload(tmp_path, "0" * 64)
    (tmp_path / "extra").write_text("unexpected")
    with pytest.raises(ValueError, match="unexpected"):
        release_signing.verify_payload(tmp_path, fingerprint)
    (tmp_path / "extra").unlink()
    (tmp_path / "studies.tar.gz").write_bytes(b"altered study")
    with pytest.raises(ValueError, match="digest"):
        release_signing.verify_payload(tmp_path, fingerprint)


def test_missing_private_generation_requires_recovery_before_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve a retained public identity without generating a replacement key or local password envelope.

    Args:
        tmp_path (Path): Existing public-only signing directory.
        monkeypatch (pytest.MonkeyPatch): Rejects any GPG, Cosign or provider action.

    Returns:
        None: Confirms recovery failure precedes all external or secret-bearing writes.
    """
    public = tmp_path / "cosign.pub"
    public.write_bytes(b"retained identity")

    def forbidden(arguments: list[str]) -> bytes:
        """
        Reject any attempted subprocess after incomplete-generation discovery.

        Args:
            arguments (list[str]): Unexpected external operation.

        Returns:
            bytes: Never returned.

        Raises:
            AssertionError: For every unexpected invocation.
        """
        raise AssertionError(arguments)

    monkeypatch.setattr(setup_release, "command", forbidden)
    with pytest.raises(ValueError, match="restore"):
        setup_release.local_material(tmp_path, "synthetic-recipient", None)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cosign.pub"]


def test_published_release_bytes_cannot_be_clobbered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Stop an immutable retry before any upload when provider attachment names are unexpected.

    Args:
        tmp_path (Path): Complete synthetic payload.
        monkeypatch (pytest.MonkeyPatch): Authenticated-source and provider fixtures without actual uploads.

    Returns:
        None: Confirms no replacement operation follows an inconsistent published attachment inventory.
    """
    fingerprint = payload(tmp_path)
    provenance = {"repository": "example/research", "tag": "v0.1.0", "source_revision": "abc"}
    monkeypatch.setattr(release_signing, "verify_payload", lambda directory, trusted: provenance)
    monkeypatch.setattr(release_signing, "verify_tag", lambda tag, repository, revision: "0.1.0")
    monkeypatch.setattr(release_signing, "published_release", lambda repository, tag: {"draft": False, "assets": [{"name": "unknown"}]})
    for name, value in (("GITHUB_REPOSITORY", "example/research"), ("GITHUB_REF_NAME", "v0.1.0"), ("GITHUB_SHA", "abc")):
        monkeypatch.setitem(env, name, value)
    with pytest.raises(ValueError, match="unexpected"):
        release_signing.github_release(tmp_path, fingerprint, "draft")
