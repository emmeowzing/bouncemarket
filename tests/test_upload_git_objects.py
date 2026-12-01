"""
Exercise pacing, exact signed-object transport and interrupted recovery without network writes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts import upload_git_objects as upload

_PARENT = "a" * 40
_COMMIT = "b" * 40
_TREE = "c" * 40
_BLOB = "d" * 40
_RAW = (
    f"tree {_TREE}\nparent {_PARENT}\nauthor Example <example@example.invalid> 1700000000 -0500\n"
    "committer Example <example@example.invalid> 1700000000 +0530\n"
    "gpgsig -----BEGIN PGP SIGNATURE-----\n \n synthetic\n -----END PGP SIGNATURE-----\n\nMessage\n"
).encode()


@pytest.mark.parametrize("rate", [0, -1, 61, float("inf"), float("nan")])
def test_rate_domain(rate: float) -> None:
    """
    Reject unsupported rates before admitting any API requests.

    Args:
        rate (float): Invalid request ceiling.

    Returns:
        None: Domain validation fails explicitly.
    """
    with pytest.raises(ValueError, match="between 1 and 60"):
        upload.RateLimit(rate)


def test_rate_spacing_uses_elapsed_time() -> None:
    """
    Wait only the remaining interval and allow lower-rate resumptions.

    Returns:
        None: Simulated time proves deterministic pacing without real sleeps.
    """
    now = [10.0]
    waits: list[float] = []

    def advance(delay: float) -> None:
        """
        Advance the owned test clock by the requested delay.

        Args:
            delay (float): Remaining pacing interval.

        Returns:
            None: Retains each wait for independent assertions.
        """
        waits.append(delay)
        now[0] += delay

    limiter = upload.RateLimit(15, lambda: now[0], advance)
    limiter.wait()
    now[0] += 1
    limiter.wait()
    now[0] += 5
    limiter.wait()
    assert waits == [3.0]
    assert limiter.last == [19.0]


def test_signature_and_actor_bytes_are_preserved() -> None:
    """
    Keep message newline, detached signature boundary and original timezone offsets.

    Returns:
        None: Unsupported headers and changed parents fail before transport.
    """
    result = upload.signed_commit(_RAW, _PARENT)
    assert result.message == "Message\n"
    assert result.signature == "-----BEGIN PGP SIGNATURE-----\n\nsynthetic\n-----END PGP SIGNATURE-----"
    assert result.author.date.endswith("-05:00")
    assert result.committer.date.endswith("+05:30")
    with pytest.raises(ValueError, match="single-parent"):
        upload.signed_commit(_RAW, "e" * 40)
    with pytest.raises(ValueError, match="headers"):
        upload.signed_commit(_RAW.replace(b"gpgsig ", b"encoding utf-8\ngpgsig "), _PARENT)


def test_inventory_revalidates_partial_remote_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Resume from current repository evidence rather than trusting a local receipt.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic GraphQL response boundary.

    Returns:
        None: Only the exact currently reachable blob is admitted.
    """
    monkeypatch.setattr(
        upload.GitHub, "request", lambda self, endpoint, payload=None: {"data": {"repository": {"b0": {"oid": _BLOB}, "b1": None}}}
    )
    client = upload.GitHub("example/project", upload.RateLimit(30))
    assert client.inventory([_BLOB, "e" * 40]) == {_BLOB}
    monkeypatch.setattr(upload.GitHub, "request", lambda self, endpoint, payload=None: {"data": {"repository": {"b0": {"oid": "f" * 40}}}})
    with pytest.raises(ValueError, match="unexpected"):
        client.inventory([_BLOB])


def test_api_failure_redacts_payload_and_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Surface rate timing without echoing reflected contents or retrying a failed write.

    Args:
        monkeypatch (pytest.MonkeyPatch): One rejected GitHub CLI request.

    Returns:
        None: The single request fails with bounded safe diagnostics.
    """
    calls: list[list[str]] = []

    def fail(arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """
        Return one synthetic secondary-rate refusal containing a secret-looking payload.

        Args:
            arguments (list[str]): Existing GitHub CLI invocation.
            **kwargs (object): Captured input and process options.

        Returns:
            subprocess.CompletedProcess[str]: Rejected request with a retry header.
        """
        calls.append(arguments)
        return subprocess.CompletedProcess(
            arguments, 1, 'HTTP/2.0 429 Too Many Requests\nRetry-After: 120\n\n{"message":"sensitive"}', "sensitive"
        )

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(ValueError, match="Retry-After seconds: 120") as failure:
        upload.GitHub("example/project", upload.RateLimit(30)).request("repos/example/project/git/blobs", {"content": "sensitive"})
    assert "sensitive" not in str(failure.value)
    assert len(calls) == 1


@pytest.mark.parametrize("apply", [False, True])
def test_transport_is_exact_and_never_moves_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, apply: bool) -> None:
    """
    Exercise local planning and resumed object transport with independent expected identities.

    Args:
        tmp_path (Path): Owned receipt destination.
        monkeypatch (pytest.MonkeyPatch): Local Git and authenticated API fixtures.
        apply (bool): Whether the explicit remote-object mode is selected.

    Returns:
        None: Dry-run makes no API calls; apply skips known blobs and verifies the exact signed commit.
    """
    calls: list[str] = []

    def local(checkout: Path, *arguments: str) -> bytes:
        """
        Return exact synthetic local Git objects without a real checkout or signer.

        Args:
            checkout (Path): Isolated test location.
            *arguments (str): One expected read-only Git operation.

        Returns:
            bytes: Exact fixture payload.
        """
        if arguments[:2] == ("remote", "get-url"):
            return b"git@github.com:example/project.git\n"
        if arguments[:2] == ("rev-parse", "HEAD"):
            return (_COMMIT + "\n").encode()
        if arguments[0] == "rev-parse":
            return ("f" * 40 + "\n").encode()
        if arguments[:2] == ("cat-file", "commit"):
            return _RAW
        assert arguments[0] in {"verify-commit", "status"}
        return b""

    def object_reply(self: upload.GitHub, endpoint: str, payload: dict[str, object] | None = None) -> upload.GitObject:
        """
        Return independently expected parent, tree and signed-commit identities.

        Args:
            self (upload.GitHub): Selected synthetic repository client.
            endpoint (str): Expected Git database route.
            payload (dict[str, object] | None): Exact creation data or None for the parent read.

        Returns:
            upload.GitObject: Existing parent or exact accepted object.
        """
        calls.append(endpoint)
        if endpoint.endswith(_PARENT):
            assert payload is None
            return upload.GitObject(_PARENT)
        if endpoint.endswith("/trees"):
            assert payload is not None and payload["tree"] == [{"path": "sample.txt", "mode": "100644", "sha": _BLOB, "type": "blob"}]
            return upload.GitObject(_TREE)
        assert endpoint.endswith("/commits")
        assert payload is not None and payload["message"] == "Message\n"
        assert str(payload["signature"]).endswith("-----END PGP SIGNATURE-----")
        return upload.GitObject(_COMMIT, True, "valid")

    monkeypatch.setattr(upload, "git", local)
    monkeypatch.setattr(
        upload, "changed_entries", lambda checkout, parent, commit: ([upload.TreeEntry("sample.txt", "100644", _BLOB)], {_BLOB: 12})
    )
    monkeypatch.setattr(upload.GitHub, "access", lambda self: upload.RepositoryAccess("example/project", "public", True))
    monkeypatch.setattr(upload.GitHub, "inventory", lambda self, identifiers: {_BLOB})
    monkeypatch.setattr(upload.GitHub, "object", object_reply)
    output = tmp_path / "receipt.json"
    upload.transport(tmp_path, "example/project", _COMMIT, _PARENT, output, 15, 1024, apply=apply)
    assert calls == (
        [f"repos/example/project/git/commits/{_PARENT}", "repos/example/project/git/trees", "repos/example/project/git/commits"]
        if apply
        else []
    )
    assert output.exists() is apply
    if apply:
        result = json.loads(output.read_text())
        assert result == {"repository": "example/project", "commit": _COMMIT, "present": [_BLOB], "complete": True, "refs_moved": False}
        assert output.stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="max-blob-bytes"):
        upload.transport(tmp_path, "example/project", _COMMIT, _PARENT, output, 15, 1, apply=True)
