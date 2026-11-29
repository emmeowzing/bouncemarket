"""
Verify signed source binding, immutable registry retries and publication dependency gates.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import httpx
import pytest
import yaml

from scripts import release


def test_tag_requires_verified_annotated_exact_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reject lightweight, unverified and wrong-source release tags before building artifacts.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic GitHub CLI responses, without live credentials.

    Returns:
        None: Only the verified canonical tag binding is admitted.
    """
    responses: list[object] = []

    def run(arguments: list[str], *, check: bool, capture_output: bool, text: bool, timeout: int) -> subprocess.CompletedProcess[str]:
        """
        Supply one scoped public GitHub API response.

        Args:
            arguments (list[str]): Expected read-only gh invocation.
            check (bool): Required subprocess success propagation.
            capture_output (bool): Structured response capture.
            text (bool): JSON text mode.
            timeout (int): Finite command budget.

        Returns:
            subprocess.CompletedProcess[str]: Synthetic API JSON.
        """
        assert arguments[:2] == ["gh", "api"] and check and capture_output and text and timeout == 30
        return subprocess.CompletedProcess(arguments, 0, json.dumps(responses.pop(0)), "")

    monkeypatch.setattr(subprocess, "run", run)
    for verified, revision, permitted in ((True, "abc", True), (False, "abc", False), (True, "other", False)):
        responses[:] = [
            {"object": {"type": "tag", "sha": "tag-object"}},
            {"object": {"type": "commit", "sha": revision}, "verification": {"verified": verified}},
        ]
        if permitted:
            assert release.verify_tag("v0.1.0", "example/research", "abc") == "0.1.0"
        else:
            with pytest.raises(ValueError, match="immutable"):
                release.verify_tag("v0.1.0", "example/research", "abc")
    responses[:] = [{"object": {"type": "commit"}}]
    with pytest.raises(ValueError, match="annotated"):
        release.verify_tag("v0.1.0", "example/research", "abc")
    with pytest.raises(ValueError, match="prefixed"):
        release.verify_tag("0.1.0", "example/research", "abc")


def test_registry_checks_exact_pair_and_downloaded_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Allow only identical partial-upload retries and require the complete exact downloaded pair afterward.

    Args:
        tmp_path (Path): Isolated synthetic wheel/source files.
        monkeypatch (pytest.MonkeyPatch): Immediate deterministic metadata propagation retries.

    Returns:
        None: Missing, mismatched, yanked and altered download paths cannot establish publication success.
    """
    names = ("bouncemarket_research-0.1.0-py3-none-any.whl", "bouncemarket_research-0.1.0.tar.gz")
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
    manifest = release.artifact_manifest(tmp_path, "0.1.0", "abc")
    state = {"missing": False, "mismatch": False, "yanked": False, "altered": False}

    def transport(request: httpx.Request) -> httpx.Response:
        """
        Serve synthetic official-host metadata and distributions.

        Args:
            request (httpx.Request): Explicit PyPI metadata or distribution retrieval.

        Returns:
            httpx.Response: Controlled registry or file bytes.
        """
        if request.url.host == "pypi.org":
            if state["missing"]:
                return httpx.Response(404)
            return httpx.Response(
                200,
                json={
                    "urls": [
                        {
                            "filename": name,
                            "digests": {"sha256": "different" if state["mismatch"] else hashlib.sha256(name.encode()).hexdigest()},
                            "yanked": state["yanked"],
                            "url": f"https://files.pythonhosted.org/{name}",
                        }
                        for name in names
                    ]
                },
            )
        return httpx.Response(200, content=b"changed" if state["altered"] else request.url.path[1:].encode())

    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        release.verify_registry(manifest, client=client)
        release.verify_registry(manifest, require_complete=True, client=client)
        for key in state:
            state[key] = True
            if key == "missing":
                release.verify_registry(manifest, client=client)
            with pytest.raises(ValueError):
                release.verify_registry(manifest, require_complete=True, client=client)
            state[key] = False
    (tmp_path / names[1]).rename(tmp_path / "bouncemarket_research-0.1.00.tar.gz")
    with pytest.raises(ValueError, match="tag-versioned"):
        release.artifact_manifest(tmp_path, "0.1.0", "abc")


def test_release_workflow_gates_upload_and_verifies_skipped_publisher() -> None:
    """
    Preserve parallel source checks, least upload privilege and a terminal check despite optional skip paths.

    Returns:
        None: Reviewed actual workflow dependencies, event scopes and upload settings are asserted.
    """
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/publish.yml").read_text())
    jobs = workflow["jobs"]
    assert jobs["publish"]["needs"] == "draft"
    assert "!cancelled()" in jobs["publish"]["if"]
    assert "needs.draft.result == 'success'" in jobs["publish"]["if"]
    for producer in ("quality", "test", "sign", "containers"):
        assert f"needs.{producer}.result == 'success'" in jobs["draft"]["if"]
    for producer in ("quality", "test", "build", "containers"):
        assert "needs" not in jobs[producer]
    assert jobs["publish"]["permissions"] == {"id-token": "write"}
    assert jobs["publish"]["environment"]["name"] == "pypi"
    assert "needs.publish.result" not in jobs["verify"]["if"]
    assert "!cancelled()" in jobs["verify"]["if"]
    assert set(jobs["verify"]["needs"]) == {"build", "sign", "publish", "finalize"}
    assert jobs["sign"]["environment"] == "release"
    assert jobs["draft"]["permissions"] == jobs["finalize"]["permissions"] == {"contents": "write"}
    assert all("COSIGN_PRIVATE_KEY" not in json.dumps(jobs[name]) for name in ("draft", "publish", "finalize", "verify"))
    assert "exclude" not in jobs["publish"]["steps"][-1]["with"]
    assert workflow["on"] == {"push": {"tags": ["v*"]}}
    source_workflow = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())
    assert source_workflow["on"]["push"] == {"branches": ["**"]}
