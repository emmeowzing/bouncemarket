"""
Verify immutable image acceptance and publication authority without contacting Docker or a registry.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml
from bouncemarket import env

from scripts.containers import publish


@pytest.mark.parametrize("defect", ["source", "architecture", "config"])
def test_image_publication_rejects_drift_before_any_push(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str) -> None:
    """
    Stop source, architecture or image-config substitution before it can reach the registry.

    Args:
        tmp_path (Path): Isolated downloaded artifact directory.
        monkeypatch (pytest.MonkeyPatch): Synthetic Docker executable boundary.
        defect (str): Producer ownership defect to introduce.

    Returns:
        None: Exact accepted config and source ownership are required; no image push occurs.
    """
    revision = "a" * 40
    directory = tmp_path / f"container-images-{revision}-amd64-1"
    directory.mkdir()
    receipt = {"source_revision": revision, "architecture": "amd64", "production_id": "sha256:" + "1" * 64}
    if defect == "source":
        receipt["source_revision"] = "b" * 40
    if defect == "architecture":
        receipt["architecture"] = "arm64"
    (directory / "receipt.json").write_text(json.dumps(receipt))
    calls: list[list[str]] = []

    def run(arguments: list[str], *, timeout: float = 120) -> str:
        """
        Supply a substituted local image config and retain every attempted external operation.

        Args:
            arguments (list[str]): Selected Docker operation.
            timeout (float): Explicit bounded process budget.

        Returns:
            str: Synthetic config identity or empty successful output.
        """
        assert timeout > 0
        calls.append(arguments)
        return "sha256:" + "2" * 64 if "inspect" in arguments else ""

    monkeypatch.setattr(publish, "run", run)
    with pytest.raises(ValueError, match="receipt|config"):
        publish.publish(tmp_path, "example/research", revision)
    assert not any("push" in call for call in calls)


@pytest.mark.parametrize(
    ("event", "reference", "enabled"),
    [
        ("pull_request", "refs/heads/example", "true"),
        ("workflow_dispatch", "refs/tags/v1.0.0", "true"),
        ("push", "refs/heads/example", "false"),
    ],
)
def test_image_publication_requires_branch_authority_and_activation(
    monkeypatch: pytest.MonkeyPatch, event: str, reference: str, enabled: str
) -> None:
    """
    Reject publication before artifact discovery when a caller lacks the trusted branch-push context.

    Args:
        monkeypatch (pytest.MonkeyPatch): Synthetic untrusted platform context and process arguments.
        event (str): Synthetic triggering event.
        reference (str): Synthetic branch or tag reference.
        enabled (str): Explicit registry activation state.

    Returns:
        None: Pull requests cannot enter registry publication through the CLI boundary.
    """
    monkeypatch.setattr(sys, "argv", ["publish"])
    monkeypatch.setitem(env, "GITHUB_EVENT_NAME", event)
    monkeypatch.setitem(env, "GITHUB_REF", reference)
    monkeypatch.setitem(env, "BOUNCEMARKET_CONTAINER_PUBLICATION", enabled)
    with pytest.raises(ValueError, match="trusted repository branch|explicit GHCR"):
        publish.main()


@pytest.mark.parametrize(
    ("reference", "private", "repository", "default_branch", "allowed"),
    [
        ("refs/heads/main", False, "example/research", "main", True),
        ("refs/heads/feature", False, "example/research", "main", False),
        ("refs/heads/main", True, "example/research", "main", False),
        ("refs/heads/main", False, "another/research", "main", False),
        ("refs/heads/None", False, "example/research", None, False),
        ("refs/heads/", False, "example/research", "", False),
    ],
)
def test_image_publication_requires_public_default_branch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reference: str,
    private: bool,
    repository: str,
    default_branch: str | None,
    allowed: bool,
) -> None:
    """
    Admit the public default branch only, keeping retention deployed before registry mutation.

    Args:
        tmp_path (Path): Isolated platform event file and unused artifact root.
        monkeypatch (pytest.MonkeyPatch): Synthetic platform context and publication boundary.
        reference (str): Branch requesting publication.
        private (bool): Authoritative repository visibility from the event.
        repository (str): Repository claimed by the event.
        default_branch (str | None): Authoritative default branch, including invalid missing metadata.
        allowed (bool): Whether the complete context authorizes the publication boundary.

    Returns:
        None: Unauthorized contexts fail before Docker or registry access.
    """
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps({"repository": {"full_name": repository, "private": private, "default_branch": default_branch}}))
    monkeypatch.setattr(sys, "argv", ["publish", "--root", str(tmp_path)])
    for name, value in {
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_REF": reference,
        "GITHUB_REPOSITORY": "example/research",
        "GITHUB_SHA": "a" * 40,
        "GITHUB_EVENT_PATH": str(event_path),
        "BOUNCEMARKET_CONTAINER_PUBLICATION": "true",
    }.items():
        monkeypatch.setitem(env, name, value)
    monkeypatch.delitem(env, "GITHUB_STEP_SUMMARY", raising=False)
    calls: list[tuple[Path, str, str]] = []

    def record_publication(root: Path, selected_repository: str, revision: str) -> dict[str, str]:
        """
        Record the admitted publication without invoking Docker or the registry.

        Args:
            root (Path): Selected accepted artifact directory.
            selected_repository (str): Repository passed through the authority check.
            revision (str): Immutable revision passed through the authority check.

        Returns:
            dict[str, str]: Empty synthetic publication result.
        """
        calls.append((root, selected_repository, revision))
        return {}

    monkeypatch.setattr(publish, "publish", record_publication)
    if allowed:
        assert publish.main() == 0
        assert calls == [(tmp_path, "example/research", "a" * 40)]
    else:
        with pytest.raises(ValueError, match="public repository's default branch"):
            publish.main()
        assert not calls


def test_container_workflow_preserves_independent_checks_and_writer_boundaries() -> None:
    """
    Follow actual image consumers through build, verification, publication and independent maintenance.

    Returns:
        None: Source/image checks remain parallel, every publisher is gated, and registry mutation is scoped.
    """
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]
    for name in ("quality", "test", "containers"):
        assert "needs" not in jobs[name]
    assert set(jobs["container-publish"]["needs"]) == {"quality", "test", "containers"}
    assert "github.event_name == 'push'" in jobs["container-publish"]["if"]
    assert "github.ref == format('refs/heads/{0}', github.event.repository.default_branch)" in jobs["container-publish"]["if"]
    assert "vars.BOUNCEMARKET_CONTAINER_PUBLICATION == 'true'" in jobs["container-publish"]["if"]
    assert jobs["container-publish"]["permissions"] == {"contents": "read", "packages": "write"}
    assert set(jobs["required"]["needs"]) == {"quality", "test", "containers"}
    producer = yaml.safe_load((root / ".github/workflows/stage-container.yml").read_text())
    archive_steps = [step for step in producer["jobs"]["build"]["steps"] if "if" in step]
    assert len(archive_steps) == 2
    assert all("github.ref == format('refs/heads/{0}', github.event.repository.default_branch)" in step["if"] for step in archive_steps)
    matrix = producer["jobs"]["build"]["strategy"]["matrix"]["include"]
    assert {item["architecture"] for item in matrix} == {"amd64", "arm64"}
    assert producer["jobs"]["build"]["strategy"]["fail-fast"] is False
    publisher = yaml.safe_load((root / ".github/workflows/stage-container-publish.yml").read_text())
    maintenance = yaml.safe_load((root / ".github/workflows/container-maintenance.yml").read_text())
    assert publisher["jobs"]["publish"]["concurrency"] == maintenance["concurrency"]
    assert set(maintenance["on"]) == {"schedule", "workflow_dispatch"}
    compose = yaml.safe_load((root / "services/cli-compose.yaml").read_text())
    assert all(entry.split(":", 1)[0].startswith("/") for entry in compose["services"]["cli"]["tmpfs"])


def test_installed_image_dry_run_probe_uses_no_order_transport() -> None:
    """
    Exercise the same paper purchase and settlement probe mounted into both container targets.

    Returns:
        None: The probe requires a hypothetical win and zero live order calls without container-only dependencies.
    """
    from scripts.containers.probe import check_hypothetical_orders

    check_hypothetical_orders()
