"""
Verify that tests run under a supported synthetic GitHub event fixture.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml
from bouncemarket import env

from scripts import check


def test_event_context() -> None:
    """
    Bind the current test execution to a maintained replay route.

    Returns:
        None: Trigger coverage and synthetic event identity are asserted.
    """
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    events = workflow["on"]
    assert set(events) == {path.stem for path in (root / "tests/fixtures/events").glob("*.json")}
    event_name = env.get("GITHUB_EVENT_NAME", "pull_request")
    event_path = Path(env.get("GITHUB_EVENT_PATH", str(root / f"tests/fixtures/events/{event_name}.json")))
    assert event_name in events
    payload = json.loads(event_path.read_text(encoding="utf-8"))
    assert payload["repository"]["full_name"] == "example/research"


def test_poetry_environment_matches_hook_paths() -> None:
    """
    Keep fresh installations in the project environment required by local and CI hooks.

    Returns:
        None: Maintained Poetry configuration and hook interpreter contracts agree.
    """
    root = Path(__file__).resolve().parents[1]
    settings = tomllib.loads((root / "poetry.toml").read_text(encoding="utf-8"))
    hooks = yaml.safe_load((root / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    assert settings["virtualenvs"]["in-project"] is True
    assert all(
        hook["entry"].startswith(".venv/bin/python ") for repo in hooks["repos"] for hook in repo["hooks"] if hook["language"] == "system"
    )


def test_hook_stages_and_ci_consume_the_same_named_checks() -> None:
    """
    Require complete named-check coverage and read-only CI without duplicating full tests.

    Returns:
        None: Every maintained check is wired, CI checks rather than updates, and tests stay independent.
    """
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / ".pre-commit-config.yaml").read_text())
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}
    selected = {
        arguments[arguments.index("--check") + 1] for hook in hooks.values() if "--check" in (arguments := shlex.split(hook["entry"]))
    }
    assert selected == set(check._QUALITY_CHECKS)
    assert hooks["documentation-contents"]["stages"] == ["pre-commit"]
    assert "--write" in hooks["documentation-contents"]["entry"]
    assert hooks["documentation-contents-check"]["stages"] == ["pre-push", "manual"]
    assert "--write" not in hooks["documentation-contents-check"]["entry"]
    assert hooks["tests"]["stages"] == ["pre-push"]
    stages = {
        stage: {name for name, hook in hooks.items() if stage in hook.get("stages", config["default_stages"])}
        for stage in ("pre-commit", "pre-push", "manual")
    }
    assert stages["manual"] == stages["pre-push"] - {"tests"}
    assert stages["pre-commit"] - {"documentation-contents"} == stages["manual"] - {"documentation-contents-check"}
    workflow = yaml.safe_load((root / ".github/workflows/stage-quality.yml").read_text())
    steps = workflow["jobs"]["check"]["steps"]
    assert any(step.get("run") == "npm --prefix scripts/documentation ci --ignore-scripts" for step in steps)
    assert any(step.get("run") == "poetry run pre-commit run --all-files --hook-stage manual" for step in steps)
    assert any(step.get("with", {}).get("node-version-file") == ".tool-versions" for step in steps)


def test_actionlint_uses_the_locked_shellcheck(tmp_path: Path) -> None:
    """
    Prove that workflow lint actually detects embedded shell defects.

    Args:
        tmp_path (Path): Isolated synthetic workflow source.

    Returns:
        None: Valid quoted shell passes and its unquoted form fails specifically with SC2086.
    """
    tools = Path(sys.executable).parent
    workflow = tmp_path / "ci.yml"
    step = {"env": {"INPUT": "two words"}, "run": 'echo "$INPUT"'}
    payload = {
        "name": "Synthetic",
        "on": "push",
        "jobs": {"check": {"runs-on": "ubuntu-24.04", "steps": [step]}},
    }
    workflow.write_text(yaml.safe_dump(payload), encoding="utf-8")
    environment = dict(env)
    environment["PATH"] = f"{tools}:/usr/bin:/bin"
    valid = subprocess.run([str(tools / "actionlint"), str(workflow)], env=environment, capture_output=True, text=True, check=False)
    assert valid.returncode == 0, valid.stdout + valid.stderr
    step["run"] = "echo $INPUT"
    workflow.write_text(yaml.safe_dump(payload), encoding="utf-8")
    invalid = subprocess.run([str(tools / "actionlint"), str(workflow)], env=environment, capture_output=True, text=True, check=False)
    assert invalid.returncode != 0
    assert "SC2086" in invalid.stdout + invalid.stderr


@pytest.mark.parametrize("defect", ["missing-route", "missing-fixture", "malformed-fixture"])
def test_event_guard_rejects_gaps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str) -> None:
    """
    Prove that the replay guard rejects missing routes and invalid synthetic inputs.

    Args:
        tmp_path (Path): Isolated synthetic workflow directory.
        monkeypatch (pytest.MonkeyPatch): Scoped source-root and Markdown inventory overrides.
        defect (str): Missing or malformed contract to exercise.

    Returns:
        None: The guard fails before invoking any test or external tool.
    """
    workflows = tmp_path / ".github/workflows"
    fixtures = tmp_path / "tests/fixtures/events"
    workflows.mkdir(parents=True)
    fixtures.mkdir(parents=True)
    events = {"pull_request": None, "push": None, "workflow_dispatch": None}
    if defect == "missing-route":
        del events["push"]
    (workflows / "ci.yml").write_text(yaml.safe_dump({"on": events}), encoding="utf-8")
    for event in ("pull_request", "push", "workflow_dispatch"):
        (fixtures / f"{event}.json").write_text('{"repository":{"full_name":"example/research"}}', encoding="utf-8")
    if defect == "missing-fixture":
        (fixtures / "push.json").unlink()
    if defect == "malformed-fixture":
        (fixtures / "push.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(check, "_ROOT", tmp_path)
    monkeypatch.setattr(check, "markdown_paths", lambda: [])
    with pytest.raises(ValueError):
        check.validate_event_routes()


def test_skill_metadata_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Detect a damaged portable entrypoint even when event replay coverage is valid.

    Args:
        tmp_path (Path): Isolated validation source tree.
        monkeypatch (pytest.MonkeyPatch): Scoped root and Markdown inventory overrides.

    Returns:
        None: Valid frontmatter passes and a formatter-damaged header fails.
    """
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / ".github/workflows", tmp_path / ".github/workflows")
    shutil.copytree(root / "tests/fixtures/events", tmp_path / "tests/fixtures/events")
    skill = tmp_path / "SKILL.md"
    skill.write_text("---\nname: synthetic\ndescription: Synthetic entrypoint\n---\n\n# Skill\n", encoding="utf-8")
    monkeypatch.setattr(check, "_ROOT", tmp_path)
    monkeypatch.setattr(check, "markdown_paths", lambda: [])
    check.validate_event_routes()
    skill.write_text("______\n\n## name: synthetic description: Synthetic entrypoint\n", encoding="utf-8")
    with pytest.raises(ValueError, match="frontmatter"):
        check.validate_event_routes()
