"""
Run the same bounded validation suites locally and in GitHub Actions.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[1]
_EVENTS = ("pull_request", "push", "workflow_dispatch")
_CONTENTS_MARKER = "<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->"


def markdown_paths() -> list[str]:
    """
    Discover maintained Markdown through Git rather than dependency directories.

    Returns:
        list[str]: Sorted tracked and nonignored Markdown paths.

    Raises:
        ValueError: If the source inventory cannot be read.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.md"],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError("Could not inventory maintained Markdown") from error
    return sorted({name for name in result.stdout.split("\0") if name})


def validate_event_routes() -> None:
    """
    Require a synthetic replay fixture for every declared top-level CI trigger.

    Returns:
        None: Validates declared routes and README navigation before checks run.

    Raises:
        ValueError: If a trigger lacks replay coverage or a README lacks a contents marker.
    """
    workflow = yaml.safe_load((_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    # YAML 1.1 treats the Actions key 'on' as a boolean unless it is quoted.
    triggers = workflow.get("on", workflow.get(True))
    if not isinstance(triggers, dict) or set(triggers) != set(_EVENTS):
        raise ValueError("CI trigger inventory does not match the maintained event replay routes")
    for event in _EVENTS:
        fixture = _ROOT / f"tests/fixtures/events/{event}.json"
        if not fixture.is_file():
            raise ValueError(f"Missing synthetic event fixture: {event}")
        payload = json.loads(fixture.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("repository"), dict):
            raise ValueError(f"Malformed synthetic event fixture: {event}")
        if payload["repository"].get("full_name") != "example/research":
            raise ValueError(f"Event fixture must use a synthetic repository: {event}")
    for name in markdown_paths():
        path = _ROOT / name
        if path.name.casefold() == "readme.md" and _CONTENTS_MARKER not in path.read_text(encoding="utf-8"):
            raise ValueError(f"README lacks the maintained three-level contents marker: {name}")
    # Formatting must preserve the machine-readable portable agent entrypoint.
    skill = (_ROOT / "SKILL.md").read_text(encoding="utf-8")
    parts = skill.split("---", 2)
    metadata = yaml.safe_load(parts[1]) if len(parts) == 3 and not parts[0].strip() else None
    if not isinstance(metadata, dict) or not all(isinstance(metadata.get(key), str) for key in ("name", "description")):
        raise ValueError("SKILL.md lacks valid name/description YAML frontmatter")


def main() -> int:
    """
    Select validation work and provide explicit synthetic GitHub event context.

    Returns:
        int: Zero on success or the first failed check's status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("quality", "test", "build", "all"), default="all")
    parser.add_argument("--event", choices=_EVENTS, default="pull_request")
    parser.add_argument("--debug", action="store_true", help="emit diagnostic audit logs to stderr")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    environment = dict(os.environ)
    environment["GITHUB_EVENT_NAME"] = arguments.event
    environment["GITHUB_EVENT_PATH"] = str(_ROOT / f"tests/fixtures/events/{arguments.event}.json")
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")
    logging.info("Starting %s checks with synthetic %s context", arguments.suite, arguments.event)
    try:
        validate_event_routes()
    except (OSError, ValueError) as error:
        logging.error("Validation setup failed: %s", error)
        return 2

    commands: list[list[str]] = []
    if arguments.suite in {"quality", "all"}:
        commands.extend(
            [
                [sys.executable, "-m", "ruff", "check", "pkg", "tests", "scripts"],
                [sys.executable, "-m", "ruff", "format", "--check", "pkg", "tests", "scripts"],
                [sys.executable, "-m", "mypy"],
                [sys.executable, "-m", "pydocstyle", "pkg", "tests", "scripts"],
                [str(Path(sys.executable).with_name("pydoclint")), "pkg", "tests", "scripts"],
                [sys.executable, "-m", "mdformat", "--check", *markdown_paths()],
                [str(Path(sys.executable).with_name("actionlint"))],
            ]
        )
    if arguments.suite in {"test", "all"}:
        commands.append([sys.executable, "-m", "pytest"])
    if arguments.suite in {"build", "all"}:
        commands.append(["poetry", "build"])
        # Poetry must select this checkout rather than a parent process's active environment.
        environment.pop("VIRTUAL_ENV", None)
        environment.pop("POETRY_ACTIVE", None)

    for command in commands:
        logging.info("Running %s", " ".join(command[1:] if command[0] == sys.executable else command))
        result = subprocess.run(command, cwd=_ROOT, env=environment, check=False)
        if result.returncode:
            logging.error("Check failed with status %d", result.returncode)
            return result.returncode
    logging.info("Completed %s checks", arguments.suite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
