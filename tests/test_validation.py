"""
Exercise source validation failures and the read-only versus updating hook boundary.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

from scripts import check


@pytest.mark.parametrize("source", ['"""One line."""\n', '"""\nSummary."""\n', "'''\nSummary.\n'''\n"])
def test_docstring_layout_rejects_shared_quote_lines(source: str) -> None:
    """
    Detect layouts that ordinary docstring conventions permit.

    Args:
        source (str): Syntactically valid, incorrectly laid-out module docstring.

    Returns:
        None: Each layout is diagnosed without changing source text.
    """
    assert len(check.docstring_findings(source, "example.py")) == 1


def test_docstring_layout_preserves_non_docstring_data() -> None:
    """
    Keep data strings outside the documentation-only quote rule.

    Returns:
        None: Proper documentation and unrelated string data pass.
    """
    source = '"""\nSummary.\n"""\nDATA = """a single-line data string"""\n'
    assert check.docstring_findings(source, "example.py") == []


@pytest.mark.parametrize(
    "source",
    ["VALUE = 1\n", "__all__ = list()\n", "__all__ = [1]\n", '__all__ = ["a", "a"]\na = 1\n', '__all__ = ["missing"]\n'],
)
def test_export_guard_rejects_ambiguous_contracts(source: str) -> None:
    """
    Reject missing, dynamic, duplicate and unbound package exports.

    Args:
        source (str): Invalid initializer contract.

    Returns:
        None: Each actual contract defect produces a finding.
    """
    assert check.export_findings(source, "pkg/example/__init__.py")


def test_export_guard_accepts_explicit_imports_and_empty_api() -> None:
    """
    Accept intentional empty APIs and statically bound imported exports.

    Returns:
        None: Legitimate explicit export contracts pass.
    """
    assert check.export_findings("__all__ = []\n", "example.py") == []
    assert check.export_findings('from .module import value\n__all__ = ("value",)\n', "example.py") == []


@pytest.mark.parametrize("defect", ["schema", "example", "missing"])
def test_schema_guard_rejects_invalid_contract_or_example(tmp_path: Path, defect: str) -> None:
    """
    Exercise schema meta-validation and the shipped-example consumer separately.

    Args:
        tmp_path (Path): Isolated schema and synthetic-example root.
        defect (str): Invalid schema definition or mismatched example payload.

    Returns:
        None: Valid inputs pass and the chosen semantic defect fails.
    """
    schemas = tmp_path / "pkg/bouncemarket/schemas"
    assets = tmp_path / "pkg/bouncemarket/assets"
    schemas.mkdir(parents=True)
    assets.mkdir(parents=True)
    board = schemas / "board.json"
    example = assets / "demo-board.json"
    board.write_text('{"type":"object","required":["x"]}', encoding="utf-8")
    example.write_text('{"x":1}', encoding="utf-8")
    assert check.schema_findings(tmp_path) == []
    if defect == "missing":
        board.unlink()
        with pytest.raises(ValueError, match="Missing packaged board schema"):
            check.schema_findings(tmp_path)
        return
    if defect == "schema":
        board.write_text('{"type":"unknown-type"}', encoding="utf-8")
    else:
        example.write_text("{}", encoding="utf-8")
    assert check.schema_findings(tmp_path)


def test_schema_references_do_not_fetch_network_resources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep unknown schema references explicit without contacting their URI.

    Args:
        tmp_path (Path): Isolated schema and example root.
        monkeypatch (pytest.MonkeyPatch): Network retrieval trap.

    Returns:
        None: Unknown references produce an offline finding without network retrieval.
    """
    schemas = tmp_path / "pkg/bouncemarket/schemas"
    assets = tmp_path / "pkg/bouncemarket/assets"
    schemas.mkdir(parents=True)
    assets.mkdir(parents=True)
    (schemas / "board.json").write_text('{"$ref":"https://example.com/unavailable-schema"}', encoding="utf-8")
    (assets / "demo-board.json").write_text("{}", encoding="utf-8")
    attempts: list[object] = []

    def forbid(request: object) -> None:
        """
        Reject any attempted test network retrieval.

        Args:
            request (object): Proposed retrieval request.

        Returns:
            None: No network response is supplied.

        Raises:
            AssertionError: Whenever retrieval is attempted.
        """
        attempts.append(request)
        raise AssertionError("Schema validation attempted network retrieval")

    monkeypatch.setattr(urllib.request, "urlopen", forbid)
    findings = check.schema_findings(tmp_path)
    assert len(findings) == 1
    assert findings[0].message == "Schema reference is unavailable offline"
    assert attempts == []


def test_readme_updater_and_read_only_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Prove that validation detects drift and only the explicit updater changes bytes.

    Args:
        tmp_path (Path): Isolated Markdown source root.
        monkeypatch (pytest.MonkeyPatch): Scoped source inventory and root.

    Returns:
        None: Drift fails without mutation, explicit regeneration repairs it, and checking passes.
    """
    readme = tmp_path / "README.md"
    original = f"# Example\n\nIntroduction.\n\n{check._CONTENTS_MARKER}\n<!-- mdformat-toc end -->\n\n## New section\n\nText.\n"
    readme.write_text(original, encoding="utf-8")
    monkeypatch.setattr(check, "_ROOT", tmp_path)
    monkeypatch.setattr(check, "source_paths", lambda: ["README.md"])
    environment = dict(os.environ)
    assert check.run_quality_check("documentation-contents", environment) != 0
    assert readme.read_text(encoding="utf-8") == original
    assert check.run_quality_check("documentation-contents", environment, write=True) == 0
    assert "[New section](#new-section)" in readme.read_text(encoding="utf-8")
    assert check.run_quality_check("documentation-contents", environment) == 0


def test_named_check_does_not_run_unselected_suites(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep one-hook execution separate from full tests and package builds.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped CLI and selected runner replacement.

    Returns:
        None: Only the requested named check executes with synthetic event context.
    """
    calls: list[str] = []

    def run(name: str, environment: dict[str, str], *, write: bool = False) -> int:
        """
        Observe the selected boundary without running an external tool.

        Args:
            name (str): Selected check identifier.
            environment (dict[str, str]): Explicit synthetic child context.
            write (bool): Whether this invocation permits regeneration.

        Returns:
            int: Successful fake-check status.
        """
        assert not write
        assert environment["GITHUB_EVENT_NAME"] == "pull_request"
        assert json.loads(Path(environment["GITHUB_EVENT_PATH"]).read_text())["repository"]["full_name"] == "example/research"
        calls.append(name)
        return 0

    monkeypatch.setattr(sys, "argv", ["check.py", "--check", "public-exports"])
    monkeypatch.setattr(check, "run_quality_check", run)
    assert check.main() == 0
    assert calls == ["public-exports"]


@pytest.mark.parametrize("name", ["pydocstyle", "pydoclint", "ruff-check", "ruff-format", "mypy"])
@pytest.mark.parametrize("empty", [False, True])
def test_python_tools_receive_explicit_owned_files(monkeypatch: pytest.MonkeyPatch, name: str, empty: bool) -> None:
    """
    Prevent Python tools from recursively scanning Python files inside Node dependencies.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped maintained inventory and child execution.
        name (str): Python checker whose input boundary is exercised.
        empty (bool): Exercise a missing owned inventory instead of the three-file case.

    Returns:
        None: Every Python checker receives explicit owned files instead of directory roots.
    """
    sources = [] if empty else ["pkg/example.py", "scripts/check.py", "tests/test_example.py"]
    calls: list[list[str]] = []

    def run(command: list[str], *, cwd: Path, env: dict[str, str], check: bool) -> subprocess.CompletedProcess[bytes]:
        """
        Capture a checker invocation without starting another process.

        Args:
            command (list[str]): Explicit executable and file arguments.
            cwd (Path): Owning project root.
            env (dict[str, str]): Explicit child environment.
            check (bool): Whether subprocess exceptions were requested.

        Returns:
            subprocess.CompletedProcess[bytes]: Successful synthetic process result.
        """
        assert cwd.is_dir()
        assert env == {}
        assert not check
        calls.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(check, "source_paths", lambda: [*sources, "README.md", "build/ignored.txt"])
    monkeypatch.setattr(subprocess, "run", run)
    if empty:
        with pytest.raises(ValueError, match="No maintained Python inputs"):
            check.run_quality_check(name, {})
        assert calls == []
    else:
        assert check.run_quality_check(name, {}) == 0
        assert calls[0][-len(sources) :] == sources
        assert not {"pkg", "tests", "scripts"}.intersection(calls[0])


def test_source_inventory_handles_deleted_files_without_hiding_broken_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep working-tree moves usable before staging while preserving real read failures.

    Args:
        tmp_path (Path): Existing additions, a deleted path, and a broken link.
        monkeypatch (pytest.MonkeyPatch): Synthetic Git inventory and owning source root.

    Returns:
        None: Only the deleted entry is excluded; broken source access still fails explicitly.
    """
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "added.py").write_text('"""\nSynthetic module.\n"""\n')
    (package / "broken.py").symlink_to("missing-target.py")
    (tmp_path / "README.md").write_text("# Synthetic project\n")

    def run(command: list[str], *, cwd: Path, capture_output: bool, text: bool, check: bool) -> subprocess.CompletedProcess[str]:
        """
        Supply Git's cached and untracked entries without creating a repository fixture.

        Args:
            command (list[str]): Explicit Git inventory invocation.
            cwd (Path): Owning synthetic workspace.
            capture_output (bool): Whether output capture is requested.
            text (bool): Whether NUL-delimited output is decoded as text.
            check (bool): Whether Git failure must raise.

        Returns:
            subprocess.CompletedProcess[str]: Successful inventory with a deleted cached path.
        """
        assert command == ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        assert cwd == tmp_path
        assert capture_output and text and check
        return subprocess.CompletedProcess(command, 0, stdout="pkg/deleted.py\0pkg/added.py\0README.md\0pkg/broken.py\0pkg/added.py\0")

    monkeypatch.setattr(check, "_ROOT", tmp_path)
    monkeypatch.setattr(subprocess, "run", run)
    assert check.source_paths() == ["README.md", "pkg/added.py", "pkg/broken.py"]
    with pytest.raises(FileNotFoundError):
        check.python_findings(check.docstring_findings)
