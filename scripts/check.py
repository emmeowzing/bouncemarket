"""
Run the same bounded validation suites locally and in GitHub Actions.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import yaml
from attrs import frozen
from bouncemarket import env
from jsonschema import SchemaError, ValidationError
from jsonschema.validators import validator_for
from referencing import Registry
from referencing.exceptions import Unresolvable

_ROOT = Path(__file__).resolve().parents[1]
_EVENTS = ("pull_request", "push", "workflow_dispatch")
_CONTENTS_MARKER = "<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->"
_QUALITY_CHECKS = (
    "pydocstyle",
    "pydoclint",
    "docstring-layout",
    "public-exports",
    "ruff-check",
    "ruff-format",
    "mypy",
    "schema-artifacts",
    "event-routes",
    "documentation-contents",
    "markdown-format",
    "documentation-syntax",
    "mermaid-check",
    "markdown-structure",
    "documentation-prose",
    "javascript",
    "documentation-contracts",
    "actionlint",
    "ci-dependency-contracts",
)


@frozen
class Finding:
    """
    Locate one actionable source validation failure.

    Attributes:
        path (str): Repository-relative source name.
        line (int): One-based location, or one for file-level findings.
        message (str): Diagnostic without source payloads.
    """

    path: str
    line: int
    message: str


def docstring_findings(source: str, path: str) -> list[Finding]:
    """
    Require separate triple-double-quote lines for documented definitions.

    Python parsing errors propagate to the orchestration boundary.

    Args:
        source (str): Complete Python source text.
        path (str): Repository-relative diagnostic name.

    Returns:
        list[Finding]: Layout violations; presence and content belong to pydocstyle.

    """
    lines = source.splitlines()
    findings: list[Finding] = []

    # Inspect actual docstrings, preserving unrelated multiline data and comments.
    for node in ast.walk(ast.parse(source, filename=path)):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) or not ast.get_docstring(node):
            continue
        statement = node.body[0]
        if lines[statement.lineno - 1].strip() != '"""' or statement.end_lineno is None or lines[statement.end_lineno - 1].strip() != '"""':
            findings.append(Finding(path, statement.lineno, "Put opening and closing triple double quotes on separate lines"))
    return findings


def export_findings(source: str, path: str) -> list[Finding]:
    """
    Require explicit, unique exports in a runtime package initializer.

    Python parsing errors propagate to the orchestration boundary.

    Args:
        source (str): Complete initializer text.
        path (str): Repository-relative diagnostic name.

    Returns:
        list[Finding]: Missing, dynamic, duplicate or unbound export diagnostics.

    """
    tree = ast.parse(source, filename=path)
    bindings: set[str] = set()
    exports: ast.expr | None = None

    # Keep this contract static: imported export lists require a deliberate policy change.
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bindings.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            bindings.update(target.id for target in targets if isinstance(target, ast.Name))
            if any(isinstance(target, ast.Name) and target.id == "__all__" for target in targets):
                exports = node.value
    if exports is None:
        return [Finding(path, 1, "Declare a literal __all__ for the runtime package")]
    try:
        names: object = ast.literal_eval(exports)
    except ValueError, TypeError:
        return [Finding(path, exports.lineno, "__all__ must be a literal list or tuple of names")]
    if not isinstance(names, (list, tuple)) or any(not isinstance(name, str) for name in names):
        return [Finding(path, exports.lineno, "__all__ must contain only strings")]
    if len(set(names)) != len(names):
        return [Finding(path, exports.lineno, "__all__ contains duplicate names")]
    missing = sorted(set(names) - bindings)
    return [Finding(path, exports.lineno, f"Unbound export: {name}") for name in missing]


def schema_findings(root: Path) -> list[Finding]:
    """
    Check packaged schema syntax and the shipped synthetic board's conformance.

    File access and JSON decoding failures propagate to the orchestration boundary.

    Args:
        root (Path): Owning repository directory.

    Returns:
        list[Finding]: Invalid schema or bundled-example diagnostics.

    Raises:
        ValueError: If a schema is not an object or the board schema is absent.
    """
    findings: list[Finding] = []
    schemas = root / "pkg/bouncemarket/schemas"
    definitions: dict[str, dict[str, object]] = {}

    # Meta-schema validation stays offline; existing protocol tests cover payload behavior.
    for path in sorted(schemas.glob("*.json")):
        schema: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(schema, dict):
            raise ValueError(f"Schema must be a JSON object: {path.relative_to(root)}")
        definitions[path.name] = schema
        try:
            validator_for(schema).check_schema(schema)
        except SchemaError:
            findings.append(Finding(str(path.relative_to(root)), 1, "Invalid JSON Schema"))
    if findings:
        return findings

    if "board.json" not in definitions:
        raise ValueError("Missing packaged board schema")
    board_schema = definitions["board.json"]
    example = root / "pkg/bouncemarket/assets/game-board.json"
    try:
        validator_for(board_schema)(board_schema, registry=Registry()).validate(json.loads(example.read_text(encoding="utf-8")))
    except ValidationError:
        findings.append(Finding(str(example.relative_to(root)), 1, "Synthetic board does not match its packaged schema"))
    except Unresolvable:
        findings.append(Finding("pkg/bouncemarket/schemas/board.json", 1, "Schema reference is unavailable offline"))
    return findings


def source_paths() -> list[str]:
    """
    Discover existing maintained entries through Git, including untracked additions.

    Deleted tracked paths are excluded. Broken links and inaccessible entries remain
    visible to the selected checker instead of being mistaken for deleted files.

    Returns:
        list[str]: Sorted existing tracked and nonignored source paths.

    Raises:
        ValueError: If the source inventory cannot be read.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError("Could not inventory maintained sources") from error
    paths = set()
    for name in result.stdout.split("\0"):
        if not name:
            continue

        # Git's index can still name a removed working-tree file during a move.
        try:
            (_ROOT / name).lstat()
        except FileNotFoundError:
            continue
        paths.add(name)
    return sorted(paths)


def markdown_paths() -> list[str]:
    """
    Select maintained Markdown, including case variants and long suffixes.

    Returns:
        list[str]: Sorted Markdown paths outside ignored dependency and runtime trees.
    """
    return [name for name in source_paths() if Path(name).suffix.lower() in {".md", ".markdown"}]


def python_paths() -> list[str]:
    """
    Select maintained Python files without descending into installed dependencies.

    Returns:
        list[str]: Git-owned Python inputs under the implementation, test and script roots.
    """
    return [name for name in source_paths() if name.startswith(("pkg/", "tests/", "scripts/")) and Path(name).suffix == ".py"]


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
    research_path = _ROOT / ".github/workflows/research.yml"
    if research_path.exists():
        research = yaml.safe_load(research_path.read_text())
        for mode in research["on"]["workflow_dispatch"]["inputs"]["mode"]["options"]:
            scenario = _ROOT / f"tests/fixtures/events/research/{mode}.json"
            if not scenario.is_file() or json.loads(scenario.read_text()).get("inputs", {}).get("mode") != mode:
                raise ValueError(f"Missing or mismatched manual research event fixture: {mode}")
    maintenance_path = _ROOT / ".github/workflows/container-maintenance.yml"
    if maintenance_path.exists():
        maintenance = yaml.safe_load(maintenance_path.read_text())
        fixtures = _ROOT / "tests/fixtures/events/container-maintenance"
        if set(maintenance["on"]) != {path.stem for path in fixtures.glob("*.json")}:
            raise ValueError("Container-maintenance triggers differ from their replay fixtures")
        for trigger in maintenance["on"]:
            payload = json.loads((fixtures / (trigger + ".json")).read_bytes())
            if payload.get("repository", {}).get("full_name") != "example/research":
                raise ValueError("Container-maintenance fixtures must use a synthetic repository")
    gpu_path = _ROOT / ".github/workflows/gpu.yml"
    if gpu_path.exists():
        gpu = yaml.safe_load(gpu_path.read_text())
        if set(gpu["on"]) != {"workflow_dispatch"}:
            raise ValueError("GPU execution must remain an explicitly dispatched pipeline")
        for gpu_scenario, approved in (("approved", "true"), ("withheld", "false")):
            fixture = _ROOT / f"tests/fixtures/events/gpu/{gpu_scenario}.json"
            payload = json.loads(fixture.read_bytes())
            if (
                payload.get("repository", {}).get("full_name") != "example/research"
                or payload.get("inputs", {}).get("cost_approved") != approved
                or payload.get("inputs", {}).get("runner_label") != "example-gpu-t4"
            ):
                raise ValueError("GPU replay fixtures must preserve synthetic runner identity and explicit cost approval")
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


def python_findings(validator: Callable[[str, str], list[Finding]], *, initializers_only: bool = False) -> list[Finding]:
    """
    Apply a pure source validator to the owned Python inventory.

    Inventory, file access and Python parsing failures propagate to the selected check.

    Args:
        validator (Callable[[str, str], list[Finding]]): Text and diagnostic-path validator.
        initializers_only (bool): Restrict export policy to runtime package initializers.

    Returns:
        list[Finding]: Findings from all matching maintained sources.

    """
    findings: list[Finding] = []
    for name in python_paths():
        if initializers_only and (not name.startswith("pkg/") or Path(name).name != "__init__.py"):
            continue
        findings.extend(validator((_ROOT / name).read_text(encoding="utf-8"), name))
    return findings


def run_quality_check(name: str, environment: dict[str, str], *, write: bool = False) -> int:
    """
    Dispatch one hook through the same implementation used by the quality suite.

    Source parsing and file or executable access failures propagate to the CLI boundary.

    Args:
        name (str): Supported hook identifier.
        environment (dict[str, str]): Explicit child environment; never mutated.
        write (bool): Permit README regeneration for its dedicated commit hook.

    Returns:
        int: Zero on success, one for source findings, or the child tool's exit status.

    Raises:
        ValueError: If the hook name or maintained input is invalid.
    """
    validators: dict[str, Callable[[], list[Finding]]] = {
        "docstring-layout": lambda: python_findings(docstring_findings),
        "public-exports": lambda: python_findings(export_findings, initializers_only=True),
        "schema-artifacts": lambda: schema_findings(_ROOT),
        # Event coverage has already been validated before any selected check dispatches.
        "event-routes": lambda: [],
    }
    if name in validators:
        findings = validators[name]()
        for finding in findings:
            logging.error("%s:%d: %s", finding.path, finding.line, finding.message)
        return int(bool(findings))

    python = sys.executable
    tools = Path(python).parent
    markdown = markdown_paths()
    sources = python_paths()
    readmes = [path for path in markdown if Path(path).name.casefold() == "readme.md"]
    if name in {"pydocstyle", "pydoclint", "ruff-check", "ruff-format", "mypy"} and not sources:
        raise ValueError("No maintained Python inputs")
    if name in {"documentation-contents", "markdown-format"} and not (readmes if name == "documentation-contents" else markdown):
        logging.info("No maintained Markdown inputs for %s", name)
        return 0
    npm = ["npm", "--prefix", "scripts/documentation", "run"]
    commands = {
        "pydocstyle": [python, "-m", "pydocstyle", r"--match=.*\.py", *sources],
        "pydoclint": [str(tools / "pydoclint"), *sources],
        "ruff-check": [python, "-m", "ruff", "check", *sources],
        "ruff-format": [python, "-m", "ruff", "format", "--check", *sources],
        "mypy": [python, "-m", "mypy", *sources],
        "documentation-contents": [python, "-m", "mdformat", *([] if write else ["--check"]), *readmes],
        "markdown-format": [python, "-m", "mdformat", "--check", *markdown],
        "documentation-syntax": [*npm, "check"],
        "mermaid-check": [*npm, "mermaid"],
        "markdown-structure": [*npm, "markdown:lint"],
        "documentation-prose": [*npm, "prose:check"],
        "javascript": [*npm, "lint"],
        "documentation-contracts": [*npm, "test"],
        "actionlint": [str(tools / "actionlint")],
        "ci-dependency-contracts": [python, "-m", "pytest", "--no-cov", "-q", "tests/test_ci.py", "tests/test_validation.py"],
    }
    if name not in commands:
        raise ValueError("Unknown quality check")
    logging.debug("Running %s with %d arguments", name, len(commands[name]) - 1)
    return subprocess.run(commands[name], cwd=_ROOT, env=environment, check=False).returncode


def main() -> int:
    """
    Select validation work and provide explicit synthetic GitHub event context.

    Returns:
        int: Zero on success or the first failed check's status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--suite", choices=("quality", "test", "gpu", "build", "all"))
    selection.add_argument("--check", choices=_QUALITY_CHECKS, action="append", help="run only this named hook; repeat to combine checks")
    parser.add_argument("--write", action="store_true", help="update README contents; valid only with --check documentation-contents")
    parser.add_argument("--event", choices=_EVENTS, default="pull_request")
    parser.add_argument("--debug", action="store_true", help="emit diagnostic audit logs to stderr")
    arguments = parser.parse_args()
    if arguments.write and arguments.check != ["documentation-contents"]:
        parser.error("--write requires only --check documentation-contents")
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    environment = dict(env)
    environment["GITHUB_EVENT_NAME"] = arguments.event
    environment["GITHUB_EVENT_PATH"] = str(_ROOT / f"tests/fixtures/events/{arguments.event}.json")
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")
    suite = arguments.suite or ("quality" if arguments.check else "all")
    logging.info("Starting %s checks with synthetic %s context", suite, arguments.event)
    try:
        validate_event_routes()
    except (OSError, ValueError) as error:
        logging.error("Validation setup failed: %s", error)
        return 2

    if suite in {"quality", "all"}:
        for name in arguments.check or _QUALITY_CHECKS:
            logging.info("Starting %s", name)
            try:
                status = run_quality_check(name, environment, write=arguments.write)
            except (OSError, ValueError, SyntaxError) as error:
                logging.error("%s setup failed (%s)", name, type(error).__name__)
                return 2
            if status:
                logging.error("%s failed with status %d", name, status)
                return status
            logging.info("Completed %s", name)

    commands: list[list[str]] = []
    if suite in {"test", "all"}:
        commands.append([sys.executable, "-m", "pytest"])
    if suite == "gpu":
        if environment.get("BOUNCEMARKET_TEST_DEVICE") not in {"mps", "cuda"}:
            logging.error("GPU acceptance requires explicit BOUNCEMARKET_TEST_DEVICE=mps or cuda; fallback is forbidden")
            return 2
        environment["GITHUB_EVENT_PATH"] = str(_ROOT / "tests/fixtures/events/gpu/approved.json")
        commands.append([sys.executable, "-m", "pytest", "tests/test_accelerators.py", "--no-cov", "--junitxml=build/gpu-tests.xml"])
    if suite in {"build", "all"}:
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
    logging.info("Completed %s checks", suite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
