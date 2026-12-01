"""
Keep CLI startup, scientific ownership, and moved source receipts independently checkable.
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest
from bouncemarket.visualization.provenance import source_digests
from packaging.specifiers import SpecifierSet

from scripts.check import python_paths


@pytest.mark.parametrize(
    ("version", "supported"),
    (
        ("3.13.99", False),
        ("3.14.0", True),
        ("3.14.99", True),
        ("3.15.0", True),
        ("3.15.1", True),
        ("3.15.2", True),
        ("3.15.999", True),
        ("3.16.0", False),
    ),
)
def test_python_support_includes_minor_line_patch_releases(version: str, supported: bool) -> None:
    """
    Keep project and locked Python compatibility open through every supported minor line's patch releases.

    Args:
        version (str): Released-version candidate, including the reported Python 3.15.2 failure.
        supported (bool): Whether the candidate belongs to the supported Python 3.14 or 3.15 lines.

    Returns:
        None: Both packaging declarations admit supported patches and reject the adjacent unsupported minor lines.
    """
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    lock = tomllib.loads((root / "poetry.lock").read_text())

    # The lock has its own Python domain, so widening only the manifest leaves installation behavior inconsistent.
    for requirement in (project["project"]["requires-python"], lock["metadata"]["python-versions"]):
        assert (version in SpecifierSet(requirement)) is supported


def test_every_command_help_stays_lightweight() -> None:
    """
    Exercise root and every registered leaf's help in a fresh interpreter.

    Returns:
        None: Existing command discovery and absence of scientific runtime imports are asserted.
    """
    code = """
import argparse
import contextlib
import io
import json
import sys
from bouncemarket.cli import main
from bouncemarket.cli.parser import build_parser

registry = next(action for action in build_parser()._actions if isinstance(action, argparse._SubParsersAction))
commands = sorted(registry.choices)
help_arguments = [["--help"], *[[name, "--help"] for name in commands]]
help_arguments.extend([["matrix-study", "--output", "unused", leaf, "--help"] for leaf in ("run", "status", "results", "render")])
help_arguments.extend([["necessity-study", "--output", "unused", leaf, "--help"] for leaf in ("run", "status", "results", "render")])
help_arguments.extend([["boundary-study", "--output", "unused", leaf, "--help"] for leaf in ("run", "status", "results", "render")])
help_arguments.extend([["opportunity-study", leaf, "--help"] for leaf in ("run", "status", "results", "priorities", "render")])
help_arguments.extend([["tuner-study", leaf, "--help"] for leaf in ("run", "status", "results", "render", "settings")])
help_arguments.extend(
    ["architecture-study", leaf, "--help"]
    for leaf in ("run", "shapes", "results", "render", "confirm", "confirmation-results", "promote")
)
help_arguments.extend([["architecture-study", "weights", leaf, "--help"] for leaf in ("run", "results", "render")])
help_arguments.extend([
    ["replay-study", leaf, "--help"]
    for leaf in ("run", "verify-engine", "results", "snapshots", "parameters", "status", "render", "promote", "default-plots")
])
help_arguments.extend([["latency-study", leaf, "--help"] for leaf in ("run", "results", "frames", "render")])
help_arguments.extend([
    ["hybrid-study", leaf, "--help"]
    for leaf in ("run", "status", "results", "render", "architectures", "finish", "refine", "refinement-results")
])
for arguments in help_arguments:
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            main(arguments)
        except SystemExit as outcome:
            assert outcome.code == 0
        else:
            raise AssertionError("Help executed a command handler")
scientific = {"torch", "numpy", "scipy", "pymunk", "matplotlib"}
assert not scientific.intersection(sys.modules)
print(json.dumps(commands))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=20)
    assert set(json.loads(result.stdout)) == {
        "study",
        "benchmark-neural",
        "betting-results",
        "board",
        "watch",
        "buy",
        "play",
        "brier-study",
        "capture",
        "import-replay",
        "import-history",
        "history",
        "player-key",
        "analyze",
        "fit",
        "predict",
        "replay",
        "train",
        "evaluate",
        "compare",
        "model-study",
        "feature-study",
        "architecture-study",
        "replay-study",
        "latency-study",
        "matrix-study",
        "necessity-study",
        "minimal-study",
        "hybrid-study",
        "boundary-study",
        "opportunity-study",
        "tuner-study",
        "live-test",
        "simulate",
        "refresh",
        "mesh-study",
        "render-studies",
        "organize-studies",
        "index-studies",
        "staged-study",
        "auto-bet",
        "corner-study",
        "launch-study",
        "contact-study",
        "likelihood-study",
    }


def test_module_entrypoint_uses_the_public_dispatcher() -> None:
    """
    Preserve module execution after replacing cli.py with a package.

    Returns:
        None: The module entrypoint displays the existing command family without executing a handler.
    """
    result = subprocess.run([sys.executable, "-m", "bouncemarket.cli", "--help"], capture_output=True, text=True, check=True, timeout=20)
    assert "Bounce Market Prediction" in result.stdout
    assert "brier-study" in result.stdout
    assert not result.stderr


def test_scientific_layers_do_not_depend_on_cli() -> None:
    """
    Keep argparse namespaces and executable configuration outside scientific code.

    Returns:
        None: Every maintained non-CLI runtime source has no CLI import dependency.
    """
    root = Path(__file__).resolve().parents[1]
    for relative in python_paths():
        path = Path(relative)
        if path.parts[:2] != ("pkg", "bouncemarket") or path.parts[:3] == ("pkg", "bouncemarket", "cli"):
            continue
        tree = ast.parse((root / path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            modules = (
                tuple(f"{node.module or ''}.{alias.name}" for alias in node.names)
                if isinstance(node, ast.ImportFrom)
                else tuple(alias.name for alias in node.names)
                if isinstance(node, ast.Import)
                else ()
            )
            assert all(
                not module.startswith("argparse.")
                and module != "argparse"
                and module != "bouncemarket.cli"
                and not module.startswith("bouncemarket.cli.")
                for module in modules
            ), relative


def test_source_receipts_bind_packaged_files() -> None:
    """
    Verify actual source bytes rather than only the shape of provenance values.

    Returns:
        None: Moved calculation and styling files have exact stable digests; an empty inventory stays empty.
    """
    paths = ("studies/brier/decomposition.py", "visualization/style.py")
    bindings = source_digests(paths)
    assert list(bindings) == list(paths)
    assert bindings == {path: hashlib.sha256(files("bouncemarket").joinpath(path).read_bytes()).hexdigest() for path in paths}
    assert source_digests(()) == {}


@pytest.mark.parametrize(
    "paths",
    [
        ("/outside.py",),
        ("../outside.py",),
        ("C:/outside.py",),
        ("nested\\outside.py",),
        ("assets/palette.json",),
        ("",),
        ("visualization/style.py", "visualization/style.py"),
    ],
)
def test_source_receipts_reject_unsupported_paths(paths: tuple[str, ...]) -> None:
    """
    Refuse traversal, drive-qualified paths, and ambiguous source inventories.

    Args:
        paths (tuple[str, ...]): Unsupported package resource selection.

    Returns:
        None: Invalid selections fail before reading a resource.
    """
    with pytest.raises(ValueError, match="package-relative"):
        source_digests(paths)
