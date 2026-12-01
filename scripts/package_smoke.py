"""
Verify an installed artifact owns the imported package before running its bounded CPU workflow.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import logging
import sys
from pathlib import Path

from packaging.requirements import Requirement


def verify_runtime_dependencies(requirements: list[str]) -> None:
    """
    Require portable PyTorch independently of optional CUDA or platform markers.

    Args:
        requirements (list[str]): Actual installed distribution Requires-Dist metadata.

    Returns:
        None: Accepts an unconditional PyTorch dependency compatible with CPU and CUDA local-version wheels.

    Raises:
        ValueError: If metadata is malformed or PyTorch is available only through conditional requirements.
    """
    parsed = tuple(Requirement(value) for value in requirements)
    if not any(item.name.lower() == "torch" and item.marker is None for item in parsed):
        raise ValueError("Portable distribution metadata must retain an unconditional PyTorch dependency")


def main() -> int:
    """
    Check the isolated package target, distribution version and real CPU entrypoint.

    Returns:
        int: CLI study status after source and version ownership checks pass.

    Raises:
        ValueError: If the package resolves outside the install target or has the wrong version.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    target = arguments.target.resolve()
    sys.path.insert(0, str(target))
    # Both maintained packages expose typed contracts; source-checkout imports cannot establish wheel ownership.
    for package in ("bouncemarket", "bouncemarket_collector"):
        specification = importlib.util.find_spec(package)
        if (
            specification is None
            or specification.origin is None
            or not Path(specification.origin).resolve().is_relative_to(target)
            or not Path(specification.origin).with_name("py.typed").is_file()
        ):
            raise ValueError("Installed package ownership or its required typing marker is unavailable")
    if importlib.metadata.version("bouncemarket-research") != arguments.version:
        raise ValueError("Installed package version differs from the selected artifact")
    verify_runtime_dependencies(importlib.metadata.requires("bouncemarket-research") or [])
    logging.info("Verified installed package ownership and version; starting bounded CPU smoke study")
    from bouncemarket.learning.artifacts import load_model

    model, training_ids = load_model(device="cpu")
    if not training_ids or any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise ValueError("Installed portable default model lacks its training provenance or CPU ownership")
    logging.info("Verified the installed portable default model and its CPU weights")
    from bouncemarket.cli.app import main as application

    return application(["--device", "cpu", "study", "--train-samples", "32", "--test-samples", "32", "--epochs", "1", "--threads", "1"])


if __name__ == "__main__":
    raise SystemExit(main())
