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
    specification = importlib.util.find_spec("bouncemarket")
    if specification is None or specification.origin is None or not Path(specification.origin).resolve().is_relative_to(target):
        raise ValueError("Package smoke check resolved outside its isolated install target")
    if importlib.metadata.version("bouncemarket-research") != arguments.version:
        raise ValueError("Installed package version differs from the selected artifact")
    logging.info("Verified installed package ownership and version; starting bounded CPU smoke study")
    from bouncemarket.learning.artifacts import load_model

    model, training_ids = load_model()
    if not training_ids or any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise ValueError("Installed portable default model lacks its training provenance or CPU ownership")
    logging.info("Verified the installed portable default model and its CPU weights")
    from bouncemarket.cli.app import main as application

    return application(["study", "--train-samples", "32", "--test-samples", "32", "--epochs", "1", "--threads", "1"])


if __name__ == "__main__":
    raise SystemExit(main())
