"""
Verify image ownership, CPU resources, Tini and the separation of runtime and development dependencies.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import shutil
from pathlib import Path


def main() -> int:
    """
    Exercise the installed image contract from a caller-mounted read-only probe.

    Returns:
        int: Zero after the selected image satisfies its runtime and dependency contract.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    logging.info("Starting non-root container contract probe")
    assert os.getuid() != 0
    assert Path("/proc/1/comm").read_text().strip() == "tini"
    for name in ("pytest", "ruff", "mypy", "poetry"):
        present = importlib.util.find_spec(name) is not None
        if name == "poetry" and arguments.development:
            present = shutil.which(name) is not None
        assert present == arguments.development, name
    assert (shutil.which("git") is not None) == arguments.development
    assert not Path("/workspace/.git").exists() and not Path("/workspace/.config").exists()
    assert not Path("/workspace/captures").exists() and not Path("/workspace/studies").exists()

    import torch
    from bouncemarket.game.layout import canonical_board
    from bouncemarket.learning.artifacts import load_model

    model, identities = load_model()
    assert identities and all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert torch.version.cuda is None
    assert len(canonical_board().pins) == 90
    package = importlib.util.find_spec("bouncemarket")
    assert package is not None and package.origin is not None
    assert ("/workspace/pkg/" in package.origin) == arguments.development
    logging.info("Verified Tini, non-root execution, CPU weights, canonical geometry and dependency ownership")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
