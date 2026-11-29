"""
Exercise both Docker targets, mounted CLI outputs and observed signal cancellation without game credentials or orders.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

_LOGGER = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[2]


def run(arguments: list[str], *, timeout: float = 120) -> str:
    """
    Run one bounded synthetic image check while retaining useful failure diagnostics.

    Nonzero exits and timeouts propagate their subprocess errors to the caller.

    Args:
        arguments (list[str]): Explicit non-sensitive executable and argument vector.
        timeout (float): Maximum wall time in seconds.

    Returns:
        str: Captured machine-readable stdout.

    """
    _LOGGER.debug("Starting %s operation with %d arguments", arguments[0], len(arguments) - 1)
    result = subprocess.run(arguments, capture_output=True, text=True, check=False, timeout=timeout)
    if result.returncode:
        _LOGGER.error("Container operation failed: %s", result.stderr[-3000:])
        result.check_returncode()
    return result.stdout


def image_checks(production: str, development: str, output: Path, architecture: str) -> None:
    """
    Verify image isolation and run the same persisted simulation/train/evaluation flow users execute.

    Args:
        production (str): Locally loaded production image reference.
        development (str): Locally loaded development image reference.
        output (Path): Caller-owned empty directory for persistent CLI results.
        architecture (str): Expected native amd64 or arm64 image configuration.

    Returns:
        None: Checks both images and writes only synthetic outputs under the supplied directory.
    """
    secure = ["docker", "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m"]
    secure += ["--cap-drop", "ALL", "--security-opt", "no-new-privileges:true"]
    probe = f"type=bind,src={_ROOT / 'scripts/containers/probe.py'},dst=/probe.py,readonly"
    for image, extra in ((production, []), (development, ["--development"])):
        _LOGGER.info("Checking image contract for %s", image)
        assert run(["docker", "image", "inspect", "--format", "{{.Architecture}}", image]).strip() == architecture
        run([*secure, "--mount", probe, "--entrypoint", "/usr/bin/tini", image, "-g", "--", "python", "/probe.py", *extra])
        run([*secure, image, "--help"])
        automation_logging_check([*secure, image])
    command = [*secure, "--user", f"{os.getuid()}:{os.getgid()}", "--mount", f"type=bind,src={output},dst=/work", production]
    study = json.loads(run([*command, "study", "--train-samples", "32", "--test-samples", "32", "--epochs", "1", "--threads", "1"]))
    assert study["device"] == "cpu"
    _LOGGER.info("Checking persisted simulation, training, evaluation and plotting")
    run([*command, "simulate", "--engine", "server", "--rounds", "4", "--output", "rounds"])
    run([*command, "train", "--dataset", "rounds", "--output", "model.json", "--epochs", "1"])
    run([*command, "evaluate", "--dataset", "rounds", "--model", "model.json"])
    selected = sorted((output / "rounds").glob("round-*.json"))[0].relative_to(output)
    run([*command, "analyze", "--input", str(selected), "--output", "plots"])
    assert (output / "model.json").is_file() and list((output / "plots").glob("*.png"))


def automation_logging_check(command: list[str]) -> None:
    """
    Verify non-TTY automation progress and failure streams without a model, credentials or network access.

    Args:
        command (list[str]): Isolated container invocation ending with the selected image.

    Returns:
        None: Requires INFO stdout and separate stderr diagnostics before any game action can begin.
    """
    _LOGGER.info("Checking non-TTY auto-bet stdout and stderr routing")
    help_text = run([*command, "auto-bet", "--help"])
    for flag in (
        "--dry-run",
        "--plots",
        "--plot-interval",
        "--max-shares",
        "--shares-per-round",
        "--bet-interval",
        "--max-share-price",
        "--min-win-probability",
        "--min-edge",
    ):
        assert flag in help_text
    result = subprocess.run(
        [
            *command,
            "--debug",
            "auto-bet",
            "--dry-run",
            "--base-url",
            "https://example.test",
            "--model",
            "/validation-missing-model.json",
            "--max-shares",
            "2",
            "--max-points",
            "10000",
            "--shares-per-round",
            "3",
            "--bet-interval",
            "1",
            "--max-share-price",
            "0.6",
            "--min-win-probability",
            "0.8",
            "--output",
            "/tmp/unused-automation-output",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2, result.stderr
    assert "INFO Starting auto-bet command" in result.stdout
    # Artifact admission rejects the missing model before credentials are resolved; this is a validation error, not file I/O.
    assert "Portable forecast artifacts" in result.stderr and "ERROR" in result.stderr, result.stderr[-1000:]
    assert "Starting auto-bet command" not in result.stderr, result.stderr[-1000:]


def cancellation_check(image: str) -> None:
    """
    Observe a running study before sending SIGTERM and require cooperative exit within the documented budget.

    Args:
        image (str): Locally loaded production image.

    Returns:
        None: Requires exit 130 rather than SIGKILL and removes only the container created by this check.

    Raises:
        ValueError: If the child never announces readiness or exits without cooperative cancellation.
    """
    name = f"bouncemarket-cancel-{os.getpid()}-{time.monotonic_ns()}"
    _LOGGER.info("Checking SIGTERM after the CPU workload announces startup")
    try:
        run(
            [
                "docker",
                "run",
                "--detach",
                "--name",
                name,
                "--network",
                "none",
                image,
                "study",
                "--train-samples",
                "100000",
                "--test-samples",
                "32",
                "--epochs",
                "1000",
                "--threads",
                "1",
            ]
        )
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            logs = subprocess.run(["docker", "logs", name], capture_output=True, text=True, check=True, timeout=10)
            if "Starting CPU study" in logs.stderr:
                break
            time.sleep(0.1)
        else:
            raise ValueError("Container workload did not announce CPU readiness")
        run(["docker", "kill", "--signal", "TERM", name])
        if run(["docker", "wait", name], timeout=15).strip() != "130":
            raise ValueError("Container did not complete cooperative cancellation with exit 130")
    finally:
        subprocess.run(["docker", "rm", "--force", name], capture_output=True, check=False, timeout=15)
    _LOGGER.info("Verified cooperative cancellation and owned-container cleanup")


def main() -> int:
    """
    Run the documented Docker checks against explicit existing local images.

    Returns:
        int: Zero after both targets and the local CLI lifecycle pass.

    Raises:
        ValueError: If an image source label differs from the source selected for acceptance.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production-image", default="bouncemarket:production")
    parser.add_argument("--development-image", default="bouncemarket:development")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--source-revision", default="local")
    parser.add_argument("--architecture", choices=("amd64", "arm64"))
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    _LOGGER.info("Starting Docker CLI acceptance checks")
    architecture = arguments.architecture or {"x86_64": "amd64", "arm64": "arm64", "aarch64": "arm64"}[platform.machine()]
    if arguments.source_revision != "local":
        for image in (arguments.production_image, arguments.development_image):
            label = run(["docker", "image", "inspect", "--format", '{{index .Config.Labels "org.opencontainers.image.revision"}}', image])
            if label.strip() != arguments.source_revision:
                raise ValueError("Image source label differs from the source selected for acceptance")
    with tempfile.TemporaryDirectory(prefix="bouncemarket-container-") as temporary:
        image_checks(arguments.production_image, arguments.development_image, Path(temporary), architecture)
    cancellation_check(arguments.production_image)
    if arguments.receipt is not None:
        arguments.receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt = {
            "source_revision": arguments.source_revision,
            "architecture": architecture,
            "production_id": run(["docker", "image", "inspect", "--format", "{{.Id}}", arguments.production_image]).strip(),
            "development_id": run(["docker", "image", "inspect", "--format", "{{.Id}}", arguments.development_image]).strip(),
        }
        arguments.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"production": "passed", "development": "passed", "signal_cancellation": "passed", "game_orders": 0}))
    _LOGGER.info("Completed Docker CLI acceptance checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
