"""
Verify opt-in GPU execution, platform-specific locked dependencies and synthetic event boundaries.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml
from bouncemarket import env
from packaging.markers import Marker, default_environment

from scripts import check
from scripts.package_smoke import verify_runtime_dependencies


def test_artifact_smoke_rejects_the_observed_missing_default_torch_dependency() -> None:
    """
    Catch the actual wheel-metadata omission that an exclusive-extra lockfile alone did not reveal.

    Returns:
        None: CUDA-only and platform-only requirements fail, while the generic mandatory runtime supports both wheel variants.
    """
    optional = 'torch==2.15.0+cu132; sys_platform == "linux" and extra == "cuda"'
    for requirements in ([], [optional], [optional, 'torch==2.15.0; sys_platform != "linux"']):
        with pytest.raises(ValueError, match="unconditional"):
            verify_runtime_dependencies(requirements)
    verify_runtime_dependencies(["torch==2.15.0", optional])


@pytest.mark.parametrize(
    ("system", "machine", "extra", "expected"),
    (
        ("darwin", "arm64", "", "2.15.0"),
        ("linux", "x86_64", "", "2.15.0+cpu"),
        ("linux", "x86_64", "cuda", "2.15.0+cu132"),
        ("linux", "aarch64", "", "2.15.0+cpu"),
        ("linux", "aarch64", "cuda", "2.15.0+cpu"),
    ),
)
def test_locked_backend_selection_is_exclusive(system: str, machine: str, extra: str, expected: str) -> None:
    """
    Prevent an optional CUDA extra from removing CPU support or installing conflicting torch variants.

    Args:
        system (str): Synthetic target operating system.
        machine (str): Synthetic target architecture.
        extra (str): Selected package extra, or empty for the default environment.
        expected (str): Exactly one compatible locked PyTorch version.

    Returns:
        None: Linux CPU, Linux Nvidia x64 and macOS Metal retain mutually exclusive supported dependency paths.
    """
    root = Path(__file__).resolve().parents[1]
    lock = tomllib.loads((root / "poetry.lock").read_text())
    target = {key: str(value) for key, value in default_environment().items()}
    target.update(sys_platform=system, platform_system="Linux" if system == "linux" else "Darwin", platform_machine=machine, extra=extra)
    matches = [item for item in lock["package"] if item["name"] == "torch" and Marker(item["markers"]).evaluate(target)]
    assert [item["version"] for item in matches] == [expected]
    if "+cpu" in expected:
        assert matches[0]["source"]["reference"] == "pytorch-cpu"
    if "+cu132" in expected:
        assert matches[0]["source"]["url"] == "https://download.pytorch.org/whl/cu132"


@pytest.mark.parametrize(
    ("system", "machine", "extra"),
    (("linux", "x86_64", "cuda"), ("linux", "x86_64", ""), ("linux", "aarch64", "cuda"), ("darwin", "arm64", "")),
)
def test_cuda_native_libraries_match_one_toolkit_generation(system: str, machine: str, extra: str) -> None:
    """
    Reject overlapping native library versions admitted by toolkit extras and unbounded cuDNN dependencies.

    Args:
        system (str): Synthetic operating-system target.
        machine (str): Synthetic target architecture.
        extra (str): Explicit CUDA installation or default CPU/Metal environment.

    Returns:
        None: Linux x64 CUDA selects exactly one toolkit-compatible cuBLAS/NVRTC pair; other environments select neither.
    """
    root = Path(__file__).resolve().parents[1]
    lock = tomllib.loads((root / "poetry.lock").read_text())
    target = {key: str(value) for key, value in default_environment().items()}
    target.update(sys_platform=system, platform_system="Linux" if system == "linux" else "Darwin", platform_machine=machine, extra=extra)
    enabled = system == "linux" and machine == "x86_64" and extra == "cuda"
    for name, version in (("nvidia-cublas", "13.4.1.3"), ("nvidia-cuda-nvrtc", "13.2.86")):
        matches = [item["version"] for item in lock["package"] if item["name"] == name and Marker(item["markers"]).evaluate(target)]
        assert matches == ([version] if enabled else [])


def test_gpu_workflow_requires_manual_cost_approval_and_real_hardware() -> None:
    """
    Keep paid GPU work separate from routine PR CI while preserving immutable source and required CUDA acceptance.

    Returns:
        None: Only an explicit cost-approved dispatch selects a runner and all workload code comes from that source.
    """
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/gpu.yml").read_text())
    assert set(workflow["on"]) == {"workflow_dispatch"}
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert inputs["cost_approved"]["default"] is False
    assert inputs["runner_label"]["required"] is True and "default" not in inputs["runner_label"]
    job = workflow["jobs"]["validate"]
    assert job["if"] == "${{ inputs.cost_approved }}"
    assert job["with"]["source_revision"] == "${{ github.sha }}"
    stage = yaml.safe_load((root / ".github/workflows/stage-gpu.yml").read_text())
    execution = stage["jobs"]["gpu"]
    assert execution["runs-on"] == "${{ inputs.runner_label }}" and execution["timeout-minutes"] == 15
    assert execution["env"]["BOUNCEMARKET_TEST_DEVICE"] == "cuda"
    steps = execution["steps"]
    assert steps[0]["with"]["ref"] == "${{ inputs.source_revision }}"
    assert next(step for step in steps if step.get("uses") == "./.github/actions/setup")["with"]["extras"] == "cuda"
    assert any("scripts/check.py --suite gpu --event workflow_dispatch" in step.get("run", "") for step in steps)
    for scenario, approved in (("approved", "true"), ("withheld", "false")):
        fixture = json.loads((root / f"tests/fixtures/events/gpu/{scenario}.json").read_text())
        assert fixture["inputs"]["cost_approved"] == approved
        assert fixture["repository"]["full_name"] == "example/research"


def test_gpu_check_refuses_fallback_and_replays_the_approved_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify actual maintained-runner command construction without pretending mocked execution used a GPU.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scoped process arguments, device selection and child-process recorder.

    Returns:
        None: Missing GPU selection stops before execution and the required route uses the GPU-specific synthetic event.
    """
    monkeypatch.setattr(sys, "argv", ["check.py", "--suite", "gpu", "--event", "workflow_dispatch"])
    monkeypatch.delenv("BOUNCEMARKET_TEST_DEVICE", raising=False)
    monkeypatch.delitem(env, "BOUNCEMARKET_TEST_DEVICE", raising=False)
    assert check.main() == 2
    calls: list[list[str]] = []

    def execute(command: list[str], *, cwd: Path, env: dict[str, str], check: bool) -> subprocess.CompletedProcess[str]:
        """
        Record the exact isolated GPU test route without launching it on an ordinary CPU CI worker.

        Args:
            command (list[str]): Actual child command generated by the maintained runner.
            cwd (Path): Owning source checkout.
            env (dict[str, str]): Explicit synthetic event and hardware-selection inputs.
            check (bool): Caller handles the process return code.

        Returns:
            subprocess.CompletedProcess[str]: Synthetic successful child execution, not hardware evidence.
        """
        assert cwd.is_dir() and check is False
        assert env["GITHUB_EVENT_NAME"] == "workflow_dispatch"
        assert Path(env["GITHUB_EVENT_PATH"]).name == "approved.json"
        assert env["BOUNCEMARKET_TEST_DEVICE"] == "cuda"
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setitem(env, "BOUNCEMARKET_TEST_DEVICE", "cuda")
    monkeypatch.setattr(check, "validate_event_routes", lambda: None)
    monkeypatch.setattr(subprocess, "run", execute)
    assert check.main() == 0
    assert len(calls) == 1 and "tests/test_accelerators.py" in calls[0] and "--no-cov" in calls[0]
