"""
Resolve explicit tensor placement without changing portable physics arithmetic.
"""

from __future__ import annotations

import logging

import torch

from bouncemarket import env

__all__ = ["resolve_device", "selected_device", "contact_dtype", "synchronize", "execution_metadata"]

_LOGGER = logging.getLogger(__name__)


def resolve_device(requested: str) -> torch.device:
    """
    Validate a requested backend, refusing silent fallback for explicit accelerators.

    Args:
        requested (str): cpu, mps, cuda, or auto, which prefers CUDA then Metal then CPU.

    Returns:
        torch.device: Available execution device; CUDA uses its current device.

    Raises:
        ValueError: If the name is unsupported, an explicit GPU is unavailable, or Metal CPU fallback is enabled.
    """
    if requested not in {"cpu", "mps", "cuda", "auto"}:
        raise ValueError("Choose cpu, mps, cuda or auto for neural execution")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable: install the CUDA extra and check the Nvidia driver and runner GPU")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Metal requested but unavailable: use an MPS-enabled PyTorch and a GPU-accessible macOS session")
    if requested == "mps" and env.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise ValueError("Metal execution requires CPU fallback disabled; unset PYTORCH_ENABLE_MPS_FALLBACK or set it to 0")
    return torch.device(requested)


def selected_device() -> torch.device:
    """
    Resolve the process snapshot's neural backend at the tensor orchestration boundary.

    Invalid or unavailable selections propagate ValueError from resolve_device.

    Returns:
        torch.device: Explicit CLI override, then BOUNCEMARKET_DEVICE, defaulting to CPU.

    """
    device = resolve_device(env.get("BOUNCEMARKET_DEVICE", "cpu"))
    _LOGGER.debug("Selected neural execution backend: %s", device.type)
    return device


def contact_dtype(device: torch.device) -> torch.dtype:
    """
    Preserve contact fitting precision except where Metal requires explicit float32.

    Args:
        device (torch.device): Validated tensor execution device.

    Returns:
        torch.dtype: Float32 for Metal, float64 for CPU and CUDA contact fitting.
    """
    return torch.float32 if device.type == "mps" else torch.float64


def execution_metadata() -> dict[str, str]:
    """
    Describe actual neural placement and precision separately from native physics.

    An unavailable selection propagates ValueError from selected_device.

    Returns:
        dict[str, str]: Resolved device, classifier/contact dtypes and physical solver placement.

    """
    device = selected_device()
    return {
        "device": device.type,
        "classifier_dtype": "torch.float32",
        "contact_fit_dtype": str(contact_dtype(device)),
        "physics_device": "cpu",
        "physics_dtype": "python-float64-and-outward-intervals",
    }


def synchronize(device: torch.device) -> None:
    """
    Wait for completed accelerator work before measuring elapsed wall time.

    Args:
        device (torch.device): Validated execution backend.

    Returns:
        None: Completes queued GPU kernels; CPU work is already synchronous.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
