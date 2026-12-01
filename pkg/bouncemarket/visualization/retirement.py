"""
Retire unsupported legacy physics studies while preserving measured drops and neural results.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path

import cattrs

from bouncemarket.physics.calibration.records import upstream_defaults

__all__ = ["retire_legacy_physics"]

_RETIRED_STUDIES = {
    "first-contact": "data/contact-study.json",
    "first-contact-restarted": "data/contact-study.json",
    "launch-constrained": "study.json",
    "synthetic-1000hz": "study.json",
    "physics": "data/physics-fit.json",
    "synthetic": "data/clean-simulation.json",
}

_TEXT = {
    "friction versus unobserved spin": "contact friction is not fitted by collision-free flight calibration",
    "Magnus lift versus unobserved spin": None,
    "Position-only evidence does not uniquely identify spin or friction.": "Contact friction remains an explicit material hypothesis.",
    "hidden forces, spin, material, and solver uncertainty": "hidden forces, material, and solver uncertainty",
    "hidden spin, forces, material and solver uncertainty": "hidden forces, material and solver uncertainty",
    "wind versus constant acceleration": None,
}


def _normalize(value: object) -> object:
    """
    Copy known legacy records without their retired fields or explanatory text.

    Args:
        value (object): Caller-owned decoded study JSON.

    Returns:
        object: A new JSON value retaining all unrelated values and ordering.

    Raises:
        ValueError: If a retired field has an unknown shape or nonzero lift coefficient.
    """
    if isinstance(value, str):
        text_result = value
        for before, after in _TEXT.items():
            if after is not None:
                text_result = text_result.replace(before, after)
        return text_result
    if isinstance(value, list):
        return [_normalize(item) for item in value if not isinstance(item, str) or item not in _TEXT or _TEXT[item] is not None]
    if not isinstance(value, dict):
        return value
    parameters = value.get("parameters")
    if (
        {"flight_windows", "design_rank", "acceleration_rmse"} <= value.keys()
        and isinstance(parameters, dict)
        and "linear_drag" in parameters
    ):
        return cattrs.unstructure(upstream_defaults())
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError("Study records require string keys")
        if key == "magnus":
            if not {"gravity", "linear_drag", "pin_restitution"} <= value.keys() or item != 0:
                raise ValueError("Preserve unknown or nonzero legacy lift parameters for explicit review")
        elif key == "maximum_simulated_spin":
            if not {"pin_restitution", "friction", "fit_rmse_pixels"} <= value.keys():
                raise ValueError("An angular material diagnostic requires its original trial record")
        elif key == "observed_spin":
            if item is not None or "frame" not in value:
                raise ValueError("Preserve unexpected observed rotation evidence")
        elif key == "spin":
            if not isinstance(item, dict) or item.get("measured") is not False or not {"round_id", "artifacts"} <= value.keys():
                raise ValueError("Preserve unknown rotation records for explicit review")
        elif key == "artifacts":
            if not isinstance(item, dict):
                raise ValueError("Study artifacts require explicit path/digest mappings")
            result[key] = {name: digest for name, digest in item.items() if not str(name).endswith("candidate-spin.csv")}
        else:
            result[key] = _normalize(item)
    return result


def retire_legacy_physics(root: Path) -> dict[str, object]:
    """
    Retire obsolete study families and migrate motion reports to explicitly unfitted upstream defaults.

    Filesystem failures propagate with exact originals retained in recovery storage.

    Args:
        root (Path): Existing study boundary containing legacy reports and their owned CSVs.

    Returns:
        dict[str, object]: Changed report, removed file and CSV counts, retired studies and exact recovery location.

    Raises:
        ValueError: If a reference escapes its boundary, evidence changed, or a CSV lacks one verified owner.
    """
    logging.info("Planning retirement of unsupported legacy physics")
    boundary = root.resolve(strict=True)
    originals: dict[Path, bytes] = {}
    updated: dict[Path, bytes] = {}
    owned: set[Path] = set()
    retired: set[Path] = set()
    studies: list[str] = []
    for name, marker in _RETIRED_STUDIES.items():
        directory = root / name
        if not directory.exists():
            continue
        binding = directory / marker
        if directory.is_symlink() or not binding.is_file() or b'"linear_drag"' not in binding.read_bytes():
            raise ValueError("An obsolete study family requires its original extra-force model binding")
        for candidate in directory.rglob("*"):
            if candidate.is_symlink() or not candidate.resolve().is_relative_to(boundary):
                raise ValueError("Retired studies must contain owned regular files and directories")
            if candidate.is_file():
                retired.add(candidate.resolve())
                originals[candidate.resolve()] = candidate.read_bytes()
        studies.append(name)
    for path in sorted(root.rglob("*.json")):
        if path.is_symlink() or not path.resolve().is_relative_to(boundary):
            raise ValueError("Study retirement requires owned regular reports")
        original = path.read_bytes()
        if not any(
            token in original
            for token in (b'"spin"', b'"magnus"', b'"observed_spin"', b'"linear_drag"', b"maximum_simulated_spin", b"hidden spin")
        ):
            continue
        payload: object = json.loads(original)
        if not isinstance(payload, dict):
            raise ValueError("Legacy study reports must be objects")
        references = payload.get("artifacts", {})
        if not isinstance(references, dict):
            raise ValueError("Legacy artifacts require explicit path/digest mappings")

        # A filename alone never authorizes deletion: require one matching owner and exact bytes.
        for reference, digest in references.items():
            if not isinstance(reference, str) or not reference.endswith("candidate-spin.csv"):
                continue
            csv = path.parent / reference
            if csv.is_symlink() or not csv.resolve().is_relative_to(boundary) or not csv.is_file():
                raise ValueError("A retired CSV must stay within its owning study boundary")
            csv = csv.resolve()
            contents = csv.read_bytes()
            if csv in owned or hashlib.sha256(contents).hexdigest() != digest:
                raise ValueError("A retired CSV requires one unchanged receipt owner")
            owned.add(csv)
            originals[csv] = contents
        if path.resolve() in retired:
            continue
        normalized = _normalize(payload)
        if normalized != payload:
            if isinstance(normalized, dict) and "calibration" in payload:
                normalized["physics_migration"] = {
                    "previous_report_sha256": hashlib.sha256(original).hexdigest(),
                    "contract": "Fixed upstream gravity, shared bounce and pin-direction nudge; no fitting occurred",
                }
            originals[path.resolve()] = original
            updated[path.resolve()] = (json.dumps(normalized, indent=2, allow_nan=False) + "\n").encode()
    csvs = tuple(root.rglob("*candidate-spin.csv"))
    if any(path.is_symlink() for path in csvs) or {path.resolve() for path in csvs} != owned:
        raise ValueError("Preserve unowned rotation CSVs before retirement")
    if not originals:
        logging.info("No unsupported legacy physics remains")
        return {"reports": 0, "removed_csvs": 0, "removed_files": 0, "retired_studies": [], "recovery": None}

    # Prepare every backup and replacement before modifying the selected study tree.
    identity = hashlib.sha256()
    for path, contents in sorted(originals.items()):
        identity.update(str(path.relative_to(boundary)).encode())
        identity.update(hashlib.sha256(contents).digest())
    recovery = Path.cwd() / ".cache/studies" / ("legacy-physics-" + identity.hexdigest()[:16])
    recovery.mkdir(parents=True, exist_ok=True, mode=0o700)
    prepared: dict[Path, Path] = {}
    try:
        for path, contents in originals.items():
            backup = recovery / path.relative_to(boundary)
            backup.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if backup.exists():
                if backup.is_symlink() or backup.read_bytes() != contents:
                    raise ValueError("Recovery bytes changed; preserve the existing recovery directory")
            else:
                with backup.open("xb") as stream:
                    os.chmod(backup, 0o600)
                    stream.write(contents)
            if backup.read_bytes() != contents:
                raise ValueError("Recovery bytes did not match their source")
            if path in updated:
                descriptor, name = tempfile.mkstemp(prefix=".retirement-", dir=path.parent)
                staged = Path(name)
                prepared[path] = staged
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(updated[path])
                os.chmod(staged, path.stat().st_mode & 0o777)
        if any(path.is_symlink() or path.read_bytes() != contents for path, contents in originals.items()):
            raise ValueError("Study evidence changed during retirement preparation")
        for path, staged in prepared.items():
            os.replace(staged, path)
        for path in owned | retired:
            path.unlink()
        for name in studies:
            for directory in sorted((root / name).rglob("*"), reverse=True):
                if directory.is_dir():
                    directory.rmdir()
            (root / name).rmdir()
    finally:
        for staged in prepared.values():
            staged.unlink(missing_ok=True)
    logging.info("Retired %d studies and %d CSVs; migrated %d reports with exact recovery copies", len(studies), len(owned), len(updated))
    return {
        "reports": len(updated),
        "removed_csvs": len(owned),
        "removed_files": len(owned | retired),
        "retired_studies": studies,
        "recovery": str(recovery),
    }
