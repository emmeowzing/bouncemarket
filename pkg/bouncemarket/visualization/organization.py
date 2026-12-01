"""
Organize owned study outputs into named studies with sibling plots and nested data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path

from bouncemarket.visualization.catalog import refresh_default_context, study_entry, update_catalog_index
from bouncemarket.visualization.saved import _read, _write

__all__ = ["consolidate_studies", "copy_study_inputs", "organize_studies", "refresh_study_indexes"]

_MAX_REWRITE_BYTES = 32 * 1024**2


def consolidate_studies(root: Path) -> dict[str, str]:
    """
    Consolidate feature variants and shared campaign metadata while preserving exact evidence and local references.

    Args:
        root (Path): Existing study root containing the separately organized campaign outputs.

    Returns:
        dict[str, str]: Original relative evidence paths mapped to their consolidated destinations.

    Raises:
        ValueError: If a guide is authored, a source is unsafe, a destination conflicts, or JSON exceeds the read allowance.
    """
    root = root.resolve()
    mapping: dict[Path, Path] = {}
    guides = []
    logging.info("Consolidating retained feature studies and shared campaign metadata")
    for directory in sorted(root.iterdir()):
        match = re.fullmatch(r"nn-(position|velocity-[0-9]+|acceleration-[0-9]+)", directory.name)
        if not match and directory.name != "run-summary":
            continue
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Consolidated studies must be regular directories")
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise ValueError("Study consolidation does not follow symbolic links")
            if not path.is_file():
                continue
            relative = path.relative_to(directory)
            if relative == Path("README.md"):
                if "<!-- Generated study index. -->" not in path.read_text():
                    raise ValueError("Preserve authored study guides before consolidation")
                guides.append(path)
                continue
            if len(relative.parts) > 2 or (len(relative.parts) == 2 and relative.parts[0] != "data"):
                raise ValueError("Preserve unrecognized nested study evidence before consolidation")
            if match:
                parent = root / "features" / ("data" if relative.parts[0] == "data" else "")
                target = parent / f"{match[1]}-{path.name}"
            else:
                target = root / "live-comparison" / relative
            mapping[path] = target
    if not mapping:
        logging.info("Study consolidation is already current")
        return {}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Study consolidation requires unique destinations")
    reference_names = {path.name for path in mapping}

    def rewrite(value: object, source: Path, destination: Path) -> object:
        """
        Remap exact known local references without interpreting unrelated strings.

        Args:
            value (object): Original decoded JSON content.
            source (Path): Original report location.
            destination (Path): Planned report location.

        Returns:
            object: New content with only references to moved evidence changed.
        """
        if isinstance(value, str):
            if value.rsplit("/", 1)[-1] not in reference_names:
                return value
            target = mapping.get((source.parent / value).resolve())
            return os.path.relpath(target, destination.parent) if target is not None else value
        if isinstance(value, list):
            return [rewrite(item, source, destination) for item in value]
        if isinstance(value, dict):
            return {str(rewrite(key, source, destination)): rewrite(item, source, destination) for key, item in value.items()}
        return value

    # Prepare and validate every write before deleting a source. Unchanged payloads retain their original bytes.
    payloads = {path: path.read_bytes() for path in mapping}
    writes = {mapping[path]: data for path, data in payloads.items()}
    references = re.compile(
        rb'"((?:[^"\\]{0,4096}/)?(?:' + b"|".join(re.escape(name.encode()) for name in sorted(reference_names)) + rb'))"'
    )
    for path in sorted(root.rglob("*.json")):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Study JSON must be a regular file")
        if path.stat().st_size > _MAX_REWRITE_BYTES:
            # Large mesh snapshots contain dense numerical arrays. Scan bounded chunks for exact moved references;
            # preserve unrelated bytes without decoding the entire record or silently leaving a known reference stale.
            overlap = b""
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    scanned = overlap + chunk
                    if any((path.parent / match[1].decode()).resolve() in mapping for match in references.finditer(scanned)):
                        raise ValueError("A referenced study JSON exceeds the 32-MiB rewrite allowance")
                    overlap = scanned[-8192:]
            logging.info("Preserved unrelated large numerical snapshot: %s", path.relative_to(root))
            continue
        original = payloads.get(path, path.read_bytes())
        data = json.loads(original)
        target = mapping.get(path, path)
        updated = rewrite(data, path, target)
        if updated != data:
            payloads[path] = original
            writes[target] = (json.dumps(updated, indent=2, allow_nan=False) + "\n").encode()
    for target in mapping.values():
        if any(path.is_symlink() for path in (target, *target.parents) if path.is_relative_to(root)):
            raise ValueError("Study consolidation destinations must not cross symbolic links")
        if target.exists() and (not target.is_file() or target.read_bytes() != writes[target]):
            raise ValueError(f"Study consolidation has a conflicting destination: {target.relative_to(root)}")

    # Recovery copies preserve local edits as well as committed inputs if a filesystem operation is interrupted.
    identity = hashlib.sha256(
        "\n".join(f"{path}:{hashlib.sha256(data).hexdigest()}" for path, data in payloads.items()).encode()
    ).hexdigest()
    backup = Path.cwd() / ".cache/studies" / identity
    for source, data in payloads.items():
        recovery = backup / source.relative_to(root)
        recovery.parent.mkdir(parents=True, exist_ok=True)
        if not recovery.exists():
            recovery.write_bytes(data)
        elif recovery.read_bytes() != data:
            raise ValueError("Study recovery bytes conflict with the planned source")
    if any(path.read_bytes() != data for path, data in payloads.items()):
        raise ValueError("A study source changed while preparing consolidation")
    for target, data in writes.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    for path in (*mapping, *guides):
        path.unlink()
    parents = {path.parent for path in (*mapping, *guides)}
    parents.update(path.parent for path in tuple(parents) if path.parent != root)
    for directory in sorted(parents, key=lambda path: len(path.parts), reverse=True):
        directory.rmdir()
    logging.info("Consolidated %d evidence files without recalculating measurements", len(mapping))
    return {str(source.relative_to(root)): str(target.relative_to(root)) for source, target in mapping.items()}


def refresh_study_indexes(root: Path, *, preserve_manual: bool = False) -> int:
    """
    Refresh owned study navigation without changing measurements or manually authored guides.

    Args:
        root (Path): Existing study root; its own README is preserved.
        preserve_manual (bool): Skip manually authored child guides during an explicit navigation refresh.

    Returns:
        int: Number of generated immediate-child study indexes.

    Raises:
        ValueError: If an index is symlinked, or contains manually authored content without the explicit preservation mode.
    """
    count = 0
    introduction = "Plots are directly in this study; retained inputs and results are in `data/`."
    marker = "<!-- Generated study index. -->"
    for study in sorted(path for path in root.iterdir() if path.is_dir() and not path.is_symlink()):
        readme = study / "README.md"
        if readme.is_symlink():
            raise ValueError("Study indexes must be regular owned files")
        if readme.exists():
            previous = readme.read_text()
            if marker not in previous and introduction not in previous:
                if preserve_manual:
                    logging.info("Preserved manually authored guide for %s", study.name)
                    continue
                raise ValueError(f"Preserve the manually authored study index: {study.name}")
        figures = sorted(path.name for path in study.iterdir() if path.suffix in {".png", ".gif"} and path.is_file())
        if not figures:
            raise ValueError(f"Every study needs a plot before indexing: {study.name}")
        content = (
            f"# {study_entry(study.name).title}\n\n{study_entry(study.name).question}\n\n{marker}\n\n"
            "<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->\n\n"
            "<!-- mdformat-toc end -->\n\n"
        )
        content += "\n".join(f"- [{name}]({name})" for name in figures)
        content += "\n\n[Data](data/) | [All studies](../README.md)\n" if (study / "data").is_dir() else "\n"
        readme.write_text(content, encoding="utf-8")
        count += 1
    logging.info("Refreshed %d owned study indexes without recalculation", count)
    update_catalog_index(root)
    refresh_default_context(root)
    return count


def copy_study_inputs(root: Path, datasets: tuple[Path, ...], acquisition_date: str) -> None:
    """
    Preserve explicit raw collection files inside their named study's dated data directory.

    Args:
        root (Path): Existing named-study output root.
        datasets (tuple[Path, ...]): Development, historical and live-test collection directories in that order.
        acquisition_date (str): Actual campaign acquisition date in YYYY-MM-DD form.

    Returns:
        None: Copies regular round JSON files without changing their bytes or overwriting different evidence.

    Raises:
        ValueError: If the cohort count, date, source type or destination ownership is invalid.
    """
    from datetime import date

    if len(datasets) != 3 or date.fromisoformat(acquisition_date).isoformat() != acquisition_date:
        raise ValueError("Use three explicit acquisition cohorts and their actual ISO date")
    for study, directory in zip(("development", "historical", "live-comparison"), datasets, strict=True):
        destination = root / study / "data" / acquisition_date
        destination.mkdir(parents=True, exist_ok=True)
        for source in sorted(directory.glob("round-*.json")):
            target = destination / source.name
            if source.is_symlink() or not source.is_file():
                raise ValueError("Collected study inputs must be regular files")
            if target.exists():
                if target.is_symlink() or target.read_bytes() != source.read_bytes():
                    raise ValueError("A collected study input already exists with different bytes")
            else:
                shutil.copy2(source, target)
        logging.info("Preserved %s acquisition records inside its dated study data directory", study)


def _destination(name: str, motion: dict[str, tuple[str, str]]) -> Path:
    """
    Map an owned flat artifact to its explicit study and data responsibility.

    Args:
        name (str): Single artifact filename from the publication receipt.
        motion (dict[str, tuple[str, str]]): Per-round filename prefixes bound to actual cohort records.

    Returns:
        Path: Relative named-study destination with data separated from figures.
    """
    prefix = ""
    study = "live-comparison"
    filename = name
    for candidate, (role, label) in motion.items():
        if name.startswith(candidate + "-"):
            study, filename = role, f"{label}{name[len(candidate) :]}".lstrip("-")
            break
    else:
        if name.startswith("historical-") and name.endswith((".gif", "mesh.json")):
            study, filename = "historical", name.removeprefix("historical-")
        elif name.startswith("nn-"):
            match = re.match(r"nn-(position|velocity-[0-9]+|acceleration-[0-9]+)-(.*)", name)
            if match:
                study, filename = "features", f"{match[1]}-{match[2]}"
        elif name.startswith("evaluation-"):
            study, filename = "features", Path(name.removeprefix("evaluation-")).stem + "-evaluation.json"
        elif name.startswith("live-"):
            study, filename = "live-comparison", name.removeprefix("live-")
            filename = filename.replace("-live-confidence", "-confidence").replace("-live-accuracy-depth", "-accuracy-depth")
            filename = filename.replace("brier-brier-", "all-methods-brier-")
        elif name.startswith("online-full-coverage-"):
            study, filename = "live-comparison", re.sub(r"online-full-coverage-[0-9]+-", "", name)
        elif name.startswith("brier-replay-"):
            study, filename = "brier-replay", name.removeprefix("brier-replay-")
        elif name.startswith(("distributions-", "sample-sizes-")):
            study = "distributions"
            filename = name.removeprefix("distributions-") if name.startswith("distributions-") else name
        elif name.startswith("synthetic-"):
            study, filename = "synthetic", name.removeprefix("synthetic-")
        elif name.startswith("model-") or name.startswith("feature-"):
            study = "features"
        elif name in {"physics-fit.json", "historical-ensemble.json"}:
            study = "physics"
        elif name == "development-inputs.json":
            study = "development"
    if Path(filename).suffix not in {".png", ".gif"}:
        prefix = "data"
    return Path(study) / prefix / filename if prefix else Path(study) / filename


def organize_studies(root: Path, datasets: tuple[Path, ...]) -> dict[str, object]:
    """
    Restructure only receipt-owned outputs, preserving collected cohorts and previous JSON bytes.

    Args:
        root (Path): Study root containing the flat publication receipt.
        datasets (tuple[Path, ...]): Explicit development, history and test collection directories.

    Returns:
        dict[str, object]: New relative paths and digests, with a private local recovery receipt.

    Raises:
        ValueError: If ownership, cohort names, targets or original bytes cannot be verified.
    """
    from bouncemarket.learning.datasets import dataset_rounds

    receipt = _read(root / "plot-index.json")
    artifacts = receipt["artifacts"]
    if not isinstance(artifacts, dict):
        raise ValueError("Study organization requires its original artifact receipt")
    roles = {}
    for directory in datasets:
        cohort = directory.parent.parent.name if directory.parent.name == "data" else directory.name
        if cohort == "rounds" and directory.parent.name == "live":
            cohort = "test"
        role = {
            "development": "development",
            "history": "historical",
            "historical": "historical",
            "test": "live-comparison",
            "live-comparison": "live-comparison",
        }.get(cohort)
        if role is None:
            raise ValueError("Name explicit collection cohorts development, history or test")
        for index, trajectory in enumerate(dataset_rounds(directory), start=1):
            roles[trajectory.round_id] = (role, "" if role == "historical" else f"drop-{index:03d}")
    motion = {}
    for path in root.glob("*-study.json"):
        data = _read(path)
        if isinstance(data.get("round_id"), str) and data["round_id"] in roles:
            motion[path.name.removesuffix("-study.json")] = roles[str(data["round_id"])]
    names = set(str(name) for name in artifacts)
    for path in root.glob("*-mesh.json"):
        names.add(path.name)
        names.update(item.name for item in root.glob(path.name.removesuffix("mesh.json") + "*.gif"))
    mapping = {root / name: root / _destination(name, motion) for name in sorted(names)}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Named study destinations must be unique")
    if any(not source.is_file() or source.is_symlink() or destination.exists() for source, destination in mapping.items()):
        raise ValueError("Named study reorganization requires original regular files and unused destinations")
    for name, digest in artifacts.items():
        if hashlib.sha256((root / str(name)).read_bytes()).hexdigest() != digest:
            raise ValueError("A study artifact changed after publication; preserve and review it before restructuring")
    backup = Path.cwd() / ".cache" / "studies" / hashlib.sha256((root / "plot-index.json").read_bytes()).hexdigest()[:16]
    backup.mkdir(parents=True, exist_ok=True)
    absolute = {source.resolve(): destination for source, destination in mapping.items()}

    def rewrite(value: object, source: Path, destination: Path) -> object:
        """
        Preserve source meaning while remapping exact owned relative artifact references.

        Args:
            value (object): Immutable caller-owned JSON value.
            source (Path): Original report location.
            destination (Path): New report location beneath its study's data directory.

        Returns:
            object: Rewritten JSON value with explicit relative artifact paths.
        """
        if isinstance(value, str):
            target = absolute.get((source.parent / value).resolve())
            return os.path.relpath(target, destination.parent) if target is not None else value
        if isinstance(value, list):
            return [rewrite(item, source, destination) for item in value]
        if isinstance(value, dict):
            return {str(rewrite(key, source, destination)): rewrite(item, source, destination) for key, item in value.items()}
        return value

    # Preserve metadata bytes before changing references; figures move without changing their content.
    for source, destination in mapping.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".json":
            shutil.copy2(source, backup / source.name)
            original = _read(source)
            updated = rewrite(original, source, destination)
            if updated == original:
                shutil.move(source, destination)
            else:
                if not isinstance(updated, dict):
                    raise ValueError("A rewritten report must remain an object")
                _write(destination, updated)
                source.unlink()
        else:
            shutil.move(source, destination)
    shutil.move(root / "plot-index.json", backup / "plot-index.json")
    if (root / "RESULTS.md").exists():
        shutil.move(root / "RESULTS.md", backup / "RESULTS.md")
    result: dict[str, object] = {
        "layout": "studies/<study-name>/<plot>; studies/<study-name>/data/<record>",
        "artifacts": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in mapping.values()},
    }
    _write(backup / "organization.json", result)
    if (root / "physics/data/physics-fit.json").is_file():
        from bouncemarket.visualization.summaries import render_study_summaries

        with tempfile.TemporaryDirectory(prefix="study-summaries-", dir=backup) as temporary:
            rendered = Path(temporary)
            summary = render_study_summaries(root, rendered)
            shutil.copytree(rendered, root, dirs_exist_ok=True)
            artifacts = result["artifacts"]
            if not isinstance(artifacts, dict) or not isinstance(summary["artifacts"], dict):
                raise ValueError("Study plot receipts must retain explicit artifact mappings")
            artifacts.update(summary["artifacts"])
    refresh_study_indexes(root)
    logging.info("Organized %d artifacts into named studies with nested data", len(mapping))
    return result
