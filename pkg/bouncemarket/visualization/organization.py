"""
Organize owned study outputs into named studies with sibling plots and nested data.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
from pathlib import Path

from bouncemarket.visualization.catalog import study_entry, update_catalog_index
from bouncemarket.visualization.saved import _read, _write

__all__ = ["copy_study_inputs", "organize_studies", "refresh_study_indexes"]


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
        content = (
            f"# {study_entry(study.name).title}\n\n"
            f"[Study guide](../README.md) / {study_entry(study.name).category}\n\n"
            f"{study_entry(study.name).question}\n\n{introduction}\n\n{marker}\n\n"
            "<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->\n\n"
            "- [Figures](#figures)\n- [Retained data](#retained-data)\n\n<!-- mdformat-toc end -->\n\n## Figures\n\n"
        )
        content += "\n".join(f"- [{name}]({name})" for name in figures) if figures else "This study retains numerical evidence only."
        content += "\n\n## Retained data\n\n[Inputs and results](data/)\n" if (study / "data").is_dir() else "\n"
        readme.write_text(content, encoding="utf-8")
        count += 1
    logging.info("Refreshed %d owned study indexes without recalculation", count)
    update_catalog_index(root)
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
    study = "run-summary"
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
                study, filename = f"nn-{match[1]}", match[2]
        elif name.startswith("evaluation-"):
            study, filename = "nn-" + Path(name.removeprefix("evaluation-")).stem, "evaluation.json"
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
    refresh_study_indexes(root)
    logging.info("Organized %d artifacts into named studies with nested data", len(mapping))
    return result
