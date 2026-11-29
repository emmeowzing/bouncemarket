"""
Re-render saved measurements and publish flat local study artifacts without training or acquisition.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["render_saved_studies", "publish_flat_studies", "render_motion_studies"]

_LOGGER = logging.getLogger(__name__)


def _object(value: object) -> dict[str, object]:
    """
    Validate a stored report object at its JSON boundary.

    Args:
        value (object): Decoded JSON value.

    Returns:
        dict[str, object]: Newly owned shallow mapping with string keys.

    Raises:
        ValueError: If the value is not a JSON object.
    """
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("Saved study requires JSON object fields")
    return dict(value)


def _list(value: object) -> list[object]:
    """
    Validate a report's sequence without coercing other input shapes.

    Args:
        value (object): Decoded JSON sequence candidate.

    Returns:
        list[object]: Newly owned shallow list.

    Raises:
        ValueError: If the value is not a list.
    """
    if not isinstance(value, list):
        raise ValueError("Saved study requires a JSON list")
    return list(value)


def _read(path: Path) -> dict[str, object]:
    """
    Read a bounded saved report without executing serialized model code.

    Args:
        path (Path): Existing JSON report.

    Returns:
        dict[str, object]: Validated top-level JSON object.

    Raises:
        ValueError: If the source is oversized or malformed.
    """
    with path.open("rb") as stream:
        data = stream.read(32 * 1024 * 1024 + 1)
    if len(data) > 32 * 1024 * 1024:
        raise ValueError("Saved study report exceeds 32 MiB")
    return _object(json.loads(data))


def _write(path: Path, report: dict[str, object]) -> None:
    """
    Exclusively save a structured plotting receipt.

    Args:
        path (Path): New report path.
        report (dict[str, object]): Prepared JSON data, retained caller-owned.

    Returns:
        None: Writes strict JSON with its final newline.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _feature(report: dict[str, object], output: Path) -> None:
    """
    Repaint measured feature scores without fitting or loading any model.

    Args:
        report (dict[str, object]): Saved feature-study measurements.
        output (Path): New scratch directory for the plot and receipt.

    Returns:
        None: Saves the same score comparison with current white styling.
    """
    output.mkdir(parents=True, exist_ok=True)
    comparisons = [_object(item) for item in _list(report["comparisons"])]
    figure, axes = create_figure(
        "Do derivatives help the NN?", "How do derivative order and causal smoothing change matched held-out performance?", rows=2
    )
    for axis, metric in zip(axes, ("accuracy", "brier_score"), strict=True):
        values = [cattrs.structure(_object(item["evaluation"])[metric], float) for item in comparisons]
        axis.bar([str(item["label"]) for item in comparisons], values, color=[theme().colors[index % 3] for index in range(len(values))])
        axis.set(ylabel=metric.replace("_", " "), ylim=(0, 1))
        axis.tick_params(axis="x", labelrotation=20)
    report = dict(report)
    report["artifacts"] = {"feature-comparison.png": save_figure(figure, output / "feature-comparison.png")}
    report["palette_sha256"] = theme().sha256
    _write(output / "feature-study.json", report)


def _distributions(report: dict[str, object], output: Path, rounds: dict[str, Trajectory]) -> None:
    """
    Reuse saved contact/speed measurements and the original selected cohorts.

    Args:
        report (dict[str, object]): Stored distribution report.
        output (Path): New scratch output directory.
        rounds (dict[str, Trajectory]): Exact retained raw evidence by round identity.

    Returns:
        None: Draws the saved distributions without recalculating inferred contacts.
    """
    from bouncemarket.studies.distributions.metrics import RoundSummary
    from bouncemarket.studies.distributions.rendering import compare_runs, render_distribution_metrics

    measured: dict[str, tuple[RoundSummary, ...]] = {}
    sizes = []
    bins = 20
    for selection in _list(report["comparisons"]):
        chosen = _object(selection)
        if chosen["selection"] != "all":
            sizes.append(int(str(chosen["selection"])))
        edges = _list(chosen["bin_edges"])
        bins = len(_list(edges[1])) - 1
        for run in _list(chosen["runs"]):
            data = _object(run)
            label = str(data["label"])
            rows = cattrs.structure(data["rounds"], tuple[RoundSummary, ...])
            if label not in measured or len(rows) > len(measured[label]):
                measured[label] = rows
    prepared = tuple(measured.items())
    if all(row.round_id in rounds for _, rows in prepared for row in rows):
        runs = tuple((label, tuple(rounds[row.round_id] for row in rows)) for label, rows in prepared)
        compare_runs(runs, output, sample_sizes=tuple(sizes), bins=bins, prepared_metrics=prepared)
    else:
        # The saved per-drop measurements are sufficient for mean uncertainty; absent raw records never become invented motion.
        render_distribution_metrics(prepared, output, sample_sizes=tuple(sizes), bins=bins)


def _online(report: dict[str, object], output: Path, rounds: dict[str, Trajectory], label: str) -> None:
    """
    Repaint originally committed probabilities without forecasting again.

    Args:
        report (dict[str, object]): Saved online report with explicit eligible IDs.
        output (Path): New scratch output directory.
        rounds (dict[str, Trajectory]): Original independently settled evidence.
        label (str): Fixed method label.

    Returns:
        None: Saves the original probabilities and scores with refreshed figure digests.
    """
    from bouncemarket.studies.live.records import LiveEvaluation, OnlinePrediction
    from bouncemarket.studies.live.rendering import render_live_study
    from bouncemarket.studies.models.records import DepthScore

    output.mkdir(parents=True, exist_ok=True)
    eligible = {str(key): rounds[str(key)] for key in _list(report["eligible_round_ids"])}
    predictions = cattrs.structure(report["predictions"], tuple[OnlinePrediction, ...])
    selected = tuple(item for item in predictions if item.round_id in eligible)
    evaluation = LiveEvaluation(
        eligible,
        selected,
        cattrs.structure(report["by_depth"], tuple[DepthScore, ...]),
        None if report["accuracy"] is None else cattrs.structure(report["accuracy"], float),
        None if report["brier_score"] is None else cattrs.structure(report["brier_score"], float),
    )
    report = dict(report)
    report["artifacts"] = render_live_study(
        evaluation, output, label=label, training_contract=str(report.get("training_motion_binding", "unavailable"))
    )
    _write(output / "online-evaluation.json", report)


def _alias(relative: Path, labels: dict[str, str]) -> str:
    """
    Give one artifact a descriptive, collision-checkable flat filename.

    Args:
        relative (Path): Artifact path within its owning campaign.
        labels (dict[str, str]): Stable descriptive labels for measured rounds.

    Returns:
        str: A single filename with no directory components.
    """
    parts = list(relative.parts)
    if parts[0] == "motion" and len(parts) == 3:
        return f"{labels.get(parts[1], parts[1])}-{parts[2]}"
    if parts[0] == "models":
        return "-".join(parts[1:])
    if parts[0] == "neural":
        parts[0] = "nn"
    return "-".join(parts)


def publish_flat_studies(source: Path, output: Path, *, labels: dict[str, str] | None = None) -> dict[str, object]:
    """
    Copy reviewable results into one flat folder while updating relative artifact references.

    Args:
        source (Path): Owned campaign directory with rendered plots and saved model outputs.
        output (Path): Flat local study destination; existing unrelated files remain untouched.
        labels (dict[str, str] | None): Optional descriptive labels for per-round plot filenames.

    Returns:
        dict[str, object]: Published artifact names and digests with source-byte provenance.

    Raises:
        ValueError: If aliases collide, outputs already exist or a source crosses a symlink boundary.
    """
    output.mkdir(parents=True, exist_ok=True)
    selected = []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix not in {".png", ".gif", ".csv", ".json", ".jsonl"}:
            continue
        relative = path.relative_to(source)
        if path.is_symlink():
            raise ValueError("Flat publication rejects symlinked study inputs")
        if path.name.startswith("round-") or ".cache" in relative.parts:
            continue
        selected.append(path)
    aliases = {path.resolve(): _alias(path.relative_to(source), labels or {}) for path in selected}
    if len(set(aliases.values())) != len(aliases) or any((output / name).exists() for name in aliases.values()):
        raise ValueError("Flat study aliases must be unique and unused")

    def rewrite(value: object, origin: Path) -> object:
        """
        Remap exact owned relative references while preserving unknown strings.

        Args:
            value (object): JSON value, never modified in place.
            origin (Path): Report owning its relative paths.

        Returns:
            object: New JSON value with known paths remapped to flat filenames.
        """
        if isinstance(value, str):
            return aliases.get((origin.parent / value).resolve(), value)
        if isinstance(value, list):
            return [rewrite(item, origin) for item in value]
        if isinstance(value, dict):
            return {str(rewrite(key, origin)): rewrite(item, origin) for key, item in value.items()}
        return value

    provenance = {}
    for path in selected:
        destination = output / aliases[path.resolve()]
        if path.suffix == ".json" and path.name != "refresh.json":
            original = _read(path)
            transformed = _object(rewrite(original, path))
            # Preserve exact weight bytes when this file contains no artifact references.
            if transformed == original:
                shutil.copyfile(path, destination)
            else:
                _write(destination, transformed)
        elif path.name != "refresh.json":
            shutil.copyfile(path, destination)
        provenance[destination.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    artifacts = {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in provenance if (output / name).exists()}
    report: dict[str, object] = {"background": "white", "layout": "flat", "artifacts": artifacts, "source_sha256": provenance}
    _write(output / "plot-index.json", report)
    links = [f"- [{name}]({name})" for name in sorted(artifacts) if Path(name).suffix in {".png", ".gif"}]
    with (output / "RESULTS.md").open("x", encoding="utf-8") as stream:
        stream.write(
            "# Study results\n\nWhite-background plots and GIFs are stored directly in this directory.\n"
            "Collected records are separate under `data/<collection-date>/`.\n\n"
            "[Live comparison](live-live-comparison.json) | [Physical fit](physics-fit.json) | [Artifact receipt](plot-index.json)\n\n"
        )
        stream.write("\n".join(links) + "\n")
    _LOGGER.info("Published %d flat study artifacts", len(artifacts))
    return report


def render_saved_studies(
    source: Path, datasets: tuple[Path, ...], output: Path, *, brier_reports: tuple[Path, ...] = ()
) -> dict[str, object]:
    """
    Re-render the campaign from saved evidence and fixed weights, then flatten its public results.

    Args:
        source (Path): Original campaign reports and safe model weights.
        datasets (tuple[Path, ...]): Explicit original real-data cohorts, kept separate on disk.
        output (Path): Flat white plot destination.
        brier_reports (tuple[Path, ...]): Additional saved Brier reports to render with unchanged measurements.

    Returns:
        dict[str, object]: Named artifact and source-byte inventory.

    Raises:
        ValueError: If saved cohort membership, scores or output ownership cannot be preserved.
    """
    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.physics.calibration.serialization import load_calibration
    from bouncemarket.studies.brier.records import BrierStudy
    from bouncemarket.studies.brier.rendering import render_brier_study
    from bouncemarket.studies.models.rendering import render_model_study
    from bouncemarket.visualization.trajectories import render_study

    raw_directories = (*datasets, *(path for path in source.glob("synthetic-*") if path.is_dir() and any(path.glob("round-*.json"))))
    all_rounds = combine_datasets(raw_directories)
    rounds = {item.round_id: item for item in all_rounds}
    labels = {}
    for category in ("historical", "live", "synthetic"):
        members = sorted((item for item in all_rounds if item.source == category), key=lambda item: item.round_id)
        for index, item in enumerate(members, start=1):
            labels[item.round_id] = f"{category}-{index:03d}"
    scratch_root = Path.cwd() / ".cache"
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="white-studies-", dir=scratch_root) as temporary:
        work = Path(temporary) / "campaign"
        shutil.copytree(
            source,
            work,
            ignore=shutil.ignore_patterns(
                "*.png",
                "*.csv",
                "round-*.json",
                "study.json",
                "model-study.json",
                "feature-study.json",
                "online-evaluation.json",
                "live-uncertainty.json",
                "brier-study.json",
                "distributions.json",
                "refresh.json",
                ".cache",
            ),
        )
        calibration = load_calibration(source / "physics-fit.json")
        for path in sorted(source.glob("motion/*/study.json")):
            trajectory = rounds[str(_read(path)["round_id"])]
            render_study(trajectory, work / path.parent.relative_to(source), calibration=calibration)
        for path in sorted(source.glob("neural/*/model-study.json")):
            old = _read(path)
            identifiers = {
                str(key) for group in _object(old["groups"]).values() for key in _list(_object(_object(group)["metrics"])["round_ids"])
            }
            traces = [_object(item) for item in _list(old["traces"])]
            examples = max(Counter(str(item["group"]) for item in traces).values())
            model, training = load_model(source / "models" / f"model-{path.parent.name}.json")
            fresh = render_model_study(
                model,
                training,
                tuple(item for item in all_rounds if item.round_id in identifiers),
                work / path.parent.relative_to(source),
                examples=examples,
                every=3,
            )
            if fresh["groups"] != old["groups"]:
                raise ValueError("Restyling changed a saved model score; retain the original evidence")
        for path in sorted(source.rglob("feature-study.json")):
            _feature(_read(path), work / path.parent.relative_to(source))
        for path in sorted(source.rglob("distributions.json")):
            _distributions(_read(path), work / path.parent.relative_to(source), rounds)
        for path in sorted(source.rglob("online-evaluation.json")):
            _online(_read(path), work / path.parent.relative_to(source), rounds, path.parent.name)
        for path in sorted(source.rglob("brier-study.json")):
            destination = work / path.parent.relative_to(source)
            if (destination / "brier-study.json").exists():
                continue
            report = _read(path)
            render_brier_study(
                cattrs.structure(report["study"], BrierStudy),
                destination,
                source_sha256=cattrs.structure(report["source_sha256"], tuple[str, ...]),
            )
        for index, path in enumerate(brier_reports, start=1):
            report = _read(path)
            render_brier_study(
                cattrs.structure(report["study"], BrierStudy),
                work / f"online-full-coverage-{index}",
                source_sha256=cattrs.structure(report["source_sha256"], tuple[str, ...]),
            )
        from bouncemarket.visualization.organization import organize_studies

        publish_flat_studies(work, output, labels=labels)
        return organize_studies(output, datasets)


def _contact_spin_replay(path: Path, old: dict[str, object], root: Path, output: Path) -> dict[str, str]:
    """
    Refresh an existing material grid from its retained spin measurements.

    Args:
        path (Path): Original contact report within the selected study root.
        old (dict[str, object]): Retained material measurements and owned image references.
        root (Path): Resolved existing study boundary.
        output (Path): New presentation staging root.

    Returns:
        dict[str, str]: Refreshed grid, reused first-contact view and new report digests.

    Raises:
        ValueError: If references are ambiguous, changed, symlinked or outside their study boundary.
    """
    from bouncemarket.studies.contact import ContactMaterialTrial, render_contact_grid
    from bouncemarket.trajectories.serialization import record_converter
    from bouncemarket.visualization.provenance import source_digests

    materials = record_converter().structure(old["material_grid"], tuple[ContactMaterialTrial, ...])
    artifacts = {}
    references = dict(_object(old["artifacts"]))
    matched = 0
    for reference, expected in references.items():
        original = path.parent / reference
        if (
            original.is_symlink()
            or not original.resolve().is_relative_to(root)
            or hashlib.sha256(original.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("A contact-spin replay requires unchanged owned study figures")
        relative = original.resolve().relative_to(root)
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ValueError("Contact-spin replay destinations must be unique and unused")
        if original.name == "contact-sensitivity.png" or original.name.endswith("-contact-sensitivity.png"):
            references[reference] = render_contact_grid(materials, destination)
            matched += 1
        else:
            shutil.copyfile(original, destination)
        artifacts[str(relative)] = str(references[reference])
    if matched != 1:
        raise ValueError("A contact-spin replay requires one owned material-sensitivity figure")
    report = dict(old)
    report["artifacts"] = references
    report["spin"] = {"measured": False, "units": "radians/second", "displayed_quantity": "maximum absolute candidate angular velocity"}
    report["presentation_replay"] = {
        "previous_report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "renderer_inputs": source_digests(("studies/contact.py", "visualization/style.py", "visualization/saved.py")),
        "simulations_recomputed": False,
        "refreshed_figure": "contact-sensitivity.png",
    }
    relative_report = path.resolve().relative_to(root)
    _write(output / relative_report, report)
    artifacts[str(relative_report)] = hashlib.sha256((output / relative_report).read_bytes()).hexdigest()
    return artifacts


def render_motion_studies(
    source: Path, datasets: tuple[Path, ...], output: Path, *, max_bytes: int = 256 * 1024**2, all_figures: bool = False
) -> dict[str, object]:
    """
    Refresh receipt-owned per-round motion views with their original saved calibrations.

    Args:
        source (Path): Existing organized studies with per-round reports and owned artifact references.
        datasets (tuple[Path, ...]): Explicit retained raw cohorts providing every selected round identity.
        output (Path): New staging root preserving each original study-relative destination.
        max_bytes (int): Aggregate retained-dataset byte budget.
        all_figures (bool): Refresh every retained motion figure and existing position view with rounding sensitivity.

    Returns:
        dict[str, object]: Refreshed motion/contact report counts and exact artifact digests, without acquisition or fitting.

    Raises:
        ValueError: If an input binding, calibration, artifact ownership or destination is invalid.
    """
    import os

    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.physics.calibration.records import Calibration
    from bouncemarket.trajectories.records import Trajectory
    from bouncemarket.trajectories.serialization import record_converter
    from bouncemarket.visualization.provenance import source_digests
    from bouncemarket.visualization.trajectories import render_study
    from bouncemarket.visualization.trajectories.rendering import render_position_plot

    rounds = {item.round_id: item for item in combine_datasets(datasets, max_bytes=max_bytes)}
    wire_bindings: dict[str, set[str]] = {}
    for directory in datasets:
        for raw in sorted(directory.glob("round-*.json")):
            payload = _read(raw)
            parsed = record_converter().structure(payload, Trajectory)
            if parsed.round_id in rounds and parsed == rounds[parsed.round_id]:
                # Legacy in-memory records can spell float fields as integers. Accept only their exact retained JSON binding.
                digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
                wire_bindings.setdefault(parsed.round_id, set()).add(digest)
    root = source.resolve()
    artifacts: dict[str, str] = {}
    count = 0
    contacts = 0
    output.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.rglob("*study.json")):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Motion-study replay requires owned regular report files")
        old = _read(path)
        if not {"calibration", "round_id", "input_sha256", "renderer_inputs", "artifacts"} <= old.keys():
            if {"material_grid", "artifacts", "round_id", "first_velocity_change_frame"} <= old.keys():
                artifacts.update(_contact_spin_replay(path, old, root, output))
                contacts += 1
            continue
        round_id = old["round_id"]
        if not isinstance(round_id, str) or round_id not in rounds:
            raise ValueError("A saved motion study requires its original retained round")
        trajectory = rounds[round_id]
        expected_input = old["input_sha256"]
        if not isinstance(expected_input, str) or len(expected_input) != 64:
            raise ValueError("A saved motion study requires its original SHA-256 input binding")
        motion = json.dumps(cattrs.unstructure(trajectory), sort_keys=True, allow_nan=False).encode()
        normalized_digest = hashlib.sha256(motion).hexdigest()
        if normalized_digest != expected_input and expected_input not in wire_bindings.get(round_id, set()):
            raise ValueError("Saved motion-study input binding changed; do not mix study generations")
        calibration = record_converter().structure(old["calibration"], Calibration)
        previous = _object(old["artifacts"])
        owned: dict[str, Path] = {}
        verified: dict[str, object] = {}
        for name in ("trajectory.png", "velocity.png", "acceleration.png", "timing.png", "residuals.png"):
            references = [key for key in previous if Path(key).name == name or Path(key).name.endswith("-" + name)]
            if len(references) != 1:
                raise ValueError("Saved motion studies require one unambiguous owned reference per figure")
            target = path.parent / references[0]
            if (
                target.is_symlink()
                or not target.resolve().is_relative_to(root)
                or hashlib.sha256(target.read_bytes()).hexdigest() != previous[references[0]]
            ):
                raise ValueError("A receipt-owned motion figure changed or crossed its study boundary")
            owned[name] = target.resolve().relative_to(root)
            verified[name] = previous[references[0]]
        prefix = owned["velocity.png"].name.removesuffix("velocity.png")
        csv_directory = path.parent if path.parent.name == "data" else path.parent / "data"
        owned["candidate-spin.csv"] = (csv_directory / f"{prefix}candidate-spin.csv").resolve().relative_to(root)
        existing_csv = root / owned["candidate-spin.csv"]
        if existing_csv.exists():
            reference = os.path.relpath(existing_csv, path.parent)
            if existing_csv.is_symlink() or hashlib.sha256(existing_csv.read_bytes()).hexdigest() != previous.get(reference):
                raise ValueError("Preserve changed or unowned candidate-spin data before refreshing it")

        # Replay fixed candidate parameters only; all score reports, source rounds and fitted weights remain separate.
        with tempfile.TemporaryDirectory(prefix="motion-replay-", dir=output.parent) as temporary:
            generated = Path(temporary) / "study"
            figures = tuple(verified) if all_figures else ("velocity.png",)
            fresh = render_study(
                trajectory,
                generated,
                calibration=calibration,
                quantization=cattrs.structure(_object(old["noise"])["assumed_quantization_pixels"], float),
                figures=figures,
            )
            relative_report = path.resolve().relative_to(root)
            fresh_artifacts = _object(fresh["artifacts"])
            new_references: dict[str, object] = {}
            for name, relative in owned.items():
                destination = output / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    raise ValueError("Refreshed motion artifacts must have unique unused destinations")
                if name in fresh_artifacts:
                    shutil.copyfile(generated / name, destination)
                    artifact_digest = fresh_artifacts[name]
                else:
                    shutil.copyfile(root / relative, destination)
                    artifact_digest = verified[name]
                if not isinstance(artifact_digest, str) or len(artifact_digest) != 64:
                    raise ValueError("Motion artifacts require explicit SHA-256 bindings")
                new_references[os.path.relpath(relative, relative_report.parent)] = artifact_digest
                artifacts[str(relative)] = artifact_digest
            fresh["artifacts"] = new_references
            spin = _object(fresh["spin"])
            spin["series"] = os.path.relpath(owned["candidate-spin.csv"], relative_report.parent)
            fresh["spin"] = spin
            fresh["presentation_replay"] = {
                "previous_report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "original_input_sha256": old["input_sha256"],
                "input_number_spelling_normalized": normalized_digest != old["input_sha256"],
                "refreshed_figures": list(figures),
                "reused_figures": [name for name in verified if name not in figures],
                "renderer_inputs": source_digests(("visualization/saved.py",)),
                "retrained": False,
                "recollected": False,
            }
            _write(output / relative_report, fresh)
            artifacts[str(relative_report)] = hashlib.sha256((output / relative_report).read_bytes()).hexdigest()
            position = owned["trajectory.png"].with_name(prefix + "position.png")
            if all_figures and (root / position).is_file():
                artifacts[str(position)] = render_position_plot(trajectory, output / position)
        count += 1
        _LOGGER.info("Refreshed motion and candidate-spin view %d from its saved calibration", count)
    if not count and not contacts:
        raise ValueError("No supported saved per-round motion reports were found")
    _LOGGER.info("Refreshed %d saved motion views and %d retained contact-spin grids", count, contacts)
    return {"round_studies": count, "contact_studies": contacts, "artifacts": artifacts, "retrained": False, "recollected": False}
