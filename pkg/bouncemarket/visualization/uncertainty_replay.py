"""
Replay organized uncertainty figures from retained reports, fixed weights and explicitly selected raw cohorts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
from attrs import evolve

from bouncemarket.visualization.saved import _distributions, _list, _object, _online, _read, _write, render_motion_studies

if TYPE_CHECKING:
    from bouncemarket.studies.brier.records import BrierStudy, ForecastSeries
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["hydrate_brier_study", "render_uncertainty_studies"]

_LOGGER = logging.getLogger(__name__)


def hydrate_brier_study(study: BrierStudy, series: tuple[ForecastSeries, ...]) -> BrierStudy:
    """
    Restore missing per-drop evidence only when its full canonical forecast digest and every selected empirical score match.

    Args:
        study (BrierStudy): Original cutoff, cohort, frame and decomposition evidence, retained caller-owned.
        series (tuple[ForecastSeries, ...]): Original committed forecasts or source-bound fixed-model replays.

    Returns:
        BrierStudy: New study with verified selected forecasts; unmatched curves remain explicitly unavailable.

    Raises:
        ValueError: If matching forecast content contradicts retained cutoff selections or empirical components.
    """
    from bouncemarket.studies.brier.decomposition import decompose_brier

    indexed = {
        hashlib.sha256(json.dumps(cattrs.unstructure(item.forecasts), sort_keys=True, allow_nan=False).encode()).hexdigest(): item
        for item in series
    }
    curves = []
    for curve in study.curves:
        source = indexed.get(curve.forecast_sha256)
        if source is None:
            curves.append(curve)
            continue
        records = {(item.round_id, item.frame): item for item in source.forecasts}
        points = []
        for point in curve.points:
            try:
                chosen = tuple(records[key, frame] for key, frame in zip(study.round_ids, point.selected_frames, strict=True))
            except KeyError as error:
                raise ValueError("Digest-matched Brier forecasts lack an original selected frame") from error
            if (
                any(item.seconds > point.seconds for item in chosen)
                or decompose_brier(chosen, probability_decimals=study.probability_decimals) != point.components
                or point.forecasts
                and point.forecasts != chosen
            ):
                raise ValueError("Retained Brier point measurements disagree with digest-matched selected forecasts")
            points.append(evolve(point, forecasts=chosen))
        curves.append(evolve(curve, points=tuple(points)))
    return evolve(study, curves=tuple(curves))


def _publish(source_report: Path, generated_report: Path, root: Path, output: Path, *, prefix: str = "") -> dict[str, str]:
    """
    Stage generated presentation at original owned destinations and bind new evidence beside its report.

    Args:
        source_report (Path): Original organized report with receipt-owned image references.
        generated_report (Path): Fresh equivalent report in an isolated renderer output.
        root (Path): Existing resolved study boundary.
        output (Path): New presentation staging root.
        prefix (str): Stable filename prefix for reports sharing an organized study.

    Returns:
        dict[str, str]: Exact copied artifact and rewritten report digests relative to the staging root.

    Raises:
        ValueError: If old figures changed, references escape ownership or destinations collide.
    """
    old, fresh = _read(source_report), _read(generated_report)
    references = _object(old["artifacts"])
    owned = {}
    for reference, digest in references.items():
        original = source_report.parent / reference
        if (
            original.is_symlink()
            or not original.resolve().is_relative_to(root)
            or hashlib.sha256(original.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("Uncertainty replay requires unchanged owned original artifacts")
        owned[original.name] = original.resolve().relative_to(root)
    relative_report = source_report.resolve().relative_to(root)
    generated_root = generated_report.parent.parent if generated_report.parent.name == "data" else generated_report.parent
    aliases: dict[Path, Path] = {}
    for path in sorted(generated_root.rglob("*")):
        if not path.is_file() or path == generated_report or "brier" in path.relative_to(generated_root).parts[:-1]:
            continue
        if path.suffix not in {".png", ".csv", ".json"}:
            continue
        name = prefix + path.name.removeprefix("live-") if prefix else path.name
        parent = relative_report.parent.parent if path.suffix == ".png" else relative_report.parent
        aliases[path.resolve()] = owned.get(name, parent / name)

    def rewrite(value: object) -> object:
        """
        Remap only exact renderer-owned file references.

        Args:
            value (object): Generated JSON content, kept caller-owned.

        Returns:
            object: New JSON structure with known relative references updated.
        """
        if isinstance(value, str):
            destination = aliases.get((generated_report.parent / value).resolve())
            return os.path.relpath(destination, relative_report.parent) if destination is not None else value
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, dict):
            return {str(rewrite(key)): rewrite(item) for key, item in value.items()}
        return value

    artifacts = {}
    for path, relative in aliases.items():
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ValueError("Uncertainty replay destinations must be unique and unused")
        shutil.copyfile(path, destination)
        artifacts[str(relative)] = hashlib.sha256(destination.read_bytes()).hexdigest()
    report = _object(rewrite(fresh))
    report["presentation_replay"] = {
        "previous_report_sha256": hashlib.sha256(source_report.read_bytes()).hexdigest(),
        "recollected": False,
        "retrained": False,
        "point_measurements_preserved": True,
    }
    _write(output / relative_report, report)
    artifacts[str(relative_report)] = hashlib.sha256((output / relative_report).read_bytes()).hexdigest()
    return artifacts


def _models(root: Path, rounds: dict[str, Trajectory], output: Path, work: Path) -> dict[str, str]:
    """
    Replay the original model-specific cohorts and trace selections with fixed weights.

    Args:
        root (Path): Existing organized study root.
        rounds (dict[str, Trajectory]): Exact selected raw records.
        output (Path): New staging root.
        work (Path): Isolated temporary renderer root.

    Returns:
        dict[str, str]: Source/partition model plot and evidence digests.

    Raises:
        ValueError: If original scores or selected probability traces change.
    """
    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.studies.models.rendering import render_model_study

    artifacts = {}
    reports = (*root.glob("nn-*/data/model-study.json"), *root.glob("features/data/*-model-study.json"))
    for path in sorted(reports):
        consolidated = path.parent.parent.name == "features"
        variant = path.name.removesuffix("-model-study.json") if consolidated else path.parent.parent.name.removeprefix("nn-")
        old = _read(path)
        identifiers = tuple(
            dict.fromkeys(
                str(key) for group in _object(old["groups"]).values() for key in _list(_object(_object(group)["metrics"])["round_ids"])
            )
        )
        traces = tuple(_object(item) for item in _list(old["traces"]))
        model, training = load_model(root / "features/data" / f"model-{variant}.json")
        destination = work / variant
        fresh = render_model_study(
            model,
            training,
            tuple(rounds[key] for key in identifiers),
            destination,
            examples=max(Counter(str(item["group"]) for item in traces).values()),
            every=3,
        )
        new_traces = tuple(_object(item) for item in _list(fresh["traces"]))
        fields = ("round_id", "group", "outcome", "points")
        if fresh["groups"] != old["groups"] or [tuple(item[key] for key in fields) for item in new_traces] != [
            tuple(item[key] for key in fields) for item in traces
        ]:
            raise ValueError("Uncertainty replay changed an original NN score or probability trace")
        artifacts.update(_publish(path, destination / "model-study.json", root, output, prefix=f"{variant}-" if consolidated else ""))
    return artifacts


def _bound_replays(study: BrierStudy, sources: tuple[str, ...], root: Path, rounds: dict[str, Trajectory]) -> tuple[ForecastSeries, ...]:
    """
    Reproduce a legacy retrospective forecast stream only from its bound fixed models and exact common motion cohort.

    Args:
        study (BrierStudy): Original common cohort and curve labels.
        sources (tuple[str, ...]): Original model and canonical dataset fingerprints.
        root (Path): Owning organized study root.
        rounds (dict[str, Trajectory]): Explicit retained raw evidence in stable source order.

    Returns:
        tuple[ForecastSeries, ...]: Standard-stride candidate streams; full forecast-digest matching remains mandatory.
            Empty when original source bindings cannot establish the replay inputs.
    """
    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.fingerprints import dataset_fingerprint
    from bouncemarket.studies.brier.records import ForecastSeries, ScoredForecast
    from bouncemarket.studies.models.metrics import probability_trace

    selected = tuple(item for key, item in rounds.items() if key in study.round_ids)
    paths = tuple(root / "features/data" / f"model-{item.label}.json" for item in study.curves)
    if (
        not study.curves
        or not all(item.mode.startswith("retrospective_") for item in study.curves)
        or dataset_fingerprint(selected) not in sources
        or not all(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() in sources for path in paths)
    ):
        return ()
    result = []
    for curve, path in zip(study.curves, paths, strict=True):
        model, _ = load_model(path)
        records = tuple(
            ScoredForecast(trajectory.round_id, point.frame, point.seconds, point.probability_right, int(trajectory.outcome == "right"))
            for trajectory in selected
            for point in probability_trace(model, trajectory, every=15)
        )
        result.append(ForecastSeries(curve.label, records, curve.mode))
    return tuple(result)


def render_uncertainty_studies(
    source: Path, datasets: tuple[Path, ...], output: Path, *, max_bytes: int = 256 * 1024**2, corner_model: Path | None = None
) -> dict[str, object]:
    """
    Refresh organized model, live, corner, distribution, Brier and motion views without collecting or fitting.

    Args:
        source (Path): Existing organized studies with original receipt-owned reports.
        datasets (tuple[Path, ...]): Explicit retained cohorts, including each selected real and synthetic motion source.
        output (Path): New staging root; the CLI publishes it only after the complete replay succeeds.
        max_bytes (int): Positive aggregate input-dataset byte budget.
        corner_model (Path | None): Explicit original fixed NN for legacy corner reports; required when they lack a weight binding.

    Returns:
        dict[str, object]: Owned presentation inventory, with original point scores and source inputs preserved.

    Raises:
        ValueError: If source ownership, cohort membership, score identity or fixed forecast bindings are inconsistent.
    """
    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.studies.brier.inputs import load_online_forecasts
    from bouncemarket.studies.brier.records import BrierStudy
    from bouncemarket.studies.brier.rendering import render_brier_study
    from bouncemarket.studies.corners import render_corner_study

    root = source.resolve()
    corner_reports = tuple(sorted(root.glob("corner-*/data/corner-study.json")))
    if corner_reports and corner_model is None:
        raise ValueError("Organized corner replay requires its explicit original model through --corner-model")
    rounds = {item.round_id: item for item in combine_datasets(datasets, max_bytes=max_bytes)}
    output.mkdir(parents=True, exist_ok=True)
    _LOGGER.info("Starting organized uncertainty replay from %d explicit retained drops", len(rounds))
    with tempfile.TemporaryDirectory(prefix="uncertainty-replay-", dir=output.parent) as temporary:
        work = Path(temporary)
        artifacts = _models(root, rounds, output, work)
        series = []
        for path in sorted(root.glob("live-comparison/data/*online-evaluation.json")):
            destination = work / path.stem
            _online(_read(path), destination, rounds, path.name.removesuffix("-online-evaluation.json"))
            artifacts.update(
                _publish(
                    path, destination / "online-evaluation.json", root, output, prefix=path.name.removesuffix("online-evaluation.json")
                )
            )
            series.append(load_online_forecasts(path, max_bytes=max_bytes)[0])
        for path in sorted(root.rglob("*distributions.json")):
            destination = work / path.parent.parent.name / path.stem
            old = _read(path)
            _distributions(old, destination, rounds)
            fresh = _read(destination / "distributions.json")
            stripped = [
                {
                    **_object(item),
                    "runs": [
                        {key: value for key, value in _object(run).items() if key != "mean_intervals"}
                        for run in _list(_object(item)["runs"])
                    ],
                }
                for item in _list(fresh["comparisons"])
            ]
            if stripped != old["comparisons"]:
                raise ValueError("Uncertainty replay changed retained distribution counts, means or source cohorts")
            artifacts.update(
                _publish(path, destination / "distributions.json", root, output, prefix=path.name.removesuffix("distributions.json"))
            )
        corner_members = tuple(item for item in rounds.values() if item.source != "synthetic")
        for path in corner_reports:
            old = _read(path)
            if len(corner_members) != old["independent_rounds"]:
                raise ValueError("Corner replay requires its exact original complete cohort")
            destination = work / path.parent.parent.name
            thresholds = _object(old["thresholds"])
            if corner_model is None:
                raise ValueError("Corner replay requires its original fixed model")
            fresh = render_corner_study(
                corner_members,
                corner_model,
                destination,
                quotes_path=root / "corner-cases/data/market-quotes.jsonl",
                side_fraction=cattrs.structure(thresholds["side_fraction"], float),
                depth_fraction=cattrs.structure(thresholds["depth_fraction"], float),
                hypothetical_cost=cattrs.structure(old["hypothetical_cost"], float),
            )
            fields = ("visit", "model_scope", "forecast_points")
            if [[_object(item)[key] for key in fields] for item in _list(fresh["cases"])] != [
                [_object(item)[key] for key in fields] for item in _list(old["cases"])
            ]:
                raise ValueError("Corner replay changed original selected cases or point forecasts")
            artifacts.update(_publish(path, destination / "data/corner-study.json", root, output))
        for path in sorted(root.rglob("*brier-study.json")):
            old = _read(path)
            study = cattrs.structure(old["study"], BrierStudy)
            sources = cattrs.structure(old["source_sha256"], tuple[str, ...])
            series.extend(_bound_replays(study, sources, root, rounds))
            hydrated = hydrate_brier_study(study, tuple(series))
            destination = work / "brier-reports" / path.parent.parent.name / path.stem
            render_brier_study(hydrated, destination, source_sha256=sources)
            artifacts.update(
                _publish(path, destination / "brier-study.json", root, output, prefix=path.name.removesuffix("brier-study.json"))
            )
        motion = render_motion_studies(root, datasets, output, max_bytes=max_bytes, all_figures=True)
        artifacts.update(cattrs.structure(motion["artifacts"], dict[str, str]))
    _LOGGER.info("Completed organized uncertainty replay with %d owned artifacts and unchanged original point measurements", len(artifacts))
    return {"artifacts": artifacts, "recollected": False, "retrained": False}
