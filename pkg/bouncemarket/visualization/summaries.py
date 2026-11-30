"""
Plot retained physical diagnostics, completed neural timings and contact confirmation without rerunning experiments.
"""

from __future__ import annotations

import hashlib
import logging
import math
import shutil
from itertools import groupby
from pathlib import Path

import cattrs
from attrs import frozen

from bouncemarket.learning.benchmark import NeuralBenchmark
from bouncemarket.physics.calibration.records import Calibration
from bouncemarket.studies.hybrid.records import RefinementReport
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.saved import _read, _write
from bouncemarket.visualization.style import create_figure, save_figure, theme

__all__ = ["render_refinement_summary", "render_study_summaries"]

_LOGGER = logging.getLogger(__name__)


@frozen
class _Residual:
    """
    Bind one retained held-out local flight residual to its independent drop.

    Attributes:
        round_id (str): Original held-out trajectory identity.
        position_rmse_pixels (float): Local position RMSE in pixels, distinct from complete-path error.
    """

    round_id: str
    position_rmse_pixels: float


@frozen
class _Fit:
    """
    Load the measured coefficients and local validation rows used by the physical-fit plot.

    Attributes:
        calibration (Calibration): Saved fit and training provenance.
        held_out_rounds (tuple[_Residual, ...]): Independent validation residuals.
    """

    calibration: Calibration
    held_out_rounds: tuple[_Residual, ...]


def _physics(source: Path, output: Path) -> str:
    """
    Plot stored contact proxies and held-out local flight errors without reconstructing motion.

    Args:
        source (Path): Original physical-fit JSON report.
        output (Path): New plot destination.

    Returns:
        str: Exact PNG digest.

    Raises:
        ValueError: If the held-out cohort is empty, duplicated, overlaps training or has invalid errors.
    """
    fit = cattrs.structure(_read(source), _Fit)
    rows = fit.held_out_rounds
    if (
        not rows
        or len({row.round_id for row in rows}) != len(rows)
        or any(row.round_id in fit.calibration.training_rounds for row in rows)
        or any(not math.isfinite(row.position_rmse_pixels) or row.position_rmse_pixels < 0 for row in rows)
    ):
        raise ValueError("Physical summary requires independent held-out finite residuals")
    figure, axes = create_figure(
        "Physical fit diagnostics",
        "What local flight errors and contact proxies were retained after fitting?",
        rows=2,
        footer_lines=1,
    )
    palette = theme()
    axes[0].bar(range(1, len(rows) + 1), [row.position_rmse_pixels for row in rows], color=palette.colors[2])
    axes[0].set(xlabel="Held-out drop", ylabel="Local position RMSE (pixels)", title="Local flight validation")
    parameters = fit.calibration.parameters
    axes[1].bar(["Pin", "Wall"], [parameters.pin_restitution, parameters.wall_restitution], color=palette.colors[:2])
    axes[1].set(ylabel="Fitted normal-speed ratio", title="Finite-frame restitution proxies")
    figure.text(0.5, 0.025, "Local residuals and contact proxies do not establish full-path or outcome accuracy.", ha="center", fontsize=8)
    return save_figure(figure, output)


def _runtime(source: Path, output: Path) -> str:
    """
    Plot every retained synchronized timing cell with median and upper-tail duration separated.

    Args:
        source (Path): Original completed neural benchmark JSON report.
        output (Path): New plot destination.

    Returns:
        str: Exact PNG digest.

    Raises:
        ValueError: If timings are empty, duplicated, nonfinite or inconsistent.
    """
    report = cattrs.structure(_read(source), NeuralBenchmark)
    rows = report.timings
    if (
        not rows
        or len({(row.model, row.device, row.mode, row.batch) for row in rows}) != len(rows)
        or any(not math.isfinite(row.p50_ms) or not math.isfinite(row.p95_ms) or not 0 < row.p50_ms <= row.p95_ms for row in rows)
    ):
        raise ValueError("Neural timing summary requires unique positive completed timing cells")
    models = tuple(dict.fromkeys(row.model for row in rows))
    modes = ("resident", "host-round-trip", "end-to-end")
    figure, axes = create_figure(
        "Completed neural inference",
        "How do device, transfer and batch size affect the saved completed-call timings?",
        rows=len(models),
        columns=3,
        footer_lines=1,
    )
    devices = tuple(sorted({row.device for row in rows}))
    for index, model in enumerate(models):
        for column, mode in enumerate(modes):
            axis = axes[index * 3 + column]
            selected = sorted(
                (row for row in rows if row.model == model and (row.mode == mode if mode != "end-to-end" else row.mode not in modes[:2])),
                key=lambda row: (row.device, row.batch),
            )
            for device, values in groupby(selected, key=lambda row: row.device):
                cells = tuple(values)
                color = theme().colors[devices.index(device) % len(theme().colors)]
                axis.errorbar(
                    [row.batch for row in cells],
                    [row.p50_ms for row in cells],
                    yerr=([0.0 for _ in cells], [row.p95_ms - row.p50_ms for row in cells]),
                    marker="o",
                    capsize=3,
                    color=color,
                    label=device.upper(),
                )
            axis.set(xscale="log", yscale="log", xlabel="Rows per call", ylabel="Milliseconds", title=f"{model}: {mode}")
            if selected:
                axis.legend(loc="upper right", fontsize=7)
    figure.text(
        0.5,
        0.025,
        "Points: medians; bars: 95th percentiles. Neural execution only; excludes physics and network latency.",
        ha="center",
        fontsize=8,
    )
    return save_figure(figure, output)


def render_refinement_summary(report: RefinementReport, output: Path) -> dict[str, str]:
    """
    Compare the frozen contact candidate with the unchanged basic NN at the matched primary confirmation cutoff.

    Args:
        report (RefinementReport): Validated saved refinement report with independent confirmation metrics.
        output (Path): Existing or new study directory, with an unused confirmation plot filename.

    Returns:
        dict[str, str]: Plot filename and exact PNG digest.

    Raises:
        ValueError: If a required matched confirmation score is missing.
    """
    seconds = report.settings.primary_seconds
    rows = {row.method: row for row in report.metrics if row.phase == "confirmation" and row.seconds == seconds}
    if "candidate" not in rows or "direct-default" not in rows:
        raise ValueError("Refinement summary requires matched primary-cutoff confirmation metrics")
    chosen = (rows["direct-default"], rows["candidate"])
    figure, axes = create_figure(
        "Basic NN and contact confirmation",
        f"Did the frozen contact candidate improve matched, actually open forecasts at {seconds:g} seconds?",
        rows=2,
        columns=2,
        footer_lines=2,
    )
    fields = (
        ("brier", "Brier (neutral fallback)"),
        ("accuracy", "Accuracy"),
        ("available", "On-time forecasts"),
        ("elapsed_p95", "95th-percentile call time (seconds)"),
    )
    for axis, (field, label) in zip(axes, fields, strict=True):
        values = [getattr(row, field) for row in chosen]
        if any(value is None for value in values):
            raise ValueError("Refinement summary requires measured confirmation values")
        axis.bar(["Basic NN", "Contact"], values, color=(theme().colors[2], theme().colors[0]))
        axis.set(ylabel=label)
    figure.text(
        0.5,
        0.035,
        f"{report.decision.eligible} matched independent drops; qualification: "
        f"{'passed' if report.decision.qualifies else 'failed'}.\n"
        "Availability and latency include abstentions; the basic NN remains the packaged default.",
        ha="center",
        fontsize=8,
    )
    target = output / "refinement-confirmation.png"
    _LOGGER.info("Rendering retained contact confirmation for %d eligible drops", report.decision.eligible)
    return {target.name: save_figure(figure, target)}


def render_study_summaries(root: Path, output: Path) -> dict[str, object]:
    """
    Plot retained physical fits, neural timing and contact confirmation from exact saved reports.

    Args:
        root (Path): Existing organized study collection.
        output (Path): New staging root, separate from the retained input tree.

    Returns:
        dict[str, object]: Exact plot digests and explicit no-recomputation status.

    Raises:
        ValueError: If no supported retained report exists, or a selected source is symlinked.
    """
    artifacts: dict[str, str] = {}
    for study, filename, renderer in (
        ("physics", "physics-fit.json", _physics),
        ("neural-runtime", "neural-benchmark.json", _runtime),
    ):
        directory = root / study / "data"
        source = directory / filename
        if study == "neural-runtime" and not source.exists():
            sources = tuple(path for path in directory.glob("*.json") if path.name != "summary-plot-index.json")
            source = sources[0] if len(sources) == 1 else source
        if not source.exists():
            continue
        if source.is_symlink():
            raise ValueError("Summary sources must be regular owned files")
        target = output / study / f"{study}-summary.png"
        digest = renderer(source, target)
        artifacts[str(target.relative_to(output))] = digest
        evidence = output / study / "data"
        evidence.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, evidence / source.name)
        _write(
            evidence / "summary-plot-index.json",
            {
                "source_sha256": {source.name: hashlib.sha256(source.read_bytes()).hexdigest()},
                "runtime_sha256": source_digests(("visualization/summaries.py", "visualization/style.py")),
                "palette_sha256": theme().sha256,
                "artifacts": {f"../{target.name}": digest},
                "recomputed": False,
            },
        )
        _LOGGER.info("Rendered retained %s summary without new measurement or fitting", study)
    refinement = root / "hybrid-contact/data/refinement/refinement-report.json"
    if refinement.is_file():
        from bouncemarket.studies.hybrid.refinement import read_refinement_report

        report = read_refinement_report(refinement)
        artifacts.update(
            {f"hybrid-contact/{name}": digest for name, digest in render_refinement_summary(report, output / "hybrid-contact").items()}
        )
    if not artifacts:
        raise ValueError("No supported retained study summary report was found")
    return {"artifacts": artifacts, "recomputed": False}
