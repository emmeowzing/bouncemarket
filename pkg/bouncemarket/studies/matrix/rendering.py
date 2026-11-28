"""
Render complete saved accuracy/Brier matrices without fitting or collecting data.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cattrs
import numpy as np

from bouncemarket.storage import publish_bytes
from bouncemarket.studies.matrix.fitting import feature_variants
from bouncemarket.studies.matrix.storage import read_record
from bouncemarket.visualization.style import create_figure, save_figure, theme

if TYPE_CHECKING:
    from bouncemarket.studies.matrix.records import MatrixReport, MethodBinding, MethodScore

__all__ = ["render_matrix"]


def _retain(data: bytes, path: Path) -> str:
    """
    Publish or verify identical retry bytes without replacing an earlier artifact.

    Args:
        data (bytes): Final complete artifact bytes.
        path (Path): Owned output path.

    Returns:
        str: SHA-256 of the retained final bytes.

    Raises:
        ValueError: If a retry would replace different content or follow a symlink.
    """
    if path.is_symlink() or path.exists() and (path.stat().st_size != len(data) or path.read_bytes() != data):
        raise ValueError("Rendering would replace different evidence; choose a new presentation destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    return hashlib.sha256(data).hexdigest() if path.exists() else publish_bytes(data, path)


def _neural_index(report: MatrixReport) -> dict[tuple[int, int, str], MethodScore]:
    """
    Join frozen feature/architecture identities to their actual saved scores.

    Args:
        report (MatrixReport): Complete frozen-method score evidence.

    Returns:
        dict[tuple[int, int, str], MethodScore]: Scores indexed by seed, hidden depth and feature label.

    Raises:
        ValueError: If a neural method lacks the metadata required to place its cell.
    """
    scores = {score.key: score for score in report.scores}
    result = {}
    for method in report.frozen.methods:
        if method.category != "neural":
            continue
        if method.features is None or method.network is None or method.seed is None:
            raise ValueError("Neural matrix cells require their explicit feature, architecture and seed metadata")
        label = method.features.kind if method.features.kind == "position" else f"{method.features.kind}-{method.features.window}"
        result[method.seed, len(method.network.hidden_layers), label] = scores[method.key]
    return result


def _heatmap(report: MatrixReport, metric: Literal["accuracy", "brier_score"], path: Path) -> str:
    """
    Plot every feature/depth cell separately for each initialization replicate.

    Args:
        report (MatrixReport): Actual independent-drop results.
        metric (Literal["accuracy", "brier_score"]): Accuracy fraction or probability error.
        path (Path): New temporary PNG output.

    Returns:
        str: Exact saved PNG digest.
    """
    settings = report.manifest.settings
    index = _neural_index(report)
    features = [label for label, _ in feature_variants()]
    label = "Accuracy" if metric == "accuracy" else "Brier score"
    figure, axes = create_figure(
        f"{label} by neural depth and input method",
        f"How does hidden depth change later live {label.lower()} after fitting {len(report.frozen.training_ids)} real drops?",
        rows=len(settings.seeds),
        footer_lines=3,
    )
    palette = theme()
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    # Mix the cached brand colors with 70% white so numeric labels retain contrast across the complete scale.
    colors = [tuple(0.7 + 0.3 * component for component in to_rgb(color)) for color in palette.colors]
    color_map = LinearSegmentedColormap.from_list("matrix", colors if metric == "accuracy" else colors[::-1]).with_extremes(bad="#eeeeee")
    for axis, seed in zip(axes, settings.seeds, strict=True):
        values = np.full((len(features), len(settings.depths)), np.nan)
        for row, feature in enumerate(features):
            for column, depth in enumerate(settings.depths):
                score = index[seed, depth, feature]
                value = score.accuracy if metric == "accuracy" else score.brier_score
                if value is not None:
                    values[row, column] = value
                text = (f"{value:.1%}" if metric == "accuracy" else f"{value:.3f}") if value is not None else "n/a"
                axis.text(column, row, f"{text}\nn={score.scored_rounds}", ha="center", va="center", fontsize=8)
        mesh = axis.imshow(np.ma.masked_invalid(values), cmap=color_map, vmin=0, vmax=1, aspect="auto")
        axis.set_xticks(range(len(settings.depths)), [str(value) for value in settings.depths])
        axis.set_yticks(range(len(features)), features)
        axis.set(xlabel="Hidden layers (32 neurons each)" if settings.width == 32 else f"Hidden layers ({settings.width} neurons each)")
        axis.set_title(f"Initialization seed {seed}")
        axis.grid(False)
        figure.colorbar(mesh, ax=axis, label=label)
    figure.text(
        0.1,
        0.035,
        f"Same {len(report.decisions)} later drops in every panel; one common observed-open cutoff per drop.\n"
        "Seeds reuse those drops and do not increase the independent sample count. Missing forecasts retain explicit coverage.\n"
        "Wilson 95% intervals and every model specification are retained in accuracy-matrix.csv.",
        fontsize=9,
        color=palette.foreground,
    )
    return save_figure(figure, path)


def _csv(report: MatrixReport) -> bytes:
    """
    Export every variation and reference with sample counts, intervals and immutable model bindings.

    Args:
        report (MatrixReport): Complete saved result.

    Returns:
        bytes: UTF-8 CSV with one row per frozen method in declared order.
    """
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        (
            "method",
            "category",
            "features",
            "window",
            "hidden_layers",
            "seed",
            "layer_widths",
            "parameters",
            "scored_rounds",
            "total_rounds",
            "coverage",
            "accuracy",
            "accuracy_95_low",
            "accuracy_95_high",
            "brier_score",
            "all_method_common_rounds",
            "matched_accuracy",
            "matched_brier_score",
            "model",
            "model_sha256",
        )
    )
    scores = {score.key: score for score in report.scores}
    matched = {score.key: score for score in report.matched_scores}
    for method in report.frozen.methods:
        score, common = scores[method.key], matched[method.key]
        writer.writerow(
            (
                method.key,
                method.category,
                method.features.kind if method.features else "",
                method.features.window if method.features else "",
                len(method.network.hidden_layers) if method.network else "",
                method.seed,
                json.dumps(method.layer_widths) if method.layer_widths else "",
                method.parameter_count,
                score.scored_rounds,
                score.total_rounds,
                score.coverage,
                score.accuracy,
                score.accuracy_interval[0] if score.accuracy_interval else None,
                score.accuracy_interval[1] if score.accuracy_interval else None,
                score.brier_score,
                common.scored_rounds,
                common.accuracy,
                common.brier_score,
                method.model,
                method.source_sha256,
            )
        )
    return stream.getvalue().encode()


def _table_row(method: MethodBinding, score: MethodScore) -> str:
    """
    Format one factual independent-drop result for the generated study index.

    Args:
        method (MethodBinding): Frozen model identity and architecture.
        score (MethodScore): Its actual scored sample and metrics.

    Returns:
        str: One Markdown table row with explicit unavailable values.
    """
    accuracy = f"{score.accuracy:.1%}" if score.accuracy is not None else "n/a"
    if score.accuracy_interval is not None:
        accuracy += f" ({score.accuracy_interval[0]:.1%} to {score.accuracy_interval[1]:.1%})"
    brier = f"{score.brier_score:.4f}" if score.brier_score is not None else "n/a"
    depth = str(len(method.network.hidden_layers)) if method.network is not None else "-"
    seed = str(method.seed) if method.seed is not None else "-"
    return f"| `{method.key}` | {depth} | {seed} | {score.scored_rounds}/{score.total_rounds} | {accuracy} | {brier} |"


def _readme(report: MatrixReport) -> bytes:
    """
    Build a complete navigable study table without implying model selection or package replacement.

    Args:
        report (MatrixReport): Final source-bound matrix evidence.

    Returns:
        bytes: UTF-8 Markdown with standard generated-contents markers and all model rows.
    """
    scores = {score.key: score for score in report.scores}
    lines = [
        "# Neural depth and input-method matrix",
        "",
        f"Every learned method fitted the same {len(report.frozen.training_ids)} independent real drops before the later "
        f"{len(report.decisions)}-drop live cohort. Hidden width was {report.manifest.settings.width}; the binary head has one logit.",
        "",
        "<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->",
        "",
        "- [Figures and records](#figures-and-records)",
        "- [Every method](#every-method)",
        "- [Interpretation](#interpretation)",
        "",
        "<!-- mdformat-toc end -->",
        "",
        "## Figures and records",
        "",
        "- [Accuracy by depth, input method and seed](depth-accuracy.png)",
        "- [Brier score by depth, input method and seed](depth-brier.png)",
        "- [Complete matrix CSV](accuracy-matrix.csv)",
        "- [Saved method bindings, source digests and decisions](data/matrix-report.json)",
        "",
        "## Every method",
        "",
        "| Method | Hidden layers | Seed | Scored drops | Accuracy (95% interval) | Brier score |",
        "| --- | --- | --- | --- | --- | --- |",
        *[_table_row(method, scores[method.key]) for method in report.frozen.methods],
        "",
        "## Interpretation",
        "",
        report.scope,
        "",
        f"All-method matched coverage: {len(report.common_round_ids)}/{len(report.decisions)} drops. "
        "The CSV retains that separate matched comparison alongside each method's available-cohort score.",
        "",
        "Each initialization seed is a training replicate on the same live cohort. The per-seed Wilson intervals describe independent "
        "drops, not additional independent observations from repeated training. The packaged default model remains unchanged.",
        "",
    ]
    return "\n".join(lines).encode()


def render_matrix(report: MatrixReport, output: Path) -> dict[str, str]:
    """
    Render saved evidence into a new or byte-identical presentation destination.

    Args:
        report (MatrixReport): Completed matrix measurements, without any training or network effects.
        output (Path): New destination or identical interrupted rendering to reconcile.

    Returns:
        dict[str, str]: Exact final artifact digests, including every variation in CSV and Markdown.

    Raises:
        ValueError: If existing output bytes differ from the requested rendering.
    """
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    report_path = output / "data/matrix-report.json"
    if report_path.exists():
        from bouncemarket.studies.matrix.records import MatrixReport

        if read_record(report_path, MatrixReport) != report:
            raise ValueError("Rendering must preserve the original saved score evidence")
        report_bytes = report_path.read_bytes()
    else:
        report_bytes = json.dumps(cattrs.unstructure(report), indent=2, allow_nan=False).encode() + b"\n"
    artifacts["data/matrix-report.json"] = _retain(report_bytes, report_path)
    jobs: tuple[tuple[str, Literal["accuracy", "brier_score"]], ...] = (
        ("depth-accuracy.png", "accuracy"),
        ("depth-brier.png", "brier_score"),
    )
    with tempfile.TemporaryDirectory(prefix="bouncemarket-matrix-render-") as temporary:
        for name, metric in jobs:
            path = Path(temporary) / name
            _heatmap(report, metric, path)
            artifacts[name] = _retain(path.read_bytes(), output / name)
    artifacts["accuracy-matrix.csv"] = _retain(_csv(report), output / "accuracy-matrix.csv")
    artifacts["README.md"] = _retain(_readme(report), output / "README.md")
    receipt = {
        "format": "architecture-matrix-artifacts/1",
        "report_sha256": artifacts["data/matrix-report.json"],
        "palette_sha256": theme().sha256,
        "renderer_sources": {
            name: hashlib.sha256(files("bouncemarket").joinpath(name).read_bytes()).hexdigest()
            for name in ("studies/matrix/rendering.py", "visualization/style.py", "assets/palette.json")
        },
        "heatmap_palette": "cached brand colors mixed with 70% white for readable numeric annotations",
        "artifacts": artifacts,
    }
    _retain(json.dumps(receipt, indent=2, allow_nan=False).encode() + b"\n", output / "data/matrix-artifacts.json")
    return artifacts
