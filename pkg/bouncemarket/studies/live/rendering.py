"""
Render already-scored live evidence without owning prediction or settlement state.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

from bouncemarket.learning.fingerprints import MOTION_FINGERPRINT_CONTRACT
from bouncemarket.studies.brier.alignment import time_decomposition
from bouncemarket.studies.brier.records import ForecastSeries, ScoredForecast
from bouncemarket.studies.brier.rendering import render_brier_study
from bouncemarket.studies.live.records import LiveEvaluation
from bouncemarket.studies.models.metrics import DEPTH_THRESHOLDS
from bouncemarket.studies.models.records import DepthPrediction
from bouncemarket.studies.models.uncertainty import depth_bounds, trace_uncertainty
from bouncemarket.studies.uncertainty import CalibrationObservation, calibration_band
from bouncemarket.visualization.style import create_figure, save_figure, theme
from bouncemarket.visualization.uncertainty import draw_probability_bands

if TYPE_CHECKING:
    from bouncemarket.learning.network import PathClassifier
    from bouncemarket.learning.uncertainty import ProbabilityBounds

__all__ = ["render_live_study"]


def render_live_study(
    evaluation: LiveEvaluation,
    output: Path,
    *,
    label: str = "NN",
    model: PathClassifier | None = None,
    training_contract: str = "unavailable",
) -> dict[str, str]:
    """
    Plot the fixed live cohort's actual probabilities, depth scores, and Brier terms.

    Args:
        evaluation (LiveEvaluation): Previously computed unseen selections and measurements.
        output (Path): Owned session directory for new figure artifacts.
        label (str): Fixed method identity used in figure titles and Brier labels.
        model (PathClassifier | None): Exact original NN for optional retrospective rounding sensitivity; None retains unknown bounds.
        training_contract (str): Retained training-motion exclusion contract; unknown/legacy binding leaves calibration unavailable.

    Returns:
        dict[str, str]: Direct live figure filenames and digests; empty without scored observations.

    Raises:
        ValueError: If supplied model replay does not reproduce the original committed probabilities.
    """
    selected = evaluation.predictions
    unseen = evaluation.eligible
    scores = evaluation.by_depth
    if not selected:
        return {}
    forecasts = tuple(
        ScoredForecast(
            item.round_id,
            item.point.frame,
            item.point.seconds,
            item.point.probability_right,
            int(unseen[item.round_id].outcome == "right"),
        )
        for item in selected
    )
    brier = time_decomposition((ForecastSeries(f"Committed live {label}", forecasts, "online_committed"),))
    render_brier_study(brier, output / "brier")
    palette = theme()
    reference = tuple(
        CalibrationObservation(
            item.round_id, item.point.frame, item.point.depth, item.point.probability_right, unseen[item.round_id].outcome == "right"
        )
        for item in selected
        if training_contract in {MOTION_FINGERPRINT_CONTRACT, "not-fitted"}
    )
    uncertainty_rows: dict[str, object] = {}
    figure, axes = create_figure(
        f"{label} decisions during live drops",
        "What did the fixed method predict before each live market result arrived?",
        rows=min(3, len(unseen)),
    )

    # Figure creation configures the owned cache before importing Matplotlib helpers.
    from matplotlib.ticker import FormatStrFormatter

    for index, (axis, (key, trajectory)) in enumerate(zip(axes, list(unseen.items())[:3], strict=True)):
        trace_points = [item.point for item in selected if item.round_id == key]
        times = tuple(item.seconds for item in trace_points)
        calibration = calibration_band(reference, tuple(trace_points), exclude_round=key)
        rounding: tuple[ProbabilityBounds, ...] = ()
        if model is not None:
            evidence = trace_uncertainty(model, trajectory, tuple(trace_points), reference)
            if any(
                abs(bound.probability_right - point.probability_right) > 1e-6
                for bound, point in zip(evidence.rounding, trace_points, strict=True)
            ):
                raise ValueError("Rounding sensitivity requires the exact original live classifier")
            rounding = evidence.rounding
        draw_probability_bands(axis, times, rounding, calibration)
        uncertainty_rows[key] = {"rounding": cattrs.unstructure(rounding), "calibration": cattrs.unstructure(calibration)}
        axis.plot(
            [item.seconds for item in trace_points],
            [item.probability_right for item in trace_points],
            color=palette.colors[index % 3],
            label=f"Live drop {index + 1}",
        )
        axis.axhline(0.5, color=palette.foreground, linestyle=":", label="Decision threshold")
        axis.axhline(
            float(trajectory.outcome == "right"),
            color=palette.colors[1],
            linestyle="--",
            label=f"Published result: {trajectory.outcome}",
        )
        axis.set(xlabel="Round time (seconds)", ylabel="P(right)", ylim=(-0.04, 1.04))
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        axis.legend(fontsize=8)
    artifacts = {"live-confidence.png": save_figure(figure, output / "live-confidence.png")}
    depth_figure, depth_axes = create_figure(
        f"Live {label} accuracy versus depth", "How early were these unseen live outcomes predicted correctly?", rows=2
    )
    depth_observations = []
    for depth in DEPTH_THRESHOLDS:
        for key in unseen:
            first = next((item for item in selected if item.round_id == key and item.point.depth >= depth), None)
            if first is not None:
                depth_observations.append(DepthPrediction(key, depth, first.point.probability_right, unseen[key].outcome == "right"))
    intervals = depth_bounds(tuple(depth_observations))
    for axis, attribute in zip(depth_axes, ("accuracy", "brier_score"), strict=True):
        band = [getattr(item, attribute) for item in intervals]
        axis.fill_between(
            [item.depth for item in intervals],
            [item.lower if item.lower is not None else float("nan") for item in band],
            [item.upper if item.upper is not None else float("nan") for item in band],
            color=palette.colors[0],
            alpha=0.18,
            label="Pointwise 95% independent-drop interval",
        )
        axis.plot([score.depth for score in scores], [getattr(score, attribute) for score in scores], marker="o", color=palette.colors[0])
        axis.set(
            xlabel="First received prediction at or beyond depth / floor depth",
            ylabel=attribute.replace("_", " "),
            ylim=(-0.04, 1.04),
        )
        axis.legend(fontsize=8)
    artifacts["live-accuracy-depth.png"] = save_figure(depth_figure, output / "live-accuracy-depth.png")
    evidence_path = output / "live-uncertainty.json"
    with evidence_path.open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "traces": uncertainty_rows,
                "training_motion_contract": training_contract,
                "depth_intervals": cattrs.unstructure(intervals),
                "scope": "Point forecasts remain the original online commitments. Calibration bands are retrospective held-out "
                "outcome-frequency intervals with the plotted drop excluded, not originally issued probabilities or trading bounds. "
                "Rounding sensitivity is unavailable without the exact original fixed NN. Accuracy intervals are exact binomial; "
                "Brier intervals use 1000 seeded independent-drop bootstrap replicates. Intervals are pointwise. "
                "Legacy or unavailable training-motion bindings leave calibration unassessed.",
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")
    artifacts[evidence_path.name] = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    return artifacts
