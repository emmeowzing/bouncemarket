"""
Study symmetric lower-corner reversals and price-aware decision revisions from public evidence.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
from attrs import frozen

from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.studies.live.market import MarketQuote
from bouncemarket.studies.models.metrics import probability_trace
from bouncemarket.studies.models.records import ProbabilityPoint
from bouncemarket.studies.models.uncertainty import calibration_reference, trace_uncertainty
from bouncemarket.studies.uncertainty import binomial_interval
from bouncemarket.visualization.provenance import source_digests
from bouncemarket.visualization.style import create_figure, save_figure, theme
from bouncemarket.visualization.uncertainty import draw_probability_bands

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["CornerVisit", "corner_visits", "render_corner_study"]


@frozen
class CornerVisit:
    """
    Classify one independent drop's visit to either symmetric lower-side region.

    Attributes:
        round_id (str): Independent stored drop.
        approach_side (str): Left or right side visited.
        first_frame (int): First observed frame in that region.
        outcome (str): Later independently published result.
        reversed (bool): Result opposite the visited side.
        below_divider (bool): Whether the visit was already below the divider start.
    """

    round_id: str
    approach_side: str
    first_frame: int
    outcome: str
    reversed: bool
    below_divider: bool


def corner_visits(rounds: tuple[Trajectory, ...], *, side_fraction: float = 0.65, depth_fraction: float = 0.65) -> tuple[CornerVisit, ...]:
    """
    Apply identical geometric thresholds to left and right without inventing tail probabilities.

    Args:
        rounds (tuple[Trajectory, ...]): Complete independent measured examples.
        side_fraction (float): Right-region lower x fraction, mirrored for the left region, greater than one half through one.
        depth_fraction (float): Minimum downward board fraction, greater than zero through one.

    Returns:
        tuple[CornerVisit, ...]: At most one visit per side and drop, with eventual reversal explicit.

    Raises:
        ValueError: If geometry thresholds or round completion are invalid.
    """
    if not 0.5 < side_fraction <= 1 or not 0 < depth_fraction <= 1 or any(not item.complete for item in rounds):
        raise ValueError("Use complete drops and symmetric finite side/depth fractions")
    visits = []
    for trajectory in rounds:
        for side in ("left", "right"):
            selected = [
                sample
                for sample in trajectory.samples
                if sample.y >= trajectory.board.height * depth_fraction
                and (
                    sample.x >= trajectory.board.width * side_fraction
                    if side == "right"
                    else sample.x <= trajectory.board.width * (1 - side_fraction)
                )
            ]
            if selected and trajectory.outcome is not None:
                visits.append(
                    CornerVisit(
                        trajectory.round_id,
                        side,
                        selected[0].frame,
                        trajectory.outcome,
                        trajectory.outcome != side,
                        selected[0].y > trajectory.board.last_row_y,
                    )
                )
    return tuple(visits)


def _quotes(path: Path | None) -> tuple[MarketQuote, ...]:
    """
    Load only pre-settlement quote events from the owned public audit log.

    Args:
        path (Path | None): Optional actual quote collection.

    Returns:
        tuple[MarketQuote, ...]: Committed causal forecasts and executable costs; empty when no quotes were collected.

    Raises:
        ValueError: If a prediction occurs after its recorded settlement.
    """
    if path is None:
        return ()
    result = []
    settled = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "settlement":
                settled.add(event["round_id"])
            elif event["event"] == "quote_forecast":
                quote = cattrs.structure(event["quote"], MarketQuote)
                if quote.round_id in settled:
                    raise ValueError("Quote forecast was recorded after settlement")
                result.append(quote)
    return tuple(result)


def render_corner_study(
    rounds: tuple[Trajectory, ...],
    model_path: Path,
    output: Path,
    *,
    quotes_path: Path | None = None,
    side_fraction: float = 0.65,
    depth_fraction: float = 0.65,
    hypothetical_cost: float = 0.01,
) -> dict[str, object]:
    """
    Render symmetric reversal evidence, causal model changes and actual quote eligibility.

    Args:
        rounds (tuple[Trajectory, ...]): Explicit stored acquisition cohorts, never used to refit this study's model.
        model_path (Path): Safe neural model fixed before quote collection.
        output (Path): New named study; plots remain direct children and reports live in data/.
        quotes_path (Path | None): Optional committed public quote audit.
        side_fraction (float): Mirrored side-region threshold.
        depth_fraction (float): Lower-region threshold.
        hypothetical_cost (float): Explicit cheap-share scenario for records without historical quotes.

    Returns:
        dict[str, object]: Independent counts, selected cases, quote/decision changes and interpretation limits.

    Raises:
        ValueError: If scenario costs, output ownership or geometric thresholds are invalid.
    """
    if not 0 < hypothetical_cost < 1 or (output / "data/corner-study.json").exists():
        raise ValueError("Use a zero-to-one hypothetical cost and an unused corner-study report")
    output.mkdir(parents=True, exist_ok=True)
    (output / "data").mkdir(exist_ok=True)
    visits = corner_visits(rounds, side_fraction=side_fraction, depth_fraction=depth_fraction)
    model, training_ids = load_model(model_path)
    reference = calibration_reference(model, training_ids, rounds)
    quotes = _quotes(quotes_path)
    mapping = {item.round_id: item for item in rounds}
    artifacts = {}
    figure, axes = create_figure(
        "Lower-corner reversals on both sides", "How often does a lower-side visit settle in the opposite bucket?", columns=2
    )
    counts = {}
    for axis, side in zip(axes, ("left", "right"), strict=True):
        selected = [item for item in visits if item.approach_side == side]
        reverse = sum(item.reversed for item in selected)
        counts[side] = {
            "visited_rounds": len(selected),
            "opposite_outcome_rounds": reverse,
            "empirical_reversal_fraction": reverse / len(selected) if selected else None,
        }
        intervals = tuple(binomial_interval(value, len(selected)) for value in (len(selected) - reverse, reverse))
        counts[side]["reversal_interval"] = cattrs.unstructure(intervals[1])
        if selected:
            outcome_fractions = [(len(selected) - reverse) / len(selected), reverse / len(selected)]
            axis.bar(["Same side", "Opposite side"], outcome_fractions, color=[theme().colors[2], theme().colors[0]])
            for location, fraction, interval in zip((0, 1), outcome_fractions, intervals, strict=True):
                if interval.lower is not None and interval.upper is not None:
                    axis.errorbar(
                        location,
                        fraction,
                        yerr=[[fraction - interval.lower], [interval.upper - fraction]],
                        color=theme().foreground,
                        capsize=4,
                        fmt="none",
                    )
        else:
            axis.text(0.5, 0.5, "No visits; interval unavailable", ha="center", transform=axis.transAxes)
        axis.set(title=f"Approached lower {side}; n={len(selected)}", ylabel="Fraction; exact binomial 95% interval", ylim=(0, 1))
    artifacts["corner-outcomes.png"] = save_figure(figure, output / "corner-outcomes.png")
    # Keep threshold sensitivity visible instead of treating a broad lower-side region as an extreme corner.
    side_thresholds, depth_thresholds = (0.65, 0.75, 0.85), (0.65, 0.8, 0.9)
    sensitivity = []
    figure, axes = create_figure(
        "How extreme is the corner?", "Do reversal counts persist when the symmetric regions become narrower and deeper?", columns=2
    )
    for axis, side in zip(axes, ("left", "right"), strict=True):
        fractions: list[list[float]] = []
        for row, depth in enumerate(depth_thresholds):
            fractions.append([])
            for column, width in enumerate(side_thresholds):
                selected_visits = [
                    item for item in corner_visits(rounds, side_fraction=width, depth_fraction=depth) if item.approach_side == side
                ]
                reversals = sum(item.reversed for item in selected_visits)
                fractions[-1].append(reversals / len(selected_visits) if selected_visits else 0)
                interval = binomial_interval(reversals, len(selected_visits))
                interval_text = (
                    f"95% [{interval.lower:.2f}, {interval.upper:.2f}]"
                    if interval.lower is not None and interval.upper is not None
                    else "Interval unavailable"
                )
                axis.text(
                    column,
                    row,
                    f"{reversals}/{len(selected_visits)}\n{interval_text}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=theme().foreground,
                )
                sensitivity.append(
                    {
                        "side": side,
                        "side_fraction": width,
                        "depth_fraction": depth,
                        "visited_rounds": len(selected_visits),
                        "opposite_outcome_rounds": reversals,
                        "reversal_interval": cattrs.unstructure(interval),
                    }
                )
        axis.imshow(fractions, origin="lower", vmin=0, vmax=1, cmap="YlOrRd", alpha=0.55, aspect="auto")
        axis.set_xticks(range(len(side_thresholds)), [str(value) for value in side_thresholds])
        axis.set_yticks(range(len(depth_thresholds)), [str(value) for value in depth_thresholds])
        axis.set(
            title=f"Lower {side}: opposite / visits", xlabel="Right threshold fraction, mirrored for left", ylabel="Minimum depth fraction"
        )
    artifacts["corner-sensitivity.png"] = save_figure(figure, output / "corner-sensitivity.png")
    cases = []
    for index, visit in enumerate((item for item in visits if item.reversed), start=1):
        trajectory = mapping[visit.round_id]
        points = probability_trace(model, trajectory, every=3)
        uncertainty = trace_uncertainty(model, trajectory, points, reference)
        figure, axes = create_figure(
            "A lower-side visit that reversed", "What could the model know before this drop settled on the other side?", rows=3
        )
        axes[0].plot([sample.x for sample in trajectory.samples], [sample.y for sample in trajectory.samples], color=theme().colors[0])
        contact = trajectory.samples[visit.first_frame]
        axes[0].scatter([contact.x], [contact.y], color=theme().colors[2], label="First corner-region entry")
        axes[0].set(xlim=(0, trajectory.board.width), ylim=(trajectory.board.height, 0), xlabel="x (pixels)", ylabel="y (pixels)")
        axes[0].legend(fontsize=8)
        times = tuple(point.seconds for point in points)
        opposite = [point.probability_right if visit.outcome == "right" else 1 - point.probability_right for point in points]
        draw_probability_bands(axes[1], times, uncertainty.rounding, uncertainty.calibration, flip=visit.outcome == "left")
        axes[1].plot(times, opposite, color=theme().colors[0], label=f"P({visit.outcome}), causal fixed NN")
        axes[1].axvline(visit.first_frame / trajectory.fps, color=theme().colors[2], linestyle=":", label="First lower-side entry")
        axes[1].set(ylim=(0, 1), xlabel="Time since launch (seconds)", ylabel="Opposite-side probability")
        axes[1].legend(fontsize=8)
        axes[2].plot(
            times,
            [probability - hypothetical_cost for probability in opposite],
            color=theme().colors[0],
            label=f"Hypothetical predicted net value, cost={hypothetical_cost:.2f}",
        )
        draw_probability_bands(
            axes[2],
            times,
            uncertainty.rounding,
            uncertainty.calibration,
            flip=visit.outcome == "left",
            costs=(hypothetical_cost,) * len(times),
        )
        axes[2].axhline(0, color=theme().foreground, linestyle=":")
        axes[2].set(xlabel="Time since launch (seconds)", ylabel="Predicted points per share")
        axes[2].legend(fontsize=8)
        name = f"case-{index:03d}.png"
        artifacts[name] = save_figure(figure, output / name)
        trained = trajectory.round_id in training_ids or motion_fingerprint(trajectory) in model.training_fingerprints
        cases.append(
            {
                "visit": cattrs.unstructure(visit),
                "model_scope": "training resubstitution" if trained else "unseen retrospective replay",
                "forecast_points": cattrs.unstructure(points),
                "uncertainty": cattrs.unstructure(uncertainty),
                "plot": f"../{name}",
            }
        )
    changes = []
    quote_uncertainty: dict[str, object] = {}
    for key in dict.fromkeys(quote.round_id for quote in quotes):
        round_quotes = [quote for quote in quotes if quote.round_id == key]
        open_quotes = [
            quote for quote in round_quotes if quote.betting_open and quote.left_cost is not None and quote.right_cost is not None
        ]
        revisions = sum(left.pick != right.pick for left, right in zip(open_quotes, open_quotes[1:], strict=False))
        changes.append(
            {
                "round_id": key,
                "complete_round": key in mapping,
                "quotes": len(round_quotes),
                "actionable_quotes": len(open_quotes),
                "decision_revisions_while_open": revisions,
            }
        )
    if quotes:
        figure, axes = create_figure(
            "Live prices and changing decisions",
            "Did fixed-model probabilities exceed actual one-share costs while betting stayed open?",
            rows=2,
        )
        for key in list(dict.fromkeys(quote.round_id for quote in quotes))[:3]:
            round_quotes = [quote for quote in quotes if quote.round_id == key]
            for axis, side in zip(axes, ("left", "right"), strict=True):
                actual = [
                    quote
                    for quote in round_quotes
                    if quote.betting_open and (quote.left_cost if side == "left" else quote.right_cost) is not None
                ]
                values = []
                for quote in actual:
                    cost = quote.left_cost if side == "left" else quote.right_cost
                    if cost is not None:
                        probability = 1 - quote.probability_right if side == "left" else quote.probability_right
                        values.append(probability - cost)
                axis.plot(
                    [quote.seconds for quote in actual],
                    values,
                    label=f"Live drop {list(dict.fromkeys(q.round_id for q in quotes)).index(key) + 1}",
                )
                quote_trajectory = mapping.get(key)
                evidence = None
                if quote_trajectory is not None and all(2 <= quote.frame < len(quote_trajectory.samples) for quote in actual):
                    points = tuple(
                        ProbabilityPoint(
                            quote.frame,
                            quote.seconds,
                            quote_trajectory.samples[quote.frame].y / (quote_trajectory.board.height - quote_trajectory.board.ball_r),
                            quote.probability_right,
                        )
                        for quote in actual
                    )
                    candidate = trace_uncertainty(model, quote_trajectory, points, reference)
                    if all(
                        abs(bound.probability_right - quote.probability_right) <= 1e-7
                        for bound, quote in zip(candidate.rounding, actual, strict=True)
                    ):
                        evidence = candidate
                        costs = tuple(
                            cost
                            for quote in actual
                            for cost in (quote.left_cost if side == "left" else quote.right_cost,)
                            if cost is not None
                        )
                        draw_probability_bands(
                            axis,
                            tuple(quote.seconds for quote in actual),
                            evidence.rounding,
                            evidence.calibration,
                            flip=side == "left",
                            costs=costs,
                        )
                quote_uncertainty[f"{key}/{side}"] = (
                    {"status": "retrospective replay reproduces committed probabilities", "evidence": cattrs.unstructure(evidence)}
                    if evidence is not None
                    else {"status": "unavailable: complete prefix or matching fixed-model probability absent"}
                )
                if evidence is None:
                    axis.plot([], [], color=theme().foreground, linestyle=":", label="Bounds unavailable for unmatched/partial evidence")
                axis.axhline(0, color=theme().foreground, linestyle=":")
                axis.set(xlabel="Time since launch (seconds)", ylabel=f"P({side}) minus actual cost")
                axis.legend(fontsize=8)
        artifacts["live-decision-edges.png"] = save_figure(figure, output / "live-decision-edges.png")
    report: dict[str, object] = {
        "independent_rounds": len(rounds),
        "thresholds": {"side_fraction": side_fraction, "depth_fraction": depth_fraction},
        "symmetric_counts": counts,
        "threshold_sensitivity": sensitivity,
        "cases": cases,
        "live_quote_rounds": len(changes),
        "complete_live_quote_rounds": sum(key in mapping for key in dict.fromkeys(quote.round_id for quote in quotes)),
        "live_quote_decisions": changes,
        "hypothetical_cost": hypothetical_cost,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "round_sha256": {
            item.round_id: hashlib.sha256(json.dumps(cattrs.unstructure(item), sort_keys=True, allow_nan=False).encode()).hexdigest()
            for item in rounds
        },
        "quote_sha256": hashlib.sha256(quotes_path.read_bytes()).hexdigest() if quotes_path is not None else None,
        "quote_uncertainty": quote_uncertainty,
        "renderer_inputs": source_digests(
            (
                "studies/corners.py",
                "studies/models/uncertainty.py",
                "learning/uncertainty.py",
                "studies/uncertainty.py",
                "visualization/uncertainty.py",
                "visualization/style.py",
            )
        ),
        "uncertainty": {
            "quantization_pixels": 0.1,
            "rounding": "Conditional fixed-NN input box; each recorded coordinate varies by +/- 0.05 pixels.",
            "calibration": "Retrospective exact binomial 95% intervals for held-out right-outcome frequency in fixed tenth-depth "
            "and tenth-probability strata. One first observation per independent drop/depth band; training and plotted drops excluded. "
            "Not a per-drop probability guarantee, parameter confidence interval or an originally issued trading bound.",
            "missing": "Unobserved calibration strata are hatched rather than assigned zero uncertainty.",
            "calibration_rounds": len({item.round_id for item in reference}),
        },
        "artifacts": {f"../{key}": value for key, value in artifacts.items()},
        "decision_rule": "Assuming a winning share pays one point, predicted net value is P(side) minus executable one-share cost. "
        "A point estimate is not a calibrated lower bound. Closed markets, missing costs and nonpositive values abstain.",
        "limits": "Historical prices were not captured and are not reconstructed. "
        "Cheap opposite-side shares do not by themselves establish value. "
        "Rare-event counts and fixed-model errors remain visible; no orders or trading returns are claimed.",
    }
    with (output / "data/corner-study.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    logging.info("Studied %d independent drops and %d committed live quote rounds symmetrically", len(rounds), len(changes))
    return report
