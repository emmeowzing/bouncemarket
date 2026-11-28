"""
Decompose binary forecast error at matched causal times across independent drops.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
from bisect import bisect_right
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import cattrs
from attrs import frozen

from bouncemarket.figures import create_figure, save_figure, theme

__all__ = [
    "BrierComponents",
    "BrierCurve",
    "BrierPoint",
    "BrierStudy",
    "ForecastSeries",
    "ScoredForecast",
    "decompose_brier",
    "render_brier_study",
    "time_decomposition",
]

_LOGGER = logging.getLogger(__name__)
_REFERENCE = "https://doi.org/10.1175/2007WAF2006116.1"


@frozen
class ScoredForecast:
    """
    Bind one issued probability to its independent drop and eventual binary result.

    Attributes:
        round_id (str): Collector-owned identity, distinct from a player credential.
        frame (int): Last observed frame admitted to this forecast.
        seconds (float): Observed motion time since launch, in seconds.
        probability_right (float): Original unrounded probability of landing right.
        outcome (int): Published result, one for right and zero for left.
    """

    round_id: str
    frame: int
    seconds: float
    probability_right: float
    outcome: int

    def __attrs_post_init__(self) -> None:
        """
        Reject coercible nonnumbers and unsupported forecast coordinates.

        Returns:
            None: All fields satisfy the binary scoring contract.

        Raises:
            ValueError: If the identity, frame, time, probability, or result is invalid.
        """
        if (
            not isinstance(self.round_id, str)
            or not 1 <= len(self.round_id) <= 256
            or type(self.frame) is not int
            or self.frame < 0
            or type(self.seconds) not in (int, float)
            or not math.isfinite(self.seconds)
            or self.seconds < 0
            or type(self.probability_right) not in (int, float)
            or not math.isfinite(self.probability_right)
            or not 0 <= self.probability_right <= 1
            or type(self.outcome) is not int
            or self.outcome not in (0, 1)
        ):
            raise ValueError("Use a nonempty round identity, finite nonnegative coordinates, and actual binary forecast numbers")


@frozen
class ForecastSeries:
    """
    Keep one fixed method's forecasts and their evaluation provenance together.

    Attributes:
        label (str): Short method name used consistently across the three panels.
        forecasts (tuple[ScoredForecast, ...]): Settled forecasts; repeated prefixes remain within their original drop.
        mode (str): Whether the probabilities were committed online or replayed retrospectively.
    """

    label: str
    forecasts: tuple[ScoredForecast, ...]
    mode: str


@frozen
class BrierComponents:
    """
    Retain the exact empirical Murphy decomposition and its sample support.

    Attributes:
        rounds (int): Independent outcomes, with one forecast per drop.
        probability_groups (int): Distinct issued or explicitly rounded probabilities.
        singleton_groups (int): Probability groups supported by only one outcome.
        reliability (float): Weighted squared calibration error; smaller is better.
        resolution (float): Between-group outcome variance; larger reduces the score.
        uncertainty (float): Outcome base rate multiplied by one minus that rate.
        brier_score (float): Score of the probabilities actually decomposed.
        raw_brier_score (float): Score of the original probabilities before optional rounding.
    """

    rounds: int
    probability_groups: int
    singleton_groups: int
    reliability: float
    resolution: float
    uncertainty: float
    brier_score: float
    raw_brier_score: float


@frozen
class BrierPoint:
    """
    Retain one matched-time cross section without counting prefixes as new drops.

    Attributes:
        seconds (float): Shared observed motion-time cutoff after launch.
        components (BrierComponents): Exact terms for the common drop cohort.
        selected_frames (tuple[int, ...]): Actual forecast frames in the study's round order.
        maximum_age_seconds (float): Largest elapsed gap from a selected forecast to this cutoff.
    """

    seconds: float
    components: BrierComponents
    selected_frames: tuple[int, ...]
    maximum_age_seconds: float


@frozen
class BrierCurve:
    """
    Preserve a method's measurements and immutable forecast-content binding.

    Attributes:
        label (str): Method label.
        mode (str): Online commitment or retrospective replay provenance.
        forecast_sha256 (str): Digest of canonical scored forecast records.
        points (tuple[BrierPoint, ...]): Shared-time empirical decompositions.
    """

    label: str
    mode: str
    forecast_sha256: str
    points: tuple[BrierPoint, ...]


@frozen
class BrierStudy:
    """
    Own the common cohort, alignment rule, and every method's decomposition.

    Attributes:
        round_ids (tuple[str, ...]): Same ordered independent drops used by every method and time point.
        probability_decimals (int | None): None preserves issued probabilities; otherwise decomposes rounded probabilities.
        time_step (float): Requested spacing between shared motion-time checkpoints.
        curves (tuple[BrierCurve, ...]): Per-method measurements with identical cutoffs and labels.
        missing_reason (str | None): Explanation for an empty shared cohort or time interval.
    """

    round_ids: tuple[str, ...]
    probability_decimals: int | None
    time_step: float
    curves: tuple[BrierCurve, ...]
    missing_reason: str | None = None


@frozen
class BrierReport:
    """
    Bind the named measurements to their mathematical and artifact provenance.

    Attributes:
        study (BrierStudy): Matched empirical measurements and actual frame selections.
        identity (str): Sign convention used for reconstruction.
        grouping (str): Exact issued-probability or explicitly rounded scoring rule.
        alignment (str): Causal fixed-cohort time selection rule.
        interpretation (str): Small-sample and singleton-group interpretation limits.
        reference (str): Primary methodological reference.
        source_sha256 (tuple[str, ...]): Input report/model bytes or canonical dataset fingerprints.
        renderer_inputs (dict[str, str]): Named source/helper/palette digests.
        artifacts (dict[str, str]): Generated image names and their byte digests.
    """

    study: BrierStudy
    identity: str
    grouping: str
    alignment: str
    interpretation: str
    reference: str
    source_sha256: tuple[str, ...]
    renderer_inputs: dict[str, str]
    artifacts: dict[str, str]


def decompose_brier(forecasts: tuple[ScoredForecast, ...], *, probability_decimals: int | None = None) -> BrierComponents:
    """
    Calculate BS = reliability - resolution + uncertainty using equal-probability groups.

    Args:
        forecasts (tuple[ScoredForecast, ...]): One forecast per independently settled drop at one cutoff.
        probability_decimals (int | None): Optional zero-to-six decimal rounding applied before grouping and scoring.

    Returns:
        BrierComponents: Exact finite-sample terms, original score, and probability-group counts.

    Raises:
        ValueError: If evidence is empty, round identities repeat, or rounding is invalid.
    """
    if not forecasts or len({item.round_id for item in forecasts}) != len(forecasts):
        raise ValueError("Decomposition requires one forecast per independent drop and at least one drop")
    if probability_decimals is not None and (type(probability_decimals) is not int or not 0 <= probability_decimals <= 6):
        raise ValueError("Probability decimals must be omitted or an integer from zero through six")

    # Equal issued probabilities make the three-term identity exact. Optional
    # rounding changes the scored forecast explicitly, rather than hiding bin residuals.
    groups: dict[float, list[int]] = defaultdict(list)
    probabilities = []
    for item in forecasts:
        probability = item.probability_right if probability_decimals is None else round(item.probability_right, probability_decimals)
        probabilities.append(probability)
        groups[probability].append(item.outcome)
    count = len(forecasts)
    base_rate = math.fsum(item.outcome for item in forecasts) / count
    reliability = math.fsum(len(values) * (probability - math.fsum(values) / len(values)) ** 2 for probability, values in groups.items())
    resolution = math.fsum(len(values) * (math.fsum(values) / len(values) - base_rate) ** 2 for values in groups.values())
    return BrierComponents(
        count,
        len(groups),
        sum(len(values) == 1 for values in groups.values()),
        reliability / count,
        resolution / count,
        base_rate * (1 - base_rate),
        math.fsum((probability - item.outcome) ** 2 for probability, item in zip(probabilities, forecasts, strict=True)) / count,
        math.fsum((item.probability_right - item.outcome) ** 2 for item in forecasts) / count,
    )


def time_decomposition(
    series: tuple[ForecastSeries, ...], *, time_step: float = 0.25, probability_decimals: int | None = None
) -> BrierStudy:
    """
    Compare the latest available forecast per drop over a fixed shared cohort and interval.

    Args:
        series (tuple[ForecastSeries, ...]): Fixed methods with settled prefix forecasts.
        time_step (float): Finite positive checkpoint spacing; output is bounded to ten thousand checkpoints.
        probability_decimals (int | None): Optional explicit rounding before decomposition.

    Returns:
        BrierStudy: Matched causal curves, or an explicit empty-cohort/interval result.

    Raises:
        ValueError: If labels, forecast ordering/results, spacing, or checkpoint count are invalid.
    """
    if (
        not series
        or len({item.label for item in series}) != len(series)
        or any(not 1 <= len(item.label) <= 80 for item in series)
        or type(time_step) not in (int, float)
        or not math.isfinite(time_step)
        or time_step <= 0
        or probability_decimals is not None
        and (type(probability_decimals) is not int or not 0 <= probability_decimals <= 6)
    ):
        raise ValueError("Use unique short method labels, positive finite time spacing, and zero-to-six optional probability decimals")
    indexed: list[dict[str, tuple[ScoredForecast, ...]]] = []
    for method in series:
        members: dict[str, list[ScoredForecast]] = defaultdict(list)
        for item in method.forecasts:
            members[item.round_id].append(item)
        ordered = {key: tuple(sorted(values, key=lambda item: item.seconds)) for key, values in members.items()}
        for values in ordered.values():
            if len({item.outcome for item in values}) != 1 or any(
                left.seconds >= right.seconds or left.frame >= right.frame for left, right in pairwise(values)
            ):
                raise ValueError("Each drop requires a consistent result and strictly increasing forecast times and frames")
        indexed.append(ordered)
    common = tuple(sorted(set.intersection(*(set(method) for method in indexed))))
    if not common:
        return BrierStudy((), probability_decimals, time_step, (), "No independently settled drops are shared by every method")
    if any(len({method[key][0].outcome for method in indexed}) != 1 for key in common):
        raise ValueError("Methods must use identical outcomes for the same captured drops")

    # The fixed interval ends at the earliest last issued forecast. This avoids
    # extrapolating a completed drop or changing the outcome mix along the curve.
    start = max(method[key][0].seconds for method in indexed for key in common)
    stop = min(method[key][-1].seconds for method in indexed for key in common)
    if stop < start:
        return BrierStudy(common, probability_decimals, time_step, (), "The shared drops have no overlapping issued-forecast interval")
    span_steps = (stop - start) / time_step
    if not math.isfinite(span_steps) or span_steps > 9998:
        raise ValueError("Use a larger time step to retain at most ten thousand shared checkpoints")
    checkpoints = tuple(sorted({min(stop, start + index * time_step) for index in range(math.floor(span_steps) + 1)} | {stop}))
    curves = []
    for method, records in zip(series, indexed, strict=True):
        times = {key: tuple(item.seconds for item in records[key]) for key in common}
        points = []
        for cutoff in checkpoints:
            selected = tuple(records[key][bisect_right(times[key], cutoff) - 1] for key in common)
            points.append(
                BrierPoint(
                    cutoff,
                    decompose_brier(selected, probability_decimals=probability_decimals),
                    tuple(item.frame for item in selected),
                    max(cutoff - item.seconds for item in selected),
                )
            )
        encoded = json.dumps(cattrs.unstructure(method.forecasts), sort_keys=True, allow_nan=False).encode()
        curves.append(BrierCurve(method.label, method.mode, hashlib.sha256(encoded).hexdigest(), tuple(points)))
    return BrierStudy(common, probability_decimals, time_step, tuple(curves))


def render_brier_study(study: BrierStudy, output: Path, *, source_sha256: tuple[str, ...] = ()) -> Path:
    """
    Save the three time panels, exact values, causal selections, and renderer/input receipts.

    Args:
        study (BrierStudy): Pure matched-cohort measurements.
        output (Path): New directory; existing evidence is never overwritten.
        source_sha256 (tuple[str, ...]): Exact external report/model/dataset digests collected by the caller.

    Returns:
        Path: Newly written JSON report beside the PNG and full-precision CSV.

    Raises:
        ValueError: If the output already contains evidence.
    """
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new Brier-study directory")
    output.mkdir(parents=True, exist_ok=True)
    _LOGGER.info("Rendering three Brier components for %d methods and %d common drops", len(study.curves), len(study.round_ids))
    palette = theme()
    figure, axes = create_figure(
        "Brier decomposition throughout the drops",
        "How do reliability, resolution, and outcome uncertainty evolve with observed round time?",
        rows=3,
    )
    components = (
        ("reliability", "Reliability (lower is better)"),
        ("resolution", "Resolution (subtracted from BS)"),
        ("uncertainty", "Uncertainty (outcome mix)"),
    )
    for axis, (attribute, label) in zip(axes, components, strict=True):
        for index, curve in enumerate(study.curves):
            axis.plot(
                [point.seconds for point in curve.points],
                [getattr(point.components, attribute) for point in curve.points],
                color=palette.colors[index % len(palette.colors)],
                linestyle=("-", "--", ":", "-.")[index % 4],
                marker="o" if len(curve.points) == 1 else None,
                drawstyle="steps-post",
                label=curve.label,
            )
        axis.set(xlabel="Observed round time since launch (seconds)", ylabel=label, ylim=(-0.015, 1.015))
        if not study.curves:
            axis.text(0.5, 0.5, study.missing_reason or "No shared evidence", ha="center", transform=axis.transAxes)
    if study.curves:
        axes[0].legend(fontsize=8, ncol=min(3, len(study.curves)), loc="lower center", bbox_to_anchor=(0.5, 1.02))
    rounding = (
        "issued probabilities" if study.probability_decimals is None else f"probabilities rounded to {study.probability_decimals} decimals"
    )
    modes = {curve.mode for curve in study.curves}
    if modes == {"online_committed"}:
        provenance = "Committed online forecasts"
    elif modes and all(mode.startswith("retrospective_") for mode in modes):
        provenance = "Retrospective fixed-model replay; training-binding coverage is recorded in JSON"
    else:
        provenance = "Source modes and missing evidence are recorded in JSON"
    figure.text(
        0.5,
        0.035,
        f"BS = reliability - resolution + uncertainty; {rounding}\n"
        f"n = {len(study.round_ids)} independent drops at every cutoff; empirical terms, uncorrected for small-sample bias\n"
        f"{provenance}",
        color=palette.foreground,
        ha="center",
        fontsize=9,
    )
    artifact = save_figure(figure, output / "brier-time.png")
    with (output / "brier-time.csv").open("x", encoding="utf-8") as stream:
        stream.write(
            "method,seconds,rounds,probability_groups,singleton_groups,reliability,resolution,uncertainty,brier_score,raw_brier_score,maximum_age_seconds\n"
        )
        writer = csv.writer(stream)
        for curve in study.curves:
            for point in curve.points:
                value = point.components
                writer.writerow(
                    (
                        curve.label,
                        point.seconds,
                        value.rounds,
                        value.probability_groups,
                        value.singleton_groups,
                        value.reliability,
                        value.resolution,
                        value.uncertainty,
                        value.brier_score,
                        value.raw_brier_score,
                        point.maximum_age_seconds,
                    )
                )
    renderer_inputs = {
        "brier.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "figures.py": hashlib.sha256(Path(__file__).with_name("figures.py").read_bytes()).hexdigest(),
        "palette": palette.sha256,
    }
    report = BrierReport(
        study,
        "BS = reliability - resolution + uncertainty",
        "Identical issued probabilities; optional rounding explicitly changes the decomposed score. No approximate bin means.",
        "Latest forecast at or before each motion-time cutoff; one per shared drop, fixed cohort and common interval. "
        "No future interpolation.",
        "Outcome uncertainty stays constant for a fixed cohort. Singleton probability groups can make resolution equal uncertainty; "
        "this does not establish predictive skill.",
        _REFERENCE,
        source_sha256,
        renderer_inputs,
        {"brier-time.png": artifact},
    )
    destination = output / "brier-study.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(cattrs.unstructure(report), stream, indent=2, allow_nan=False)
        stream.write("\n")
    _LOGGER.info("Saved three Brier time panels, full-precision values, and causal frame selections")
    return destination
