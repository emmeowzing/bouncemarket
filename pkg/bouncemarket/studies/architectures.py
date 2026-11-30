"""
Compare requested classifier shapes on one frozen whole-drop cohort with retained causal depth forecasts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cattrs
from attrs import frozen

from bouncemarket.game.layout import canonical_board
from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.storage import publish_bytes
from bouncemarket.studies.models.records import DepthPrediction
from bouncemarket.trajectories.serialization import record_converter, save_trajectory

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = [
    "Architecture",
    "ArchitectureRun",
    "ArchitectureReport",
    "ArchitectureScore",
    "architectures",
    "parameter_count",
    "scores",
    "run_study",
    "read_report",
    "render_report",
]

_LOGGER = logging.getLogger(__name__)


@frozen
class Architecture:
    """
    Declare one preselected position-only network and its comparison role.

    Attributes:
        name (str): Stable synthetic method label.
        hidden_layers (tuple[int, ...]): Ordered hidden widths; input two and head one are derived.
        role (str): Requested shape, baseline or experimental control.
    """

    name: str
    hidden_layers: tuple[int, ...]
    role: str


@frozen
class ArchitectureRun:
    """
    Retain one completed fit and one forecast per independent validation drop and depth.

    Attributes:
        method (str): Predeclared architecture label.
        seed (int): Private parameter seed; all runs share the same partition.
        model (str): Study-relative portable model filename.
        sha256 (str): Exact saved weight artifact digest.
        fit_seconds (float): Measured fitting and safe-artifact export elapsed time.
        predictions (tuple[DepthPrediction, ...]): Frozen-model first-crossing probabilities.
    """

    method: str
    seed: int
    model: str
    sha256: str
    fit_seconds: float
    predictions: tuple[DepthPrediction, ...]


if TYPE_CHECKING:
    from collections.abc import Callable


@frozen
class ArchitectureReport:
    """
    Bind both experiment design and observed results without selecting a replacement default.

    Attributes:
        family (Literal["cascade", "pin-rows"]): Requested shape family.
        methods (tuple[Architecture, ...]): Shapes declared before fitting or evaluation.
        seeds (tuple[int, ...]): Independent initializations with unchanged optimizer settings.
        epochs (int): Fixed full-batch Adam iterations, learning rate 0.02 and tanh activation.
        training_ids (tuple[str, ...]): Shared whole-drop fitting partition in optimizer order.
        validation_ids (tuple[str, ...]): Reused fixed validation partition, excluded from every fit.
        input_sha256 (str): Canonical numerical digest of training followed by validation.
        source_revision (str): Committed implementation used for measurement.
        recorded_at (str): Actual UTC experiment start supplied by the CLI.
        scope (str): Limits of this exploratory cohort comparison.
        runs (tuple[ArchitectureRun, ...]): Completed seeds with raw one-drop depth forecasts.
    """

    family: Literal["cascade", "pin-rows"]
    methods: tuple[Architecture, ...]
    seeds: tuple[int, ...]
    epochs: int
    training_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    input_sha256: str
    source_revision: str
    recorded_at: str
    scope: str
    runs: tuple[ArchitectureRun, ...]

    def __attrs_post_init__(self) -> None:
        """
        Reject incomplete, mismatched or nonfinite saved evidence before querying or rendering it.

        Returns:
            None: Validates actual fit coverage and identical one-drop depth support across every run.

        Raises:
            ValueError: If shape, partition, seed, run coverage or probability evidence is inconsistent.
        """
        expected = {(method.name, seed) for method in self.methods for seed in self.seeds}
        support = {(item.round_id, item.depth) for item in self.runs[0].predictions} if self.runs else set()
        if (
            self.methods != architectures(self.family)
            or not 1 <= len(self.seeds) <= 10
            or len(set(self.seeds)) != len(self.seeds)
            or any(type(seed) is not int or not 0 <= seed <= 2**32 - 2 for seed in self.seeds)
            or not 1 <= self.epochs <= 1000
            or len(self.training_ids) < 4
            or not self.validation_ids
            or len(set((*self.training_ids, *self.validation_ids))) != len(self.training_ids) + len(self.validation_ids)
            or len(self.runs) != len(expected)
            or {(run.method, run.seed) for run in self.runs} != expected
            or not support
            or any(
                not math.isfinite(run.fit_seconds)
                or run.fit_seconds < 0
                or len(run.predictions) != len(support)
                or {(item.round_id, item.depth) for item in run.predictions} != support
                or any(
                    item.round_id not in self.validation_ids
                    or not 0 < item.depth < 1
                    or not math.isfinite(item.probability_right)
                    or not 0 <= item.probability_right <= 1
                    for item in run.predictions
                )
                for run in self.runs
            )
        ):
            raise ValueError("Architecture report requires complete matched finite whole-drop evidence")


def parameter_count(hidden_layers: tuple[int, ...]) -> int:
    """
    Count every fitted weight and bias in a two-input, one-logit dense classifier.

    Args:
        hidden_layers (tuple[int, ...]): Ordered positive hidden widths.

    Returns:
        int: Exact fitted scalar count, including the output bias.
    """
    widths = (2, *hidden_layers, 1)
    return sum(left * right + right for left, right in zip(widths, widths[1:], strict=False))


def architectures(family: str) -> tuple[Architecture, ...]:
    """
    Compile requested shapes and predeclared controls from the retained public board geometry.

    Args:
        family (str): Cascade or pin-rows comparison selector.

    Returns:
        tuple[Architecture, ...]: Baseline, requested shape, equal-depth control and parameter control.

    Raises:
        ValueError: If the family or pin-row scaling cannot satisfy the declared integral shape.
    """
    baseline = Architecture("baseline", (32,), "current one-hidden-layer shape; independently refitted")
    if family == "cascade":
        shape: tuple[int, ...] = (32, 16, 8, 2)
        flat = (parameter_count(shape) - 1) // 4
        return (
            baseline,
            Architecture("cascade", shape, "requested decreasing widths"),
            Architecture("same-depth", (32,) * len(shape), "equal-depth constant-width control"),
            Architecture("same-parameters", (flat,), "exact scalar-count shallow control"),
        )
    if family != "pin-rows":
        raise ValueError("Select cascade or pin-rows")
    rows = tuple(count for _, count in sorted(Counter(y for _, y in canonical_board().pins).items()))
    if not rows or any(32 * count % rows[0] for count in rows):
        raise ValueError("Pin rows cannot be scaled to an integral first hidden width of 32")
    shape = tuple(32 * count // rows[0] for count in rows)
    matched = min(range(1, 513), key=lambda width: (abs(parameter_count((width,) * len(shape)) - parameter_count(shape)), width))
    return (
        baseline,
        Architecture("pin-rows", shape, "requested row population scaled to first hidden width 32"),
        Architecture("same-depth", (32,) * len(shape), "equal-depth constant-width control"),
        Architecture("matched-parameters", (matched,) * len(shape), "closest constant-width scalar-count control at the same depth"),
    )


def run_study(
    training: tuple[Trajectory, ...],
    validation: tuple[Trajectory, ...],
    output: Path,
    *,
    family: Literal["cascade", "pin-rows"],
    seeds: tuple[int, ...],
    epochs: int,
    source_revision: str,
    recorded_at: str,
    clock: Callable[[], float],
) -> ArchitectureReport:
    """
    Fit independent initializations on the shared cohort, freeze weights and retain matched depth forecasts.

    Args:
        training (tuple[Trajectory, ...]): Complete unique fitting drops in a fixed optimizer order.
        validation (tuple[Trajectory, ...]): Disjoint complete held-out drops shared by every architecture and seed.
        output (Path): New owned study root for models, numerical evidence and copied inputs.
        family (Literal["cascade", "pin-rows"]): Predeclared architecture family.
        seeds (tuple[int, ...]): One through ten unique private parameter seeds.
        epochs (int): One through 1000 full-batch optimizer iterations.
        source_revision (str): Reviewed committed implementation identity.
        recorded_at (str): Actual UTC start, resolved outside the experiment core.
        clock (Callable[[], float]): Monotonic measurement source supplied by orchestration.

    Returns:
        ArchitectureReport: Saved matched results, without changing the default model or acquiring game data.

    Raises:
        ValueError: If cohorts, controls or output ownership are invalid.
    """
    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.features import FeatureSpec
    from bouncemarket.learning.network import NetworkSpec
    from bouncemarket.learning.training import fit_model
    from bouncemarket.studies.models.metrics import depth_predictions

    rounds = (*training, *validation)
    if (
        len(training) < 4
        or not validation
        or any(not item.complete or not item.result_added or item.outcome is None for item in rounds)
        or len({item.round_id for item in rounds}) != len(rounds)
        or len({motion_fingerprint(item) for item in rounds}) != len(rounds)
        or not 1 <= len(seeds) <= 10
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or not 0 <= seed <= 2**32 - 2 for seed in seeds)
        or not 1 <= epochs <= 1000
    ):
        raise ValueError("Use independent complete fitting/validation drops, unique bounded seeds and a fixed epoch budget")
    methods = architectures(family)
    output.mkdir(parents=True, exist_ok=False)
    data = output / "data"
    data.mkdir()
    for index, item in enumerate(rounds):
        save_trajectory(item, data / f"round-{index:04d}.json")
    runs = []
    for method in methods:
        for seed in seeds:
            _LOGGER.info("Fitting architecture=%s seed=%d parameters=%d", method.name, seed, parameter_count(method.hidden_layers))
            path = data / f"model-{method.name}-{seed}.json"
            started = clock()
            fit_model(
                training,
                path,
                seed=seed,
                epochs=epochs,
                specification=FeatureSpec("position", 3),
                network=NetworkSpec(method.hidden_layers, "tanh", "adam", 0.02),
            )
            elapsed = clock() - started
            model, _ = load_model(path, device="cpu")
            predictions = depth_predictions(model, validation)
            runs.append(
                ArchitectureRun(method.name, seed, f"data/{path.name}", hashlib.sha256(path.read_bytes()).hexdigest(), elapsed, predictions)
            )
    report = ArchitectureReport(
        family,
        methods,
        seeds,
        epochs,
        tuple(item.round_id for item in training),
        tuple(item.round_id for item in validation),
        dataset_fingerprint(rounds),
        source_revision,
        recorded_at,
        "Exploratory reuse of an existing whole-drop validation cohort; "
        "seed spread measures initialization variability, not population uncertainty. "
        "Position-only input, tanh, Adam 0.02, fixed epochs; no tuning, collection, orders or default promotion.",
        tuple(runs),
    )
    publish_bytes((json.dumps(cattrs.unstructure(report), indent=2, allow_nan=False) + "\n").encode(), data / "architecture-report.json")
    _LOGGER.info("Saved %d matched architecture fits and frozen depth forecasts", len(runs))
    return report


def read_report(path: Path) -> ArchitectureReport:
    """
    Read a closed bounded study report without fitting, replay or source refresh.

    Args:
        path (Path): Explicit saved architecture-report.json file.

    Returns:
        ArchitectureReport: Structured saved design and numerical results.

    Raises:
        ValueError: If the report exceeds its byte budget or violates its typed contract.
    """
    with path.open("rb") as stream:
        data = stream.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024:
        raise ValueError("Architecture report exceeds 16 MiB")
    try:
        return record_converter().structure(json.loads(data), ArchitectureReport)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid architecture report") from error


@frozen
class ArchitectureScore:
    """
    Summarize initialization variability at one common independent-drop depth cutoff.

    Attributes:
        method (str): Predeclared architecture label.
        depth (float): Fraction of floor depth at first observed downward crossing.
        drops (int): Independent validation drops per seed at this cutoff.
        accuracy (tuple[float, ...]): Per-seed fraction correct, in report seed order.
        brier (tuple[float, ...]): Per-seed mean squared probability error in the same order.
    """

    method: str
    depth: float
    drops: int
    accuracy: tuple[float, ...]
    brier: tuple[float, ...]


def scores(report: ArchitectureReport) -> tuple[ArchitectureScore, ...]:
    """
    Reduce saved forecasts to matched per-seed scores without treating prefixes or seeds as independent drops.

    Args:
        report (ArchitectureReport): Validated experiment and its complete matched forecast support.

    Returns:
        tuple[ArchitectureScore, ...]: Ordered method/depth metrics with actual independent-drop counts.
    """
    result = []
    for method in report.methods:
        runs = tuple(next(run for run in report.runs if run.method == method.name and run.seed == seed) for seed in report.seeds)
        for depth in sorted({item.depth for item in runs[0].predictions}):
            cohorts = tuple(tuple(item for item in run.predictions if item.depth == depth) for run in runs)
            count = len(cohorts[0])
            result.append(
                ArchitectureScore(
                    method.name,
                    depth,
                    count,
                    tuple(
                        math.fsum((item.probability_right >= 0.5) == item.outcome_right for item in cohort) / count for cohort in cohorts
                    ),
                    tuple(
                        math.fsum((item.probability_right - float(item.outcome_right)) ** 2 for item in cohort) / count
                        for cohort in cohorts
                    ),
                )
            )
    return tuple(result)


def render_report(report: ArchitectureReport, output: Path) -> dict[str, str]:
    """
    Plot saved one-drop accuracy and Brier by depth without repeating fitting or inference.

    Args:
        report (ArchitectureReport): Saved matched forecasts and architecture design.
        output (Path): Destination for exclusive plot and source/palette receipt files.

    Returns:
        dict[str, str]: Figure names mapped to exact PNG digests.
    """
    import numpy as np

    from bouncemarket.visualization.provenance import source_digests
    from bouncemarket.visualization.style import create_figure, save_figure, theme

    palette = theme()
    (output / "data").mkdir(parents=True, exist_ok=True)
    figure, axes = create_figure(
        f"{report.family.replace('-', ' ').title()} classifier accuracy",
        "How does the requested shape compare with depth and parameter controls on the same held-out drops?",
        rows=2,
        footer_lines=2,
    )
    styles = ("-", "--", "-.", ":")
    metrics = scores(report)
    for index, method in enumerate(report.methods):
        selected = tuple(score for score in metrics if score.method == method.name)
        depths = [score.depth for score in selected]
        for axis, metric in zip(axes, ("accuracy", "Brier"), strict=True):
            array = np.asarray([score.accuracy if metric == "accuracy" else score.brier for score in selected]).T
            color = palette.colors[index % len(palette.colors)]
            axis.plot(
                depths,
                array.mean(axis=0),
                styles[index],
                color=color,
                marker="o",
                markersize=3,
                label=f"{method.name}: {parameter_count(method.hidden_layers):,} parameters",
            )
            axis.fill_between(depths, array.min(axis=0), array.max(axis=0), color=color, alpha=0.12)
            axis.set(xlabel="Fraction of floor depth (first downward crossing)", ylabel=metric, ylim=(0, 1))
    axes[0].legend(fontsize=8)
    figure.text(
        0.5,
        0.035,
        f"{len(report.training_ids)} training drops; {len(report.validation_ids)} reused validation drops; "
        f"{len(report.seeds)} seeds. Bands: seed min/max.\nExploratory cohort reuse; no default promotion.",
        ha="center",
        fontsize=9,
    )
    name = "architecture-accuracy.png"
    artifacts = {name: save_figure(figure, output / name)}
    receipt = {
        "artifacts": artifacts,
        "palette_sha256": palette.sha256,
        "report_sha256": hashlib.sha256((json.dumps(cattrs.unstructure(report), indent=2, allow_nan=False) + "\n").encode()).hexdigest(),
        "rendering_sha256": source_digests(("studies/architectures.py", "visualization/style.py", "visualization/provenance.py")),
    }
    publish_bytes((json.dumps(receipt, indent=2) + "\n").encode(), output / "data/architecture-plot-receipt.json")
    _LOGGER.info("Rendered saved architecture evidence without refitting")
    return artifacts
