"""
Freeze one development-selected cascade and require independent live confirmation before replacing the packaged model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cattrs
from attrs import asdict, frozen

from bouncemarket.game.capture import capture_rounds
from bouncemarket.interruptions import defer_cancellation
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.datasets import dataset_rounds
from bouncemarket.learning.evaluation import evaluate_model
from bouncemarket.learning.fingerprints import dataset_fingerprint, motion_fingerprint
from bouncemarket.learning.limits import MAX_MODEL_BYTES
from bouncemarket.storage import publish_bytes, replace_bytes
from bouncemarket.studies.architectures import read_report as read_architectures
from bouncemarket.studies.live.staged import StageRecorder
from bouncemarket.studies.necessity.statistics import paired_interval
from bouncemarket.trajectories.serialization import load_trajectory, record_converter

if TYPE_CHECKING:
    from collections.abc import Callable

    from bouncemarket.game.models import PlayerConfig
    from bouncemarket.trajectories.records import Trajectory

__all__ = [
    "ConfirmationPlan",
    "CommittedPair",
    "SettledPair",
    "ConfirmationReport",
    "prepare_confirmation",
    "collect_confirmation",
    "read_confirmation",
    "promote_confirmation",
    "render_confirmation",
]

_LOGGER = logging.getLogger(__name__)
_MAX_EVENTS = 256 * 1024 * 1024


@frozen
class ConfirmationPlan:
    """
    Bind model selection and acceptance before any confirmation outcome is observed.

    Attributes:
        source_revision (str): Committed implementation used for preparation and collection.
        recorded_at (str): Actual UTC preparation time supplied by orchestration.
        baseline_sha256 (str): Exact currently packaged model bytes.
        candidate_sha256 (str): Exact restart-compatible frozen candidate bytes.
        selection_report_sha256 (str): Earlier exploratory study that selects the candidate.
        candidate_seed (int): Seed selected only by old 90-percent-depth Brier, breaking ties by seed.
        excluded_motion (tuple[str, ...]): Original fitting and validation motions excluded from confirmation.
        excluded_ids (tuple[str, ...]): Original fitting and validation identities, forbidden from fresh confirmation.
        target (int): Fixed eligible independent-drop target, never chosen from interim scores.
        maximum_complete (int): Maximum observed complete drops, allowing explicit exclusions.
        seconds (float): Overall bounded collection allowance.
        stride (int): Shared observed-open forecast cadence in announced frames.
        bootstrap_seed (int): Explicit paired independent-drop resampling seed.
        bootstrap_samples (int): Predeclared percentile-bootstrap replicate count.
    """

    source_revision: str
    recorded_at: str
    baseline_sha256: str
    candidate_sha256: str
    selection_report_sha256: str
    candidate_seed: int
    excluded_motion: tuple[str, ...]
    excluded_ids: tuple[str, ...]
    target: int = 100
    maximum_complete: int = 200
    seconds: float = 3600.0
    stride: int = 15
    bootstrap_seed: int = 7
    bootstrap_samples: int = 2000

    def __attrs_post_init__(self) -> None:
        """
        Reject unsupported model bindings, fixed sample sizes and collection budgets.

        Returns:
            None: Validates the immutable prospective contract.

        Raises:
            ValueError: If bounds, digests or exclusions are invalid.
        """
        digests = (self.baseline_sha256, self.candidate_sha256, self.selection_report_sha256, *self.excluded_motion)
        if (
            not 4 <= self.target <= 1000
            or not self.target <= self.maximum_complete <= 2000
            or not math.isfinite(self.seconds)
            or not 1 <= self.seconds <= 7200
            or not 1 <= self.stride <= 3600
            or not 0 <= self.bootstrap_seed < 2**32
            or not 100 <= self.bootstrap_samples <= 10000
            or len(set(self.excluded_motion)) != len(self.excluded_motion)
            or len(set(self.excluded_ids)) != len(self.excluded_ids)
            or any(len(value) != 64 or any(character not in "0123456789abcdef" for character in value) for value in digests)
        ):
            raise ValueError("Use fixed bounded confirmation controls and exact model/motion digests")


@frozen
class CommittedPair:
    """
    Restore the existing staged recorder's flushed, same-prefix probability contract.

    Attributes:
        event (Literal["prediction"]): Existing journal event discriminator.
        round_id (str): Independent capture identity, never an account credential.
        frame (int): Last admitted announced frame.
        betting_open (bool): Observed server admission state, required true.
        received_seconds (float): Measured public receipt time relative to capture start.
        baseline_probability_right (float): Frozen shipped-model probability.
        adaptive_probability_right (float): Frozen cascade probability under the existing recorder field name.
        compute_seconds (float): Measured paired inference elapsed time.
    """

    event: Literal["prediction"]
    round_id: str
    frame: int
    betting_open: bool
    received_seconds: float
    baseline_probability_right: float
    adaptive_probability_right: float
    compute_seconds: float

    def __attrs_post_init__(self) -> None:
        """
        Preserve finite causal probabilities and the actual observed-open cutoff.

        Returns:
            None: Validates one previously issued pair without recomputing predictions.

        Raises:
            ValueError: If the frame, timing, admission or probability domain is invalid.
        """
        if (
            not self.round_id
            or type(self.frame) is not int
            or self.frame < 2
            or self.betting_open is not True
            or any(
                not math.isfinite(value) or not 0 <= value <= 1
                for value in (self.baseline_probability_right, self.adaptive_probability_right)
            )
            or any(not math.isfinite(value) or value < 0 for value in (self.received_seconds, self.compute_seconds))
        ):
            raise ValueError("Confirmation forecasts require finite probabilities from an observed-open announced prefix")


@frozen
class SettledPair:
    """
    Restore one actual complete result and its earlier committed pair or explicit exclusion.

    Attributes:
        event (Literal["settlement"]): Existing journal discriminator.
        drop_number (int): One-based complete-drop order.
        round_id (str): Identity matching one retained complete trajectory.
        outcome (Literal["left", "right"]): Independently published eventual result.
        eligible (bool): Recorder admission, recomputed during replay.
        abstention (str): Explicit duplicate or missing-forecast reason.
        forecast (CommittedPair | None): Last earlier observed-open pair, absent if none was received.
    """

    event: Literal["settlement"]
    drop_number: int
    round_id: str
    outcome: Literal["left", "right"]
    eligible: bool
    abstention: str
    forecast: CommittedPair | None


@frozen
class ConfirmationReport:
    """
    Retain the fixed-sample decision and enough paired evidence to independently recompute it.

    Attributes:
        plan (ConfirmationPlan): Exact pre-capture design and frozen model bindings.
        events_sha256 (str): Digest of the complete flushed public forecast/result journal.
        collection_succeeded (bool): True only after normal completion of the bounded collection owner.
        observed_complete (int): All independently retained complete drops, including exclusions.
        pairs (tuple[SettledPair, ...]): Eligible independent pairs in chronological order.
        baseline_accuracy (float | None): Last observed-open shipped-model accuracy; None for an empty cohort.
        candidate_accuracy (float | None): Same-cohort cascade accuracy.
        baseline_brier (float | None): Mean shipped-model probability error.
        candidate_brier (float | None): Same-cohort cascade probability error.
        brier_gain (float | None): Mean baseline error minus candidate error.
        paired_interval (tuple[float, float] | None): Descriptive paired 95-percent bootstrap interval for Brier gain.
        qualifies (bool): Complete fixed sample, positive lower Brier endpoint and nondecreasing accuracy.
        reasons (tuple[str, ...]): Explicit failed gates; empty only for qualified confirmation.
    """

    plan: ConfirmationPlan
    events_sha256: str
    collection_succeeded: bool
    observed_complete: int
    pairs: tuple[SettledPair, ...]
    baseline_accuracy: float | None
    candidate_accuracy: float | None
    baseline_brier: float | None
    candidate_brier: float | None
    brier_gain: float | None
    paired_interval: tuple[float, float] | None
    qualifies: bool
    reasons: tuple[str, ...]


def _read(path: Path, maximum: int = MAX_MODEL_BYTES) -> bytes:
    """
    Read an explicitly owned regular evidence file under its finite byte budget.

    Args:
        path (Path): Selected local evidence, excluding symbolic links.
        maximum (int): Positive read bound.

    Returns:
        bytes: Exact retained contents.

    Raises:
        ValueError: If the source is unowned or oversized.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError("Confirmation evidence must be a regular owned file")
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError("Confirmation evidence exceeds its byte budget")
    return data


def _write(value: ConfirmationPlan | ConfirmationReport, path: Path) -> None:
    """
    Publish one immutable finite plan or numerical report through exclusive storage.

    Args:
        value (ConfirmationPlan | ConfirmationReport): Typed complete source data.
        path (Path): New owned destination beneath an existing directory.

    Returns:
        None: Leaves any existing artifact untouched.
    """
    publish_bytes((json.dumps(asdict(value), indent=2, allow_nan=False) + "\n").encode(), path)


def prepare_confirmation(
    study: Path,
    baseline: Path,
    output: Path,
    *,
    source_revision: str,
    recorded_at: str,
    target: int = 100,
    maximum_complete: int = 200,
    seconds: float = 3600.0,
    stride: int = 15,
) -> ConfirmationPlan:
    """
    Select solely from old validation evidence and freeze restart-compatible candidate bytes before capture.

    Args:
        study (Path): Retained cascade architecture study with its original cohorts and models.
        baseline (Path): Exact currently shipped standalone classifier.
        output (Path): New prospective study root.
        source_revision (str): Clean committed implementation identity.
        recorded_at (str): Actual UTC preparation time supplied by the CLI.
        target (int): Fixed eligible confirmation target.
        maximum_complete (int): Complete-drop allowance including exclusions.
        seconds (float): Overall bounded collection duration.
        stride (int): Shared observed-open inference cadence.

    Returns:
        ConfirmationPlan: Durably saved immutable plan with both frozen models and original validation metadata.

    Raises:
        ValueError: If retained development evidence, model bindings or cohorts disagree.
    """
    source = study / "data/architecture-report.json"
    report = read_architectures(source)
    if report.family != "cascade":
        raise ValueError("Prospective cascade confirmation requires the retained cascade study")
    candidates = [run for run in report.runs if run.method == "cascade"]
    selected = min(
        candidates,
        key=lambda run: (
            math.fsum((item.probability_right - float(item.outcome_right)) ** 2 for item in run.predictions if item.depth == 0.9)
            / sum(item.depth == 0.9 for item in run.predictions),
            run.seed,
        ),
    )
    if selected.model != f"data/model-cascade-{selected.seed}.json" or (study / "data").is_symlink():
        raise ValueError("Selected cascade must remain an owned study-relative model file")
    candidate_data = _read(study / selected.model)
    if hashlib.sha256(candidate_data).hexdigest() != selected.sha256:
        raise ValueError("Development-selected cascade bytes changed after the exploratory study")
    reference, reference_ids = load_model(baseline, device="cpu")
    candidate, candidate_ids = load_model(study / selected.model, device="cpu")
    reference_data = _read(baseline)
    original = json.loads(reference_data)
    records = {item.round_id: item for item in dataset_rounds(study / "data")}
    if (
        reference_ids != report.training_ids
        or candidate_ids != reference_ids
        or tuple(original.get("test_rounds", ())) != report.validation_ids
        or candidate.specification != reference.specification
        or candidate.specification.kind != "position"
        or candidate.network.hidden_layers != (32, 16, 8, 2)
        or not set((*report.training_ids, *report.validation_ids)) <= records.keys()
    ):
        raise ValueError("Candidate selection and shipped baseline must share the original fitting and fixed validation cohort")
    training = tuple(records[key] for key in report.training_ids)
    validation = tuple(records[key] for key in report.validation_ids)
    if (
        original.get("input_sha256") != dataset_fingerprint((*training, *validation))
        or candidate.training_fingerprints != tuple(motion_fingerprint(item) for item in training)
        or reference.training_fingerprints != candidate.training_fingerprints
    ):
        raise ValueError("Original confirmation source motion differs from its recorded model bindings")
    payload = json.loads(candidate_data)
    # Metadata supplies the original validation contract for later live learning; every fitted tensor remains unchanged.
    payload.update(
        test_rounds=list(report.validation_ids),
        validation_motion_sha256=[motion_fingerprint(item) for item in validation],
        input_sha256=dataset_fingerprint((*training, *validation)),
        fixed_validation_partition=True,
        evaluation=evaluate_model(candidate, validation, candidate_ids),
        evaluation_scope="original reused validation only; separate prospective confirmation controls promotion",
    )
    frozen = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()
    plan = ConfirmationPlan(
        source_revision,
        recorded_at,
        hashlib.sha256(reference_data).hexdigest(),
        hashlib.sha256(frozen).hexdigest(),
        hashlib.sha256(_read(source, 16 * 1024 * 1024)).hexdigest(),
        selected.seed,
        tuple(sorted(motion_fingerprint(item) for item in (*training, *validation))),
        tuple(sorted(records)),
        target,
        maximum_complete,
        seconds,
        stride,
    )
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    data = output / "data"
    data.mkdir(mode=0o700)
    publish_bytes(reference_data, data / "baseline.json")
    publish_bytes(frozen, data / "candidate.json")
    load_model(data / "candidate.json", device="cpu")
    _write(plan, data / "confirmation-plan.json")
    _LOGGER.info("Froze cascade seed=%d and shipped baseline before confirmation; target=%d independent drops", selected.seed, target)
    return plan


def _replay(output: Path, plan: ConfirmationPlan, succeeded: bool) -> ConfirmationReport:
    """
    Reconcile journal order, retained motion and fixed-sample gates without recomputing any prediction.

    Args:
        output (Path): Existing exclusively owned prospective study.
        plan (ConfirmationPlan): Original frozen design.
        succeeded (bool): Normal collection completion, supplied by the owner or its saved report.

    Returns:
        ConfirmationReport: Deterministic score and gate result from actual committed pairs.

    Raises:
        ValueError: If model bytes, event order, source motion or eligibility differs from retained evidence.
    """
    for name, digest in (("baseline", plan.baseline_sha256), ("candidate", plan.candidate_sha256)):
        if hashlib.sha256(_read(output / f"data/{name}.json")).hexdigest() != digest:
            raise ValueError("Frozen confirmation model changed")
    data = _read(output / "data/confirmation-events.jsonl", _MAX_EVENTS)
    paths = tuple(sorted((output / "data").glob("segment-*/round-*.json")))
    if sum(path.stat().st_size for path in paths) > _MAX_EVENTS or any(path.is_symlink() for path in paths):
        raise ValueError("Confirmation trajectories exceed their owned source budget")
    trajectories = tuple(load_trajectory(path) for path in paths)
    records = {item.round_id: item for item in trajectories if item.complete}
    if len({item.round_id for item in trajectories}) != len(trajectories):
        raise ValueError("Confirmation source identities must be unique")
    converter = record_converter()
    latest: dict[str, CommittedPair] = {}
    settled: set[str] = set()
    seen = set(plan.excluded_motion)
    pairs = []
    for line in data.splitlines():
        if len(line) > 65536:
            raise ValueError("Confirmation journal entry exceeds its byte budget")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("Confirmation events must be typed objects")
        if value.get("event") == "prediction":
            prediction = converter.structure(value, CommittedPair)
            previous = latest.get(prediction.round_id)
            if prediction.round_id in settled or previous is not None and prediction.frame <= previous.frame:
                raise ValueError("Confirmation forecast follows settlement or reverses its announced cutoff")
            trajectory = records.get(prediction.round_id)
            if trajectory is not None and not any(
                arrival.server_frame == prediction.frame and arrival.received_seconds == prediction.received_seconds
                for arrival in trajectory.arrivals
            ):
                raise ValueError("Confirmation forecast has no matching retained public arrival")
            latest[prediction.round_id] = prediction
        elif value.get("event") == "settlement":
            result = converter.structure(value, SettledPair)
            trajectory = records.get(result.round_id)
            if (
                trajectory is None
                or result.round_id in plan.excluded_ids
                or result.round_id in settled
                or result.drop_number != len(settled) + 1
                or trajectory.outcome != result.outcome
                or result.forecast != latest.get(result.round_id)
            ):
                raise ValueError("Confirmation settlement differs from its earlier forecast or complete source")
            fingerprint = motion_fingerprint(trajectory)
            eligible = result.forecast is not None and fingerprint not in seen
            if result.eligible is not eligible:
                raise ValueError("Confirmation eligibility differs from independent unseen motion")
            seen.add(fingerprint)
            settled.add(result.round_id)
            if eligible:
                pairs.append(result)
        else:
            raise ValueError("Unknown confirmation journal event")
    if (
        succeeded
        and set(records) != settled
        or not settled <= records.keys()
        or len(pairs) > plan.target
        or len(records) > plan.maximum_complete
    ):
        raise ValueError("Confirmation journal and complete retained cohort differ from the fixed plan")
    baseline_losses = []
    candidate_losses = []
    baseline_correct = []
    candidate_correct = []
    for item in pairs:
        assert item.forecast is not None
        truth = item.outcome == "right"
        baseline_losses.append((item.forecast.baseline_probability_right - float(truth)) ** 2)
        candidate_losses.append((item.forecast.adaptive_probability_right - float(truth)) ** 2)
        baseline_correct.append((item.forecast.baseline_probability_right >= 0.5) == truth)
        candidate_correct.append((item.forecast.adaptive_probability_right >= 0.5) == truth)
    count = len(pairs)
    differences = tuple(left - right for left, right in zip(baseline_losses, candidate_losses, strict=True))
    interval = paired_interval(differences, seed=plan.bootstrap_seed, samples=plan.bootstrap_samples)
    reasons = []
    if not succeeded or count != plan.target:
        reasons.append("The fixed eligible confirmation target did not complete normally")
    if interval is None or interval[0] <= 0:
        reasons.append("The descriptive paired 95-percent Brier-gain interval is not strictly positive")
    if sum(candidate_correct) < sum(baseline_correct):
        reasons.append("Candidate independent-drop accuracy is lower than the shipped baseline")
    return ConfirmationReport(
        plan,
        hashlib.sha256(data).hexdigest(),
        succeeded,
        len(records),
        tuple(pairs),
        sum(baseline_correct) / count if count else None,
        sum(candidate_correct) / count if count else None,
        math.fsum(baseline_losses) / count if count else None,
        math.fsum(candidate_losses) / count if count else None,
        math.fsum(differences) / count if count else None,
        interval,
        not reasons,
        tuple(reasons),
    )


def collect_confirmation(config: PlayerConfig, output: Path, plan: ConfirmationPlan, *, clock: Callable[[], float]) -> ConfirmationReport:
    """
    Collect one fixed fresh paired cohort with frozen predictors, no fitting and no purchase transport.

    Args:
        config (PlayerConfig): Existing observer held only in memory.
        output (Path): Prepared study with immutable model and plan files.
        plan (ConfirmationPlan): Predeclared target, deadline and acceptance settings.
        clock (Callable[[], float]): Monotonic clock resolved by orchestration.

    Returns:
        ConfirmationReport: Saved complete or incomplete result after owned transport cleanup.

    Raises:
        ValueError: If prepared evidence changed or collection timing is invalid.
        OSError: If final evidence cannot be saved after normal collection.
        RuntimeError: If final plotting fails after normal collection.
        TypeError: If final report serialization fails after normal collection.
        BaseException: Propagates collector failure or cancellation after attempting to retain partial evidence.
    """
    saved = record_converter().structure(json.loads(_read(output / "data/confirmation-plan.json")), ConfirmationPlan)
    if saved != plan:
        raise ValueError("Prepared confirmation plan changed before collection")
    baseline, _ = load_model(output / "data/baseline.json", device="cpu")
    candidate, _ = load_model(output / "data/candidate.json", device="cpu")
    if any(
        hashlib.sha256(_read(output / f"data/{name}.json")).hexdigest() != digest
        for name, digest in (("baseline", plan.baseline_sha256), ("candidate", plan.candidate_sha256))
    ):
        raise ValueError("Frozen model changed before collection")
    started = clock()
    succeeded = False
    failure: BaseException | None = None
    final: ConfirmationReport | None = None
    with (output / "data/confirmation-events.jsonl").open("x", encoding="utf-8") as stream:
        recorder = StageRecorder(
            baseline,
            candidate,
            stream,
            frozenset(plan.excluded_motion),
            stride=plan.stride,
            exclusion_reason="repeated development or confirmation motion",
        )
        seen = set(plan.excluded_motion)

        def settle(trajectory: Trajectory) -> None:
            """
            Score a saved result and exclude its motion from every later confirmation admission.

            Args:
                trajectory (Trajectory): Collector-saved complete result.

            Returns:
                None: Flushes one score before extending the duplicate exclusion set.

            Raises:
                ValueError: If an original development identity reappears during confirmation.
            """
            recorder.excluded_motion = frozenset(seen)
            if trajectory.round_id in plan.excluded_ids:
                raise ValueError("An original source identity reappeared during fresh confirmation")
            recorder.settle(trajectory)
            seen.add(motion_fingerprint(trajectory))

        try:
            segment = 0
            while True:
                eligible = sum(item["eligible"] is True for item in recorder.scores)
                if eligible >= plan.target:
                    succeeded = True
                    break
                remaining = plan.seconds - (clock() - started)
                if not math.isfinite(remaining) or remaining < 1 or len(recorder.scores) >= plan.maximum_complete:
                    break
                segment += 1
                count = capture_rounds(
                    config,
                    output / f"data/segment-{segment:03d}",
                    rounds=min(plan.target - eligible, plan.maximum_complete - len(recorder.scores)),
                    seconds=remaining,
                    reconnect=True,
                    on_market=recorder.observe,
                    on_round=settle,
                )
                if count == 0:
                    break
        except BaseException as error:
            failure = error
            raise
        finally:
            # Report production owns final evidence even when the first signal arrives during collection cleanup.
            with defer_cancellation():
                stream.flush()
                try:
                    final = _replay(output, plan, succeeded)
                    _write(final, output / "data/confirmation-report.json")
                    render_confirmation(final, output)
                except (OSError, ValueError, RuntimeError, TypeError) as report_error:
                    if failure is None:
                        raise
                    _LOGGER.error("Partial confirmation report also failed (%s); preserving collector failure", type(report_error).__name__)
    assert final is not None
    _LOGGER.info("Confirmation finished: eligible=%d target=%d qualifies=%s", len(final.pairs), plan.target, final.qualifies)
    return final


def read_confirmation(output: Path) -> ConfirmationReport:
    """
    Query a saved result only after recomputing its complete evidence-bound decision.

    Args:
        output (Path): Existing confirmation root.

    Returns:
        ConfirmationReport: Validated result without fitting, collection or new predictions.

    Raises:
        ValueError: If typed evidence, model bindings or the saved decision is inconsistent.
    """
    try:
        converter = record_converter()
        plan = converter.structure(json.loads(_read(output / "data/confirmation-plan.json")), ConfirmationPlan)
        report = converter.structure(json.loads(_read(output / "data/confirmation-report.json", 16 * 1024 * 1024)), ConfirmationReport)
        if report != _replay(output, plan, report.collection_succeeded):
            raise ValueError("Saved confirmation report differs from its immutable plan and causal evidence")
        return report
    except (TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid typed confirmation evidence") from error


def promote_confirmation(
    output: Path, destination: Path, *, policy: Literal["confirmed-brier", "observed-accuracy"] = "confirmed-brier"
) -> str:
    """
    Atomically replace the exact tested baseline under an explicit verified selection policy.

    Args:
        output (Path): Existing complete qualified confirmation.
        destination (Path): Existing model whose bytes must match the frozen shipped baseline.
        policy (Literal["confirmed-brier", "observed-accuracy"]): Original uncertainty gate, or strictly higher observed accuracy.

    Returns:
        str: Exact promoted candidate digest; the old baseline remains in this study.

    Raises:
        ValueError: If any gate fails or the destination changed outside this experiment.
    """
    report = read_confirmation(output)
    if policy not in {"confirmed-brier", "observed-accuracy"}:
        raise ValueError("Select confirmed-brier or observed-accuracy promotion")
    if policy == "confirmed-brier" and not report.qualifies:
        raise ValueError("Cascade confirmation did not qualify; preserve the current default")
    if policy == "observed-accuracy" and (
        not report.collection_succeeded
        or len(report.pairs) != report.plan.target
        or report.candidate_accuracy is None
        or report.baseline_accuracy is None
        or report.candidate_accuracy <= report.baseline_accuracy
    ):
        raise ValueError("Observed-accuracy promotion requires a normally completed cohort and strictly higher candidate accuracy")
    data = _read(output / "data/candidate.json")
    digest = replace_bytes(data, destination, expected_sha256=report.plan.baseline_sha256, max_bytes=MAX_MODEL_BYTES)
    _LOGGER.info("Promoted the cascade under policy=%s; original statistical result and previous baseline retained", policy)
    return digest


def render_confirmation(report: ConfirmationReport, output: Path) -> dict[str, str]:
    """
    Plot frozen paired outcome scores without collecting, fitting or changing the promotion decision.

    Args:
        report (ConfirmationReport): Complete validated prospective result.
        output (Path): New owned figure destination.

    Returns:
        dict[str, str]: Exact figure digest and saved palette/source receipt.
    """
    from bouncemarket.visualization.provenance import source_digests
    from bouncemarket.visualization.style import create_figure, save_figure, theme

    palette = theme()
    figure, axes = create_figure(
        "Fresh cascade confirmation", "Does the frozen cascade improve probability error without reducing accuracy?", rows=2, footer_lines=2
    )
    for axis, values, label in (
        (axes[0], (report.baseline_accuracy, report.candidate_accuracy), "Independent-drop accuracy"),
        (axes[1], (report.baseline_brier, report.candidate_brier), "Mean Brier error"),
    ):
        heights = [value for value in values if value is not None]
        if len(heights) == 2:
            axis.bar(("Shipped baseline", "Frozen cascade"), heights, color=palette.colors[:2])
        else:
            axis.text(0.5, 0.5, "Awaiting eligible independent drops", ha="center", transform=axis.transAxes)
        axis.set(ylabel=label, ylim=(0, 1))
    figure.text(
        0.5,
        0.035,
        f"{len(report.pairs)}/{report.plan.target} eligible fresh drops. Paired Brier gain: {report.brier_gain}.\n"
        f"Descriptive paired 95% interval: {report.paired_interval}. Qualified: {report.qualifies}.",
        ha="center",
        fontsize=9,
    )
    artifacts = {"cascade-confirmation.png": save_figure(figure, output / "cascade-confirmation.png")}
    (output / "data").mkdir(parents=True, exist_ok=True)
    receipt = {
        "artifacts": artifacts,
        "palette_sha256": palette.sha256,
        "source_sha256": source_digests(("studies/cascade_confirmation.py", "visualization/style.py", "visualization/provenance.py")),
        "report_sha256": hashlib.sha256((json.dumps(asdict(report), indent=2, allow_nan=False) + "\n").encode()).hexdigest(),
    }
    publish_bytes((json.dumps(receipt, indent=2) + "\n").encode(), output / "data/confirmation-plot-receipt.json")
    return artifacts
