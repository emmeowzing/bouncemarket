"""
Verify configurable depth, collect-first gating, common-cutoff scores and resumable matrix ownership.
"""

from __future__ import annotations

import csv
import io
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path

import cattrs
import httpx
import pytest
import torch
from attrs import evolve
from bouncemarket.cli.app import main
from bouncemarket.exceptions import GameError
from bouncemarket.game.layout import canonical_board
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.learning.artifacts import load_model
from bouncemarket.learning.features import FeatureSpec
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.learning.network import NetworkSpec, PathClassifier
from bouncemarket.learning.training import fit_model
from bouncemarket.studies.live.comparison import ComparisonRecorder
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue, server_method
from bouncemarket.studies.matrix import acquisition, fitting
from bouncemarket.studies.matrix.evaluation import MatrixRecorder, decisions_from_batches, score_decisions
from bouncemarket.studies.matrix.orchestration import run_matrix
from bouncemarket.studies.matrix.records import (
    DropPrediction,
    ForecastBatch,
    FrozenMatrix,
    MatrixManifest,
    MatrixReport,
    MatrixSettings,
    MethodBinding,
)
from bouncemarket.studies.matrix.storage import audit_segments, read_record, study_lock
from bouncemarket.trajectories.records import Arrival, Sample, Trajectory
from bouncemarket.trajectories.serialization import save_trajectory

from tests.support import canonical_round


@pytest.fixture
def matrix_rounds() -> tuple[Trajectory, ...]:
    """
    Provide deterministic synthetic adapter fixtures with distinct canonical-board motion.

    Returns:
        tuple[Trajectory, ...]: Seven independent fixtures marked live only at the injected collector boundary.
    """
    return tuple(
        evolve(canonical_round(f"matrix-fixture-{index}", start=start), source="live")
        for index, start in enumerate((174.1, 181.3, 193.7, 201.1, 207.3, 221.9, 233.1))
    )


@pytest.mark.parametrize("depth", range(1, 17))
def test_each_hidden_width_and_sixteen_layer_boundary(depth: int) -> None:
    """
    Configure every hidden width while retaining feature-derived inputs and one binary logit.

    Args:
        depth (int): Requested hidden-layer count through the expanded sixteen-layer portable contract.

    Returns:
        None: Exact shapes, private RNG ownership and finite CPU forward results are asserted.
    """
    widths = tuple(range(depth + 3, 3, -1))
    before = torch.random.get_rng_state().clone()
    model = PathClassifier(7, FeatureSpec("acceleration", 9), NetworkSpec(widths, "tanh", "adam", 0.02))
    assert model.layer_widths == (6, *widths, 1)
    assert tuple(model.hidden_weight.shape) == (6, widths[0])
    assert tuple(model.output_weight.shape) == (widths[-1], 1)
    assert len(model.additional_weights) == depth - 1
    assert torch.equal(before, torch.random.get_rng_state())
    assert model.forward(torch.zeros((2, 6), device="cpu")).shape == (2,)
    assert torch.isfinite(model.forward(torch.zeros((2, 6), device="cpu"))).all()
    with pytest.raises(ValueError, match="widths"):
        NetworkSpec((4,) * 17, "tanh", "adam", 0.02)


def test_parameter_budget_preserves_a_finite_boundary_for_the_expanded_shapes() -> None:
    """
    Admit a near-limit position classifier while rejecting the next larger second hidden width.

    Returns:
        None: Both networks have valid widths, but only the model below 262144 fitted scalars can allocate parameters.
    """
    model = PathClassifier(7, FeatureSpec("position", 3), NetworkSpec((512, 507), "tanh", "adam", 0.02))
    assert sum(parameter.numel() for parameter in model.parameters()) == 262135
    with pytest.raises(ValueError, match="262144-parameter"):
        PathClassifier(7, FeatureSpec("position", 3), NetworkSpec((512, 508), "tanh", "adam", 0.02))


def test_full_fit_keeps_every_round_and_exact_architecture(tmp_path: Path, matrix_rounds: tuple[Trajectory, ...]) -> None:
    """
    Fit every requested training drop without silently reserving a quarter of the corpus.

    Args:
        tmp_path (Path): Isolated safe model output.
        matrix_rounds (tuple[Trajectory, ...]): Synthetic independent adapter fixtures.

    Returns:
        None: All examples are training, future evaluation is unavailable, and ten layers round-trip exactly.
    """
    rounds = matrix_rounds[:4]
    path = tmp_path / "model.json"
    network = NetworkSpec((12, 10, 9, 8, 7, 6, 5, 4, 3, 2), "relu", "sgd", 0.01)
    report = fit_model(rounds, path, epochs=1, network=network)
    model, identities = load_model(path)
    assert identities == tuple(item.round_id for item in rounds)
    assert model.network == network
    assert report["test_rounds"] == [] and report["evaluation"] is None
    assert report["layer_widths"] == [4, *network.hidden_layers, 1]
    assert len(model.training_fingerprints) == 4
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        fit_model(rounds, path, epochs=1, network=network)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="independent"):
        fit_model((rounds[0],) * 4, tmp_path / "invalid.json", epochs=1)


def test_portable_byte_budget_includes_five_thousand_round_provenance(tmp_path: Path) -> None:
    """
    Reject a parameter-bounded model whose legitimate full-corpus provenance exceeds its loader's byte limit.

    Args:
        tmp_path (Path): Isolated attempted portable model.

    Returns:
        None: No oversized or partial artifact is published after fitting.
    """
    board = canonical_board()
    rounds = tuple(
        Trajectory(
            f"byte-{index:04d}-" + "a" * 80,
            "synthetic",
            board,
            (
                Sample(0, 40 + index / 1000, 0),
                Sample(1, 40 + index / 1000, 200),
                Sample(2, 40 + index / 1000, board.height - board.ball_r),
            ),
            start_observed=True,
            result_added=True,
            outcome="left",
            complete=True,
        )
        for index in range(5000)
    )
    path = tmp_path / "oversized.json"
    with pytest.raises(ValueError, match="portable JSON byte budget"):
        fit_model(
            rounds, path, epochs=1, specification=FeatureSpec("acceleration", 3), network=NetworkSpec((512, 503), "tanh", "adam", 0.02)
        )
    assert not path.exists() and not tuple(tmp_path.glob(".publish-*"))

    # Loading applies the independent eight-MiB byte boundary before attempting to parse untrusted JSON.
    path.write_bytes(b" " * (8 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="JSON byte budget"):
        load_model(path)


def test_train_cli_accepts_unequal_widths_without_mutating_defaults(
    tmp_path: Path, matrix_rounds: tuple[Trajectory, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Exercise per-fit architecture controls through the installed command parser.

    Args:
        tmp_path (Path): Isolated training corpus and portable model.
        matrix_rounds (tuple[Trajectory, ...]): Synthetic independent adapter fixtures.
        capsys (pytest.CaptureFixture[str]): Captured machine-readable validation output.

    Returns:
        None: Unequal hidden widths and optimizer overrides are saved while static defaults remain intact.
    """
    from bouncemarket.learning.network import NETWORK_SETTINGS

    defaults = dict(NETWORK_SETTINGS)
    dataset = tmp_path / "rounds"
    dataset.mkdir()
    for trajectory in matrix_rounds[:4]:
        save_trajectory(trajectory, dataset / f"round-{trajectory.round_id}.json")
    model_path = tmp_path / "custom.json"
    assert (
        main(
            [
                "train",
                "--dataset",
                str(dataset),
                "--output",
                str(model_path),
                "--hidden-layers",
                "16",
                "8",
                "3",
                "--activation",
                "gelu",
                "--optimizer",
                "sgd",
                "--learning-rate",
                "0.01",
                "--epochs",
                "1",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["training_overlap"] is False
    model, _ = load_model(model_path)
    assert model.layer_widths == (4, 16, 8, 3, 1)
    assert model.network == NetworkSpec((16, 8, 3), "gelu", "sgd", 0.01)
    assert NETWORK_SETTINGS == defaults


def test_resumable_cohort_counts_unique_motion_and_retries_only_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, matrix_rounds: tuple[Trajectory, ...]
) -> None:
    """
    Resume across a transient stream failure without counting a renamed duplicate twice.

    Args:
        tmp_path (Path): Isolated retained study and raw cohort.
        monkeypatch (pytest.MonkeyPatch): Injected transport and interruptible-delay boundaries.
        matrix_rounds (tuple[Trajectory, ...]): Synthetic independent adapter fixtures.

    Returns:
        None: Exactly four independent drops are admitted from five raw records and one transient retry.
    """
    (tmp_path / "data").mkdir()
    directory = tmp_path / "data/training"
    queue = [matrix_rounds[0], evolve(matrix_rounds[0], round_id="renamed-duplicate"), *matrix_rounds[1:4]]
    calls = 0
    delays: list[float] = []

    def capture(
        config: PlayerConfig,
        output: Path,
        *,
        rounds: int = 100,
        seconds: float = 3600,
        on_market: Callable[[Trajectory, int, GameState], None] | None = None,
        on_round: Callable[[Trajectory], None] | None = None,
    ) -> int:
        """
        Retain controlled independent fixtures or simulate one transient read failure.

        Args:
            config (PlayerConfig): Synthetic runtime observer.
            output (Path): Owned raw record directory.
            rounds (int): Remaining independent-drop target.
            seconds (float): Bounded connection budget.
            on_market (Callable[[Trajectory, int, GameState], None] | None): Unused training-only callback.
            on_round (Callable[[Trajectory], None] | None): Progress observer after publication.

        Returns:
            int: Raw complete examples saved by this injected connection.

        Raises:
            GameError: On the first simulated transient connection failure.
        """
        nonlocal calls
        calls += 1
        assert on_market is None and on_round is not None and 0 < seconds <= 3600
        if calls == 1:
            raise GameError("Synthetic transient read") from httpx.ConnectError("synthetic")
        output.mkdir(exist_ok=True, parents=True)
        selected = queue[:rounds]
        del queue[:rounds]
        for trajectory in selected:
            save_trajectory(trajectory, output / f"round-{trajectory.round_id}.json")
            on_round(trajectory)
        return len(selected)

    monkeypatch.setattr(acquisition, "capture_rounds", capture)
    monkeypatch.setattr(acquisition, "fetch_board", lambda origin: canonical_board())
    monkeypatch.setattr(time, "sleep", delays.append)
    settings = MatrixSettings(training_rounds=4, test_rounds=1, depths=(1,), seeds=(7,), epochs=1)
    observed = acquisition.collect_cohort(
        PlayerConfig("https://game.example", "00000000-0000-4000-8000-000000000001"),
        directory,
        tmp_path,
        target=4,
        settings=settings,
        deadline=time.monotonic() + 60,
        phase="training",
    )
    assert len(observed) == len({motion_fingerprint(item) for item in observed}) == 4
    assert len(tuple(directory.glob("round-*.json"))) == 5
    assert calls == 3 and delays == [2.0]
    with pytest.raises(ValueError, match="synthetic"):
        save_trajectory(evolve(matrix_rounds[4], source="synthetic"), directory / "round-synthetic.json")
        acquisition.inventory(directory, max_bytes=settings.dataset_byte_budget)


def test_analytical_accuracy_uses_independent_drops_and_explicit_missing_values() -> None:
    """
    Verify accuracy, probability error and coverage independently of neural training.

    Returns:
        None: Missing predictions do not become zeros and repeated seeds do not add observations.
    """
    decisions = (
        DropPrediction("a", 2, "right", {"first": 0.8, "second": None}),
        DropPrediction("b", 4, "left", {"first": 0.7, "second": 0.2}),
        DropPrediction("c", None, "right", {"first": None, "second": None}),
    )
    first, second = score_decisions(decisions, ("first", "second"))
    assert first.scored_rounds == 2 and first.total_rounds == 3
    assert first.accuracy == 0.5 and first.coverage == pytest.approx(2 / 3)
    assert first.brier_score == pytest.approx(((0.8 - 1) ** 2 + 0.7**2) / 2)
    assert first.accuracy_interval is not None and first.accuracy_interval[0] < 0.5 < first.accuracy_interval[1]
    assert second.accuracy == 1.0 and second.scored_rounds == 1
    empty = score_decisions((), ("first",))[0]
    assert empty.accuracy is None and empty.brier_score is None and empty.accuracy_interval is None


@pytest.mark.parametrize(
    ("status", "header", "retryable", "delay"),
    [
        (HTTPStatus.FORBIDDEN, "7", False, 7.0),
        (HTTPStatus.TOO_MANY_REQUESTS, "7", True, 7.0),
        (HTTPStatus.SERVICE_UNAVAILABLE, "Thu, 01 Jan 2026 00:00:10 GMT", True, 10.0),
        (HTTPStatus.SERVICE_UNAVAILABLE, "invalid", True, 0.0),
        (HTTPStatus.TOO_MANY_REQUESTS, "inf", True, 0.0),
        (HTTPStatus.TOO_MANY_REQUESTS, "1.5", True, 0.0),
    ],
)
def test_read_retry_classification_and_server_minimum_delay(status: HTTPStatus, header: str, retryable: bool, delay: float) -> None:
    """
    Respect server cooldowns while preserving permanent-denial and malformed-header distinctions.

    Args:
        status (HTTPStatus): Synthetic HTTP failure category.
        header (str): Numeric, HTTP-date or malformed minimum retry delay.
        retryable (bool): Expected read-only retry admission.
        delay (float): Expected minimum finite delay at the explicit test clock.

    Returns:
        None: Permanent denials do not retry; valid server minimums retain their units.
    """
    request = httpx.Request("GET", "https://game.example/events")
    response = httpx.Response(status, request=request, headers={"Retry-After": header})
    error = GameError("Synthetic sanitized read failure")
    error.__cause__ = httpx.HTTPStatusError("Synthetic response", request=request, response=response)
    assert acquisition._retryable(error) is retryable
    assert acquisition._retry_after(error, datetime(2026, 1, 1, tzinfo=UTC)) == delay


def test_zero_progress_and_expired_budget_stop_without_unbounded_reconnects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Bound clean EOF loops and stop an expired campaign before another capture.

    Args:
        tmp_path (Path): Isolated empty study.
        monkeypatch (pytest.MonkeyPatch): Synthetic empty stream and nonblocking delay recorder.

    Returns:
        None: Five empty connections stop, and no extra attempt occurs after the deadline.
    """
    (tmp_path / "data").mkdir()
    calls = 0
    delays: list[float] = []

    def empty_capture(
        config: PlayerConfig,
        output: Path,
        *,
        rounds: int = 100,
        seconds: float = 3600,
        on_market: Callable[[Trajectory, int, GameState], None] | None = None,
        on_round: Callable[[Trajectory], None] | None = None,
    ) -> int:
        """
        Simulate a successful HTTP connection that ends before an independent drop.

        Args:
            config (PlayerConfig): Unused synthetic observer.
            output (Path): Unused raw destination.
            rounds (int): Requested target.
            seconds (float): Bounded connection budget.
            on_market (Callable[[Trajectory, int, GameState], None] | None): Unused forecast callback.
            on_round (Callable[[Trajectory], None] | None): Unused settlement callback.

        Returns:
            int: Zero independent drops.
        """
        nonlocal calls
        calls += 1
        return 0

    monkeypatch.setattr(acquisition, "fetch_board", lambda origin: canonical_board())
    monkeypatch.setattr(acquisition, "capture_rounds", empty_capture)
    monkeypatch.setattr(time, "sleep", delays.append)
    config = PlayerConfig("https://game.example", "00000000-0000-4000-8000-000000000001")
    settings = MatrixSettings(training_rounds=4, test_rounds=1, depths=(1,), seeds=(7,), epochs=1)
    with pytest.raises(GameError, match="Five bounded"):
        acquisition.collect_cohort(
            config, tmp_path / "raw", tmp_path, target=4, settings=settings, deadline=time.monotonic() + 60, phase="training"
        )
    assert calls == 5 and delays == [2.0, 4.0, 8.0, 16.0]
    with pytest.raises(GameError, match="expired"):
        acquisition.collect_cohort(
            config, tmp_path / "raw", tmp_path, target=4, settings=settings, deadline=time.monotonic() - 1, phase="training"
        )
    assert calls == 5


@pytest.mark.parametrize("defect", ["keys", "closed", "before-freeze", "naive-time", "future-frame", "line-budget"])
def test_common_batch_evidence_rejects_invalid_admission(tmp_path: Path, matrix_rounds: tuple[Trajectory, ...], defect: str) -> None:
    """
    Keep malformed, closed-market, premature and unobserved prefixes out of published accuracy.

    Args:
        tmp_path (Path): Isolated common-batch evidence.
        matrix_rounds (tuple[Trajectory, ...]): Independent synthetic adapter fixtures.
        defect (str): Deliberate admission failure to introduce after validating a good record.

    Returns:
        None: Latest common cutoffs and explicit missing drops are retained; invalid evidence fails.
    """
    training = matrix_rounds[:4]
    testing = matrix_rounds[4:6]
    frozen = FrozenMatrix(
        "2026-01-01T00:00:00+00:00",
        "a" * 64,
        tuple(item.round_id for item in training),
        tuple(motion_fingerprint(item) for item in training),
        "data/live",
        (MethodBinding("reference", "neutral", "", ""),),
    )
    path = tmp_path / "data/live-batches/connection-fixture.jsonl"
    path.parent.mkdir(parents=True)
    batches = [
        ForecastBatch(testing[0].round_id, frame, True, "2026-01-02T00:00:00+00:00", 0.01, {"reference": probability})
        for frame, probability in ((2, 0.1), (60, 0.9), (15, 0.2))
    ]
    path.write_text("".join(json.dumps(cattrs.unstructure(batch)) + "\n" for batch in batches))
    decisions = decisions_from_batches(tmp_path, frozen, testing)
    assert decisions[0].frame == 60 and decisions[0].probabilities["reference"] == 0.9
    assert decisions[1].frame is None and decisions[1].probabilities["reference"] is None
    payload = cattrs.unstructure(batches[-1])
    if defect == "keys":
        payload["probabilities"] = {"different": 0.5}
    elif defect == "closed":
        payload["observed_betting_open"] = False
    elif defect == "before-freeze":
        payload["committed_utc"] = "2025-12-31T23:59:59+00:00"
    elif defect == "naive-time":
        payload["committed_utc"] = "2026-01-02T00:00:00"
    elif defect == "future-frame":
        payload["frame"] = len(testing[0].samples) + 100
    path.write_text(" " * (128 * 1024 + 1) if defect == "line-budget" else json.dumps(payload) + "\n")
    with pytest.raises(ValueError, match="[Mm]atrix"):
        decisions_from_batches(tmp_path, frozen, testing)


def test_matrix_collects_then_fits_every_variant_before_later_shared_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, matrix_rounds: tuple[Trajectory, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Exercise the complete pipeline through a synthetic collector without spending or external access.

    Args:
        tmp_path (Path): Isolated study and generated figure/table evidence.
        monkeypatch (pytest.MonkeyPatch): Synthetic stream and abstaining server-reference boundaries.
        matrix_rounds (tuple[Trajectory, ...]): Distinct canonical-board test fixtures.
        capsys (pytest.CaptureFixture[str]): Machine-readable query outputs.

    Returns:
        None: Full training membership, exact common cutoffs, abstentions, replay, queries and lock ownership are asserted.
    """
    output = tmp_path / "study"
    phases = []
    settings = MatrixSettings(training_rounds=4, test_rounds=3, depths=(1, 10), seeds=(7,), epochs=1, prediction_stride=1)

    def abstain(trajectory: Trajectory, frame: int) -> ForecastValue:
        """
        Preserve a synthetic server-model abstention at every shared cutoff.

        Args:
            trajectory (Trajectory): Unused current public fixture.
            frame (int): Unused announced cutoff.

        Returns:
            ForecastValue: Explicit unavailable evidence.
        """
        return ForecastValue(None, "Synthetic adapter abstention")

    def reference() -> ForecastMethod:
        """
        Supply the same fixed synthetic reference before and after freezing.

        Returns:
            ForecastMethod: Deterministic nonspending test adapter.
        """
        return ForecastMethod("server-mesh", abstain, (), (), "not-fitted", "f" * 64, "Synthetic test reference")

    def capture(
        config: PlayerConfig,
        directory: Path,
        *,
        rounds: int = 100,
        seconds: float = 3600,
        on_market: Callable[[Trajectory, int, GameState], None] | None = None,
        on_round: Callable[[Trajectory], None] | None = None,
    ) -> int:
        """
        Announce controlled open/closed prefixes, then save settlement after every forecast.

        Args:
            config (PlayerConfig): Synthetic runtime observer.
            directory (Path): Owned raw cohort destination.
            rounds (int): Remaining complete target.
            seconds (float): Positive bounded connection budget.
            on_market (Callable[[Trajectory, int, GameState], None] | None): Shared live matrix observer, absent in training.
            on_round (Callable[[Trajectory], None] | None): Publication and settlement observer.

        Returns:
            int: Complete synthetic adapter examples saved.
        """
        assert on_round is not None and seconds > 0
        directory.mkdir(parents=True, exist_ok=True)
        testing = on_market is not None
        phases.append("test" if testing else "training")
        selected = matrix_rounds[4:] if testing else matrix_rounds[:4]
        assert len(selected) == rounds
        if testing:
            assert (output / "data/frozen-matrix.json").exists()
            for path in (output / "data/models").glob("*.json"):
                model, ids = load_model(path)
                assert len(ids) == 4 and model.network.hidden_layers in {(32,), (32,) * 10}
        for trajectory in selected:
            if on_market is not None:
                snapshot = evolve(
                    trajectory,
                    complete=False,
                    result_added=False,
                    outcome=None,
                    incomplete_reason="Synthetic live prefix",
                    arrivals=(Arrival(1.0, 60, 0, len(trajectory.samples)),),
                )
                state = GameState(True, True, MarketPrices(0.5, 0.5), frame=2)
                on_market(snapshot, 2, state)
                on_market(snapshot, 60, evolve(state, frame=60))
                on_market(snapshot, len(trajectory.samples) - 1, evolve(state, betting_open=False))
            save_trajectory(trajectory, directory / f"round-{trajectory.round_id}.json")
            on_round(trajectory)
        return len(selected)

    monkeypatch.setattr(acquisition, "fetch_board", lambda origin: canonical_board())
    monkeypatch.setattr(acquisition, "capture_rounds", capture)
    monkeypatch.setattr(fitting, "server_method", reference)
    config = PlayerConfig("https://game.example", "00000000-0000-4000-8000-000000000001")
    report = run_matrix(config, output, settings, source_revision="a" * 40)
    assert phases == ["training", "test"]
    assert len(report.frozen.training_ids) == 4 and len(report.scores) == 17
    assert len(report.decisions) == 3 and all(item.frame == 60 for item in report.decisions)
    assert all(score.scored_rounds == 3 for score in report.scores if score.key.startswith("nn-"))
    assert next(score for score in report.scores if score.key == "server-mesh").accuracy is None
    assert report.common_round_ids == () and all(score.accuracy is None for score in report.matched_scores)
    restored = read_record(output / "data/matrix-report.json", MatrixReport)
    assert restored == report
    assert run_matrix(config, output, settings, source_revision="a" * 40) == report
    assert phases == ["training", "test"]
    with (output / "accuracy-matrix.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 17 and sum(row["category"] == "neural" for row in rows) == 10
    assert sum(row["category"] == "boundary" for row in rows) == 4
    assert all(
        method.strategy is not None and method.parameter_count == 0 for method in report.frozen.methods if method.category == "boundary"
    )
    assert {row["method"] for row in rows} == {method.key for method in report.frozen.methods}
    for name in ("depth-accuracy.png", "depth-brier.png"):
        assert (output / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert main(["matrix-study", "--output", str(output), "status", "--tail", "2"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["results_available"] is True and len(status["recent_progress"]) == 2
    assert main(["matrix-study", "--output", str(output), "results", "--method-prefix", "nn-", "--limit", "2"]) == 0
    results = json.loads(capsys.readouterr().out)
    assert results["total_methods"] == 10 and len(results["rows"]) == 2
    with study_lock(output), pytest.raises(ValueError, match="Another process"):
        with study_lock(output):
            pass
    with pytest.raises(ValueError, match="unchanged"):
        run_matrix(config, output, evolve(settings, epochs=2), source_revision="a" * 40)


def test_predeclared_matrix_rejects_missing_training_and_invalid_budgets(tmp_path: Path, matrix_rounds: tuple[Trajectory, ...]) -> None:
    """
    Stop incomplete training, excess depth and excessive parameter work before any live test.

    Args:
        tmp_path (Path): Isolated empty campaign.
        matrix_rounds (tuple[Trajectory, ...]): Independent synthetic adapter fixtures.

    Returns:
        None: No model is fitted before the exact corpus target and no invalid workload is admitted.
    """
    settings = MatrixSettings()
    manifest = MatrixManifest(1, "2026-01-01T00:00:00+00:00", "a" * 40, "b" * 64, "https://game.example", "data/training", settings)
    with pytest.raises(ValueError, match="full predeclared"):
        fitting.fit_matrix(tmp_path, manifest, matrix_rounds, deadline=time.monotonic() + 60)
    with pytest.raises(ValueError, match="depths"):
        MatrixSettings(depths=(1, 1))
    with pytest.raises(ValueError, match="parameter"):
        MatrixSettings(width=128)
    with pytest.raises(ValueError, match="budgets"):
        MatrixSettings(total_seconds=float("inf"))


def test_audit_segments_preserve_records_and_bound_disk_use(tmp_path: Path) -> None:
    """
    Rotate complete UTF-8 records losslessly and preserve earlier evidence when aggregate budgets are exhausted.

    Args:
        tmp_path (Path): Isolated bounded audit directory.

    Returns:
        None: Segment size, record order, close ownership and aggregate limits are independently asserted.
    """
    lines = [json.dumps({"index": index, "value": "\u00e9"}, ensure_ascii=False) + "\n" for index in range(5)]
    with audit_segments(tmp_path, "fixture", maximum_bytes=64, maximum_total_bytes=200) as writer:
        for line in lines:
            assert writer.write(line) == len(line)
            writer.flush()
    paths = sorted(tmp_path.glob("connection-fixture-*.jsonl"))
    assert len(paths) > 1 and all(path.stat().st_size <= 64 for path in paths)
    assert b"".join(path.read_bytes() for path in paths) == "".join(lines).encode()
    with pytest.raises(ValueError, match="closed"):
        writer.write("another\n")
    before = {path.name: path.read_bytes() for path in paths}
    with audit_segments(tmp_path, "retry", maximum_bytes=64, maximum_total_bytes=200) as retry:
        with pytest.raises(ValueError, match="budget"):
            retry.write("x" * 64)
    assert {path.name: path.read_bytes() for path in paths} == before
    assert not tuple(tmp_path.glob("connection-retry-*.jsonl"))


def test_matrix_recorder_consumes_buffers_and_releases_round_ownership(matrix_rounds: tuple[Trajectory, ...]) -> None:
    """
    Keep long live comparisons bounded to current batch and round state without losing committed evidence.

    Args:
        matrix_rounds (tuple[Trajectory, ...]): Independent synthetic adapter fixtures.

    Returns:
        None: Abandoned/completed caches release once and durable common batches retain their probabilities.
    """
    released: list[str] = []

    def predict(trajectory: Trajectory, frame: int) -> ForecastValue:
        """
        Supply one fixed public probability without retaining fixture state.

        Args:
            trajectory (Trajectory): Unused public fixture.
            frame (int): Unused common cutoff.

        Returns:
            ForecastValue: Fixed valid probability.
        """
        return ForecastValue(0.75)

    method = ForecastMethod("reference", predict, (), (), "not-fitted", "", "Synthetic reference", release_round=released.append)
    events, batches = io.StringIO(), io.StringIO()
    recorder = ComparisonRecorder((method,), events, 1)
    observer = MatrixRecorder(recorder, batches)
    state = GameState(True, True, MarketPrices(0.5, 0.5), frame=2)
    for trajectory in matrix_rounds[:2]:
        snapshot = evolve(trajectory, arrivals=(Arrival(1.0, 2, 0, len(trajectory.samples)),))
        observer.observe(snapshot, 2, state)
        assert recorder.predictions["reference"] == []
    assert released == [matrix_rounds[0].round_id]
    observer.settle(matrix_rounds[1])
    assert released == [item.round_id for item in matrix_rounds[:2]]
    assert recorder.completed == {} and recorder.last_frames == {} and observer.active_round is None
    records = [json.loads(line) for line in batches.getvalue().splitlines()]
    assert len(records) == 2 and all(record["probabilities"] == {"reference": 0.75} for record in records)
    assert not events.closed and not batches.closed


def test_server_reference_releases_its_owned_posterior(matrix_rounds: tuple[Trajectory, ...]) -> None:
    """
    Verify real server-mesh cache release without changing its deterministic conditional forecast.

    Args:
        matrix_rounds (tuple[Trajectory, ...]): Canonical synthetic solver fixtures.

    Returns:
        None: A fresh posterior after repeated release reproduces the original first-prefix evidence.
    """
    method = server_method()
    first = method.predict(matrix_rounds[0], 2)
    assert method.release_round is not None
    method.release_round(matrix_rounds[0].round_id)
    method.release_round(matrix_rounds[0].round_id)
    assert method.predict(matrix_rounds[0], 2) == first
