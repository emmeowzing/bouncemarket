"""
Verify settled-only fitting, frozen validation, versioned promotion and owned trainer cancellation.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Literal

import pytest
from attrs import evolve
from bouncemarket import env
from bouncemarket.cli.lifecycle import cancellation_scope
from bouncemarket.learning.online import OnlineLearner, ValidationScore
from bouncemarket.learning.online_worker import TrainingRequest, run_request
from bouncemarket.learning.training import train_model
from bouncemarket.studies.live.market import MarketQuote
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.studies.live.session import SessionMetrics
from bouncemarket.trajectories.serialization import load_trajectory, save_trajectory

from tests.support import analytic_round


def test_adopted_checkpoint_restarts_after_window_eviction_with_frozen_exclusions(tmp_path: Path) -> None:
    """
    Restart the actual worker artifact while retaining historical exclusions beyond its bounded fitting window.

    Args:
        tmp_path (Path): Synthetic original, first-run and restarted learning directories.

    Returns:
        None: Stable adopted weights, pinned anchors, fixed validation and immutable historical prefixes survive restart.
    """
    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.fingerprints import motion_fingerprint

    model, data, _ = _source(tmp_path)
    live = tuple(analytic_round(f"checkpoint-{index}", x=70 + index * 3) for index in range(5))
    with OnlineLearner(model, (data,), tmp_path / "first", device="cpu", epochs=2, every=100, window=6) as learner:
        original = learner.checkpoint.read_bytes()
        anchors = learner._anchors
        for item in live[:4]:
            learner.observe_settlement(item)
        learner.every = 1
        learner.poll()
        assert learner._process is not None and learner._process.wait(timeout=45) == 0
        learner.every = 100
        learner.poll()
        candidate = tmp_path / "first/candidate-0001.json"
        payload = json.loads(candidate.read_bytes())
        assert payload["initialization"] == "copied checkpoint weights; fresh optimizer"
        assert payload["online"]["lineage"]["count"] == 8

        # A later admission must never extend an already completed model's exclusion prefix.
        learner.observe_settlement(live[4])
        learner._pending = candidate, ValidationScore(0, 1)
        adopted = learner.adopt()
        assert adopted is not None and live[0].round_id in adopted.training_ids
        assert live[4].round_id not in adopted.training_ids
        assert motion_fingerprint(live[0]) in adopted.training_fingerprints
        assert learner.checkpoint.read_bytes() == candidate.read_bytes() != original
        assert (tmp_path / "first/initial.json").read_bytes() == original
        checkpoint = learner.checkpoint
        _, exclusions = load_model(checkpoint, device="cpu")
        assert exclusions == adopted.training_ids

    with OnlineLearner(checkpoint, (), tmp_path / "second", device="cpu", epochs=2, every=100, window=6) as resumed:
        assert resumed.checkpoint.read_bytes() == checkpoint.read_bytes()
        assert resumed._anchors == anchors and resumed._original_count == 4
        assert tuple(item.round_id for item in resumed._training) == (*anchors, live[2].round_id, live[3].round_id)
        assert tuple(Path(path).name for path in resumed._paths) == tuple(item["file"] for item in payload["online"]["training"])
        resumed.observe_settlement(live[0])
        assert len(resumed._known) == 10
        with pytest.raises(ValueError, match="conflicting settlement"):
            resumed.observe_settlement(evolve(live[0], outcome="left" if live[0].outcome == "right" else "right"))
        resumed.observe_settlement(live[4])
        resumed.every = 1
        resumed.poll()
        assert resumed._process is not None and resumed._process.wait(timeout=45) == 0
        resumed.every = 100
        resumed.poll()
        assert json.loads((tmp_path / "second/result-0001.json").read_text())["lineage_count"] == 9

    # Modifying a bound prefix invalidates every checkpoint that depends on those bytes.
    journal = checkpoint.parent / "training-lineage.jsonl"
    content = journal.read_bytes()
    journal.write_bytes(content.replace(b"checkpoint-0", b"checkpoint-X", 1))
    with pytest.raises(ValueError, match="prefix changed"):
        load_model(checkpoint, device="cpu")


def test_warm_initialization_copies_weights_and_preserves_random_state(tmp_path: Path) -> None:
    """
    Compare continued fitting against an independent fresh fit without mutating caller-owned tensors or random state.

    Args:
        tmp_path (Path): Synthetic model and training-source directory.

    Returns:
        None: Continued fitting depends on adopted tensors, preserves the caller and leaves the global RNG untouched.
    """
    import torch
    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.examples import _rows
    from bouncemarket.learning.network import train_classifier

    source, _, rounds = _source(tmp_path)
    incumbent, _ = load_model(source, device="cpu")
    state = {name: value.clone() for name, value in incumbent.state_dict().items()}
    random = torch.get_rng_state().clone()
    features, labels = _rows(rounds, incumbent.specification)
    continued = train_classifier(
        features,
        labels,
        seed=91,
        epochs=2,
        specification=incumbent.specification,
        network=incumbent.network,
        device="cpu",
        initial_model=incumbent,
    )
    fresh = train_classifier(
        features, labels, seed=91, epochs=2, specification=incumbent.specification, network=incumbent.network, device="cpu"
    )
    assert torch.equal(random, torch.get_rng_state())
    assert all(torch.equal(value, incumbent.state_dict()[name]) for name, value in state.items())
    assert any(not torch.equal(value, fresh.state_dict()[name]) for name, value in continued.state_dict().items())


def test_first_signal_during_spawn_and_repeated_signals_during_join_reap_the_owned_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """
    Establish child ownership before propagating a real early SIGINT and finish cleanup through repeated requests.

    Args:
        tmp_path (Path): Synthetic model/cohort and worker diagnostics.
        monkeypatch (pytest.MonkeyPatch): Controlled actual child creation and real cleanup signals.
        capfd (pytest.CaptureFixture[str]): Direct signal-safe stderr waiting notices.

    Returns:
        None: All three signals are issued, the child is collected, and cooperative shutdown is retained.
    """
    model, data, _ = _source(tmp_path)
    original_popen = subprocess.Popen
    created: list[subprocess.Popen[bytes]] = []
    original_waits: list[Callable[[float | None], int]] = []
    pulses: list[str] = []
    fixture = Path(__file__).parent / "fixtures/owned_cancel_worker.py"

    def launch(arguments: list[str], *, stdout: TextIO, stderr: int, env: dict[str, str]) -> subprocess.Popen[bytes]:
        """
        Deliver the first signal after OS creation and before the caller receives its process handle.

        Args:
            arguments (list[str]): Real learner request command, replaced only by the bounded owned fixture.
            stdout (TextIO): Caller-owned private diagnostic sink.
            stderr (int): Requested combined diagnostic routing.
            env (dict[str, str]): Existing sanitized worker environment.

        Returns:
            subprocess.Popen[bytes]: Live owned child after the deferred signal has been recorded.
        """
        child = original_popen([sys.executable, str(fixture)], stdout=subprocess.PIPE, stderr=stdout, env=env)
        created.append(child)
        original_wait = child.wait
        original_waits.append(original_wait)
        assert child.stdout is not None and child.stdout.readline() == b"READY\n"

        def wait(timeout: float | None = None) -> int:
            """
            Deliver repeated real requests while the owner is collecting its child.

            Args:
                timeout (float | None): Existing bounded shutdown allowance.

            Returns:
                int: Actual collected child exit status.
            """
            for _ in range(2):
                pulses.append("cleanup")
                signal.raise_signal(signal.SIGINT)
            return original_wait(timeout)

        monkeypatch.setattr(child, "wait", wait)
        pulses.append("startup")
        signal.raise_signal(signal.SIGINT)
        return child

    monkeypatch.setattr("bouncemarket.learning.online.subprocess.Popen", launch)
    learner = OnlineLearner(model, (data,), tmp_path / "interrupted", device="cpu", epochs=2, every=1)
    try:
        with cancellation_scope(), pytest.raises(KeyboardInterrupt), learner:
            learner.observe_settlement(analytic_round("fresh-signal", x=70))
        assert pulses == ["startup", "cleanup", "cleanup"]
        assert len(created) == 1 and created[0].poll() == 0 and learner._process is None
        assert not json.loads((tmp_path / "interrupted/shutdown.json").read_text())["forced_termination"]
        assert "Waiting for" in capfd.readouterr().err
    finally:
        # A failing regression must still collect its own fixture, independently of the behavior under test.
        for child, original_wait in zip(created, original_waits, strict=True):
            if child.poll() is None:
                child.terminate()
            original_wait(5)
            if child.stdout is not None:
                child.stdout.close()


def test_live_training_rolls_recent_inputs_and_preserves_original_bindings(tmp_path: Path) -> None:
    """
    Continue real candidate fitting after the bounded window fills while retaining lifetime duplicate evidence.

    Args:
        tmp_path (Path): Synthetic original sources and immutable rolling-worker records.

    Returns:
        None: Original anchors and validation persist, evicted inputs stay on disk, and the latest window fits successfully.
    """
    model, data, _ = _source(tmp_path)
    with OnlineLearner(model, (data,), tmp_path / "rolling", device="cpu", epochs=2, every=100, window=6) as learner:
        original_ids = tuple(item.round_id for item in learner._training)
        validation = (tmp_path / "rolling/validation.json").read_bytes()
        live = tuple(analytic_round(f"live-{index}", x=70 + 3 * index) for index in range(8))
        for item in live[:2]:
            learner.observe_settlement(item)
        submitted_paths = tuple(learner._paths)
        submitted_bytes = tuple(Path(path).read_bytes() for path in submitted_paths)
        for item in live[2:]:
            learner.observe_settlement(item)
        assert tuple(item.round_id for item in learner._training) == (*original_ids, "live-6", "live-7")
        assert len(learner._training) == len(learner._paths) == 6
        assert tuple(Path(path).read_bytes() for path in submitted_paths) == submitted_bytes
        assert (tmp_path / "rolling/validation.json").read_bytes() == validation
        assert len(learner._known) == 14 and all(isinstance(value, str) for value in learner._known.values())

        # Evicting a fitting input never permits it to become a fresh labeled observation.
        learner.observe_settlement(live[0])
        opposite: Literal["left", "right"] = "left" if live[0].outcome == "right" else "right"
        with pytest.raises(ValueError, match="conflicting settlement"):
            learner.observe_settlement(evolve(live[0], outcome=opposite))
        with pytest.raises(ValueError, match="identity changed"):
            learner.observe_settlement(analytic_round(live[0].round_id, x=99))
        assert len(learner._known) == 14

        learner.every = 1
        learner.poll()
        process = learner._process
        assert process is not None and process.wait(timeout=45) == 0
        learner.poll()
        request = json.loads((tmp_path / "rolling/request-0001.json").read_text())
        result = json.loads((tmp_path / "rolling/result-0001.json").read_text())
        assert result["training_rounds"] == 6 and result["validation_rounds"] == 2
        assert [load_trajectory(Path(path)).round_id for path in request["training"]] == [*original_ids, "live-6", "live-7"]
    shutdown = json.loads((tmp_path / "rolling/shutdown.json").read_text())
    assert shutdown["training_window"] == shutdown["retained_training_rounds"] == 6


def test_training_window_rejects_invalid_limits_before_initialization(tmp_path: Path) -> None:
    """
    Reject unsupported fitting-window controls before any source lookup, accelerator work or output creation.

    Args:
        tmp_path (Path): Unused output destination for invalid controls.

    Returns:
        None: Out-of-domain limits leave no worker state behind.
    """
    for window in (3, 10001, True):
        with pytest.raises(ValueError, match="training-window"):
            OnlineLearner(None, (), tmp_path / str(window), device="cpu", epochs=2, every=1, window=window)
        assert not (tmp_path / str(window)).exists()


if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TextIO

    from bouncemarket.trajectories.records import Trajectory


def _source(directory: Path) -> tuple[Path, Path, tuple[Trajectory, ...]]:
    """
    Save an independent analytic cohort with an explicit original validation partition.

    Args:
        directory (Path): Owned temporary source root.

    Returns:
        tuple[Path, Path, tuple[Trajectory, ...]]: Portable incumbent, stored cohort directory and complete records.
    """
    data = directory / "data"
    data.mkdir()
    rounds = tuple(analytic_round(f"base-{index}", x=x) for index, x in enumerate((20, 30, 40, 140, 150, 160)))
    for index, item in enumerate(rounds):
        save_trajectory(item, data / f"round-{index}.json")
    model = directory / "original.json"
    stored = tuple(load_trajectory(data / f"round-{index}.json") for index in range(len(rounds)))
    train_model(stored, model, epochs=2, validation_ids=("base-1", "base-4"))
    return model, data, rounds


@pytest.mark.parametrize(
    ("candidate", "expected"),
    ((ValidationScore(0.19, 0.8), True), (ValidationScore(0.2, 0.9), False), (ValidationScore(0.1, 0.7), False)),
)
def test_fixed_gate_requires_brier_improvement_without_accuracy_regression(candidate: ValidationScore, expected: bool) -> None:
    """
    Keep the reviewed numerical promotion rule independent of betting profit or a newer live label.

    Args:
        candidate (ValidationScore): Hypothetical fixed-cohort candidate.
        expected (bool): Declared admission outcome.

    Returns:
        None: Ties, worse Brier and lower accuracy retain the incumbent.
    """
    assert candidate.improves(ValidationScore(0.2, 0.8)) is expected
    with pytest.raises(ValueError, match="finite"):
        ValidationScore(float("nan"), 1.0)


def test_background_training_uses_settled_rounds_and_fixed_validation(tmp_path: Path) -> None:
    """
    Complete a real isolated CPU fit while preserving the parent model and immutable partitions.

    Args:
        tmp_path (Path): Exclusive source, request, model and diagnostic destinations.

    Returns:
        None: The child is reaped, candidate receipts bind unchanged validation and no model changes before explicit adoption.
    """
    model, data, rounds = _source(tmp_path)
    with OnlineLearner(model, (data,), tmp_path / "learning", device="cpu", epochs=2, every=1) as learner:
        original_score = learner.score
        learner.observe_settlement(rounds[1])
        learner.observe_settlement(evolve(analytic_round("partial", x=70), complete=False, incomplete_reason="Missing start"))
        assert learner._process is None
        new = analytic_round("live-new", x=75)
        learner.observe_settlement(new)
        process = learner._process
        assert process is not None and learner.promotions == 0
        # An additional independent settlement coalesces without creating a second trainer.
        learner.observe_settlement(analytic_round("next-live", x=80))
        assert learner._process is process
        assert process.wait(timeout=45) == 0
        # Suppress a second fit here; its coalesced input is asserted in the retained next-round counter.
        assert learner._new_rounds == 1
        learner.every = 2
        learner.poll()
        assert learner._process is None and learner.completed_fits == 1 and learner.score == original_score
        request = json.loads((tmp_path / "learning/request-0001.json").read_text())
        result = json.loads((tmp_path / "learning/result-0001.json").read_text())
        assert len(request["training"]) == result["training_rounds"] == 5
        assert len(request["validation"]) == result["validation_rounds"] == 2
        frozen = json.loads((tmp_path / "learning/validation.json").read_text())
        assert result["validation_sha256"] == frozen["validation_sha256"]
        assert learner.promotions == 0
        learner._pending = (tmp_path / "learning/candidate-0001.json", ValidationScore(0.0, 1.0))
        replacement = learner.adopt()
        assert replacement is not None and learner.promotions == 1
        assert len(replacement.training_ids) == 5 and replacement.source_sha256 == result["candidate_sha256"]
        assert learner.adopt() is None
    shutdown = json.loads((tmp_path / "learning/shutdown.json").read_text())
    assert not shutdown["forced_termination"] and shutdown["completed_fits"] == 1
    assert (tmp_path / "learning/worker-0001.log").stat().st_mode & 0o077 == 0


def test_changed_identity_and_missing_sources_fail_before_training(tmp_path: Path) -> None:
    """
    Prevent an old identity from admitting new motion and require all original development bindings.

    Args:
        tmp_path (Path): Synthetic original model and source records.

    Returns:
        None: Admission fails without opening a game stream or publishing a trained candidate.
    """
    model, data, _ = _source(tmp_path)
    with pytest.raises(ValueError, match="dataset"):
        OnlineLearner(model, (tmp_path / "absent",), tmp_path / "missing", device="cpu", epochs=2, every=1)
    with OnlineLearner(model, (data,), tmp_path / "learning", device="cpu", epochs=2, every=1) as learner:
        with pytest.raises(ValueError, match="identity changed"):
            learner.observe_settlement(analytic_round("base-0", x=77))
        assert learner._process is None


def test_shutdown_cancels_and_reaps_an_active_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exercise bounded cooperative termination and forced cleanup without sleep-dependent process races.

    Args:
        tmp_path (Path): Synthetic source and private cleanup receipt destination.
        monkeypatch (pytest.MonkeyPatch): Controlled subprocess state and termination acknowledgements.

    Returns:
        None: TERM precedes KILL and a final wait, forced termination is explicit and repeated close is safe.
    """
    model, data, _ = _source(tmp_path)
    calls: list[str] = []

    class Child:
        """
        Model a child that requires forced cleanup after a bounded cooperative cancellation.
        """

        def poll(self) -> None:
            """
            Report active work until the runtime owner requests cleanup.

            Returns:
                None: The synthetic child is running.
            """
            return None

        def terminate(self) -> None:
            """
            Record the cooperative stop request.

            Returns:
                None: Appends one TERM observation.
            """
            calls.append("term")

        def kill(self) -> None:
            """
            Record the forced fallback.

            Returns:
                None: Appends one KILL observation.
            """
            calls.append("kill")

        def wait(self, timeout: float) -> int:
            """
            Fail the cooperative wait and acknowledge only the final bounded reap.

            Args:
                timeout (float): Owner-selected cleanup budget.

            Returns:
                int: Synthetic terminated exit status after the forced fallback.

            Raises:
                subprocess.TimeoutExpired: On the cooperative first wait only.
            """
            calls.append(f"wait-{timeout}")
            if timeout == 10:
                raise subprocess.TimeoutExpired("synthetic-child", timeout)
            return -9

    credentials = ("BOUNCEMARKET_PLAYER_ID", "BOUNCEMARKET_PLAYER_KEY", "BOUNCEMARKET_PLAYER_SALT")
    for name in credentials:
        monkeypatch.setitem(env, name, "synthetic-private-input")

    def launch(arguments: list[str], *, stdout: TextIO, stderr: int, env: dict[str, str]) -> Child:
        """
        Verify credential exclusion at the actual subprocess boundary before supplying its controlled lifecycle.

        Args:
            arguments (list[str]): Worker executable and local request path, with no secret arguments.
            stdout (TextIO): Owned private diagnostics sink.
            stderr (int): Existing combined-diagnostics routing.
            env (dict[str, str]): Child-specific process snapshot.

        Returns:
            Child: Controlled running trainer with explicit cleanup acknowledgements.
        """
        assert not set(credentials).intersection(env)
        assert "synthetic-private-input" not in " ".join(arguments)
        assert not stdout.closed and stderr == subprocess.STDOUT
        return Child()

    monkeypatch.setattr("bouncemarket.learning.online.subprocess.Popen", launch)
    learner = OnlineLearner(model, (data,), tmp_path / "learning", device="cpu", epochs=2, every=1)
    learner.observe_settlement(analytic_round("fresh", x=70))
    learner.close()
    learner.close()
    assert calls == ["term", "wait-10", "kill", "wait-5"]
    assert json.loads((tmp_path / "learning/shutdown.json").read_text())["forced_termination"]


def test_cancelled_worker_stops_before_source_or_accelerator_initialization() -> None:
    """
    Preserve cancellation even when a worker receives its signal before heavy imports or any source file is opened.

    Returns:
        None: A pre-cancelled request with nonexistent inputs exits through the cancellation path without file or GPU work.
    """
    stopped = Event()
    stopped.set()
    request = TrainingRequest(("absent",) * 4, ("absent-validation",), "absent-model", "absent-candidate", "absent-result", "cpu", 2)
    with pytest.raises(InterruptedError, match="before accelerator"):
        run_request(request, stopped)


def test_model_versions_preserve_prequential_training_exclusions() -> None:
    """
    Score a saved forecast against the training bindings of its issuing model after a later model is registered.

    Returns:
        None: The original forecast remains eligible and retains its exact model digest.
    """
    item = analytic_round("future-training")
    metrics = SessionMetrics((), (), "original")
    metrics.observe(MarketQuote(item.round_id, 10, 1, 1, 0.1, 0.4, 0.6, 0.4, 0.6, True, "left", "original"))
    method = ForecastMethod("selected", lambda trajectory, frame: ForecastValue(0.1), (item.round_id,), (), "synthetic", "later", "Later")
    metrics.register_model(method)
    metrics.settle(item)
    assert metrics.summary().scored_rounds == 1
    assert metrics._forecasts[0].model_sha256 == "original"
