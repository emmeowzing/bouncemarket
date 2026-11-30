"""
Verify independent session scoring, immutable background exports and final plot drainage without live orders.
"""

from __future__ import annotations

import json
import signal
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

import numpy as np
import pytest
from attrs import evolve
from bouncemarket.cli.lifecycle import cancellation_scope
from bouncemarket.exceptions import GameError
from bouncemarket.game.account import AccountSummary
from bouncemarket.game.automation import BettingPerformance, BettingSummary
from bouncemarket.learning.fingerprints import motion_fingerprint
from bouncemarket.studies.live.market import MarketQuote
from bouncemarket.studies.live.plotting import SessionPlotter
from bouncemarket.studies.live.session import ForecastOutcome, ForecastSummary, SessionMetrics, SessionSample, SessionSnapshot
from bouncemarket.visualization import betting as rendering
from bouncemarket.visualization.style import save_figure

from tests.support import analytic_round

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _quote(round_id: str, frame: int, probability: float, *, open_market: bool = True) -> MarketQuote:
    """
    Create a synthetic already committed public forecast without a later label.

    Args:
        round_id (str): Independent synthetic capture identity.
        frame (int): Announced causal cutoff.
        probability (float): Fixed right-side probability.
        open_market (bool): Whether the server still admitted orders at this observation.

    Returns:
        MarketQuote: Synthetic public forecast and executable costs.
    """
    return MarketQuote(round_id, frame, frame / 60, frame / 60, probability, 0.4, 0.6, 0.4, 0.6, open_market, None)


def test_session_accuracy_uses_one_preclose_prediction_per_drop() -> None:
    """
    Keep late closed-market predictions and repeated prefixes from inflating the independent sample count.

    Returns:
        None: Exactly two independently settled drops determine the cumulative accuracy and Brier score.
    """
    metrics = SessionMetrics((), (), "synthetic")
    metrics.observe(_quote("won", 2, 0.1))
    metrics.observe(_quote("won", 3, 0.9))
    metrics.observe(_quote("won", 4, 0.1, open_market=False))
    won = evolve(analytic_round("won"), outcome="right")
    metrics.settle(won)
    metrics.settle(won)
    metrics.observe(_quote("won", 5, 0.0))
    metrics.observe(_quote("lost", 3, 0.9))
    metrics.settle(evolve(analytic_round("lost"), outcome="left"))
    summary = metrics.summary()
    assert summary.settled_rounds == summary.scored_rounds == 2
    assert summary.accuracy == 0.5 and summary.brier_score == pytest.approx(0.41)
    snapshot = metrics.sample(BettingSummary(0, 0, 0, 0, 0, 0, 0), 1.0)
    assert snapshot is not None and len(snapshot.forecasts) == 2
    assert snapshot.forecasts[0].frame == 3 and snapshot.forecasts[0].probability_right == 0.9


def test_plot_history_is_retained_without_copying_it_on_every_numerical_change() -> None:
    """
    Project compact per-change samples while preserving full plot history for an explicit export cadence.

    Returns:
        None: Thin snapshots stay fixed in size and a later full snapshot contains each collected independent result.
    """
    metrics = SessionMetrics((), (), "synthetic")
    assert metrics.snapshot() is None
    betting = BettingSummary(0, 0, 0, 0, 0, 0, 0)
    for index in range(3):
        identity = f"plot-history-{index}"
        metrics.observe(_quote(identity, 3, 0.9))
        metrics.settle(evolve(analytic_round(identity), outcome="right"))
        thin = metrics.sample(betting, index, include_history=False)
        assert thin is not None and len(thin.samples) == 1 and thin.forecasts == ()
    full = metrics.snapshot()
    assert full is not None and len(full.samples) == len(full.forecasts) == 3
    assert full.samples[-1].forecast.scored_rounds == 3


def test_long_session_snapshots_keep_latest_sample_and_reuse_exact_score_totals() -> None:
    """
    Keep non-plot snapshots small while preserving complete independent score totals and earlier immutable snapshots.

    Returns:
        None: Every snapshot has one sample, no copied forecast history, and correct cumulative scores after cache invalidation.
    """
    metrics = SessionMetrics((), (), "synthetic", retain_history=False)
    empty = BettingSummary(0, 0, 0, 0, 0, 0, 0)
    first = metrics.sample(empty, 0)
    assert first is not None and len(first.samples) == 1
    previous = metrics.summary()
    for index in range(1, 4):
        identity = f"independent-{index}"
        metrics.observe(_quote(identity, 3, 0.9))
        assert metrics.summary() is previous
        metrics.settle(evolve(analytic_round(identity), outcome="right"))
        current = metrics.summary()
        assert current is metrics.summary() and current is not previous
        assert current.scored_rounds == index and current.accuracy == 1 and current.brier_score == pytest.approx(0.01)
        snapshot = metrics.sample(empty, float(index))
        assert snapshot is not None and len(snapshot.samples) == 1 and not snapshot.forecasts
        assert snapshot.samples[0].elapsed_seconds == index and len(metrics._samples) == 1
        previous = current
    assert first.samples[0].forecast.scored_rounds == 0 and not first.forecasts


def test_session_scoring_preserves_incomplete_overlap_and_missing_counts() -> None:
    """
    Keep excluded drops explicit rather than counting them as incorrect or silently using training examples.

    Returns:
        None: Identity overlap, incomplete motion and missing open forecasts retain separate counts.
    """
    metrics = SessionMetrics(("training",), (), "synthetic")
    metrics.observe(_quote("training", 3, 0.9))
    metrics.settle(analytic_round("training"))
    incomplete = evolve(analytic_round("partial"), complete=False, start_observed=False, incomplete_reason="Synthetic missing launch")
    metrics.observe(_quote("partial", 3, 0.9))
    metrics.settle(incomplete)
    metrics.settle(analytic_round("missing"))
    summary = metrics.summary()
    assert summary.settled_rounds == 3 and summary.scored_rounds == 0
    assert summary.incomplete_rounds == summary.training_overlap_rounds == summary.missing_forecast_rounds == 1
    assert summary.accuracy is summary.brier_score is None


def test_session_scoring_excludes_renamed_training_motion() -> None:
    """
    Apply the existing canonical motion binding rather than relying only on capture IDs.

    Returns:
        None: An identical trajectory under another identity is excluded from the independent session cohort.
    """
    training = analytic_round("training")
    metrics = SessionMetrics((), (motion_fingerprint(training),), "synthetic")
    metrics.observe(_quote("renamed", 3, 0.9))
    metrics.settle(evolve(training, round_id="renamed"))
    assert metrics.summary().training_overlap_rounds == 1 and metrics.summary().scored_rounds == 0


def test_changed_state_sampling_preserves_old_snapshots_and_monotonic_time() -> None:
    """
    Freeze caller-owned numerical histories and avoid a duplicate sample for every video frame.

    Returns:
        None: Old immutable snapshots remain unchanged, time-only updates are ignored and invalid time is rejected.
    """
    metrics = SessionMetrics((), (), "synthetic")
    empty = BettingSummary(0, 0, 0, 0, 0, 0, 0)
    first = metrics.sample(empty, 1.0)
    assert first is not None and len(first.samples) == 1
    assert metrics.sample(empty, 2.0) is None
    with pytest.raises(ValueError, match="monotonic"):
        metrics.sample(empty, 1.5)
    second = metrics.sample(evolve(empty, order_attempts=1, failed_or_unknown_orders=1, worst_case_points_reserved=1), 3.0)
    assert second is not None and len(second.samples) == 2 and len(first.samples) == 1
    for invalid in (float("nan"), float("inf"), -1.0, 2.0):
        with pytest.raises(ValueError, match="monotonic"):
            metrics.sample(empty, invalid)


def _snapshot() -> SessionSnapshot:
    """
    Build a complete synthetic two-share history with actual charges different from its quoted costs.

    Returns:
        SessionSnapshot: Frozen account/return data and two independently selected synthetic model forecasts.
    """
    first_account = AccountSummary(10.0, 10.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 1, "stream")
    final_account = AccountSummary(10.0, 9.65, -0.35, -3.5, 0, 0, 0.0, -0.7, 5, "stream")
    first_performance = BettingPerformance("execution", 0, None, 0, 0, 0.0, 0, 0.0, None, None, None, None)
    final_performance = BettingPerformance("execution", 2, 0.5, 2, 0, 1.35, 1, -0.35, -0.175, 0.35, -0.7, -0.35 / 1.35)
    return SessionSnapshot(
        "live",
        "0" * 64,
        (
            SessionSample(
                0.0,
                ForecastSummary(0, 0, None, None, 0, 0, 0),
                BettingSummary(0, 0, 0, 0, 0, 0, 0, account=first_account, performance=first_performance),
            ),
            SessionSample(
                120.0,
                ForecastSummary(2, 2, 0.5, 0.41, 0, 0, 0),
                BettingSummary(2, 2, 0, 1, 1, 0, 2, account=final_account, performance=final_performance),
            ),
        ),
        (
            ForecastOutcome("won", 1, 3, 0.9, True, True, 0.01),
            ForecastOutcome("lost", 2, 3, 0.9, False, False, 0.81),
        ),
    )


def test_session_plot_export_preserves_metrics_and_actual_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Export real PNGs and inspect source-bound plotted numerical series without opening generated images.

    Args:
        tmp_path (Path): Exclusively owned synthetic export directory.
        monkeypatch (pytest.MonkeyPatch): Figure-data observer before the standard saver clears each figure.

    Returns:
        None: Requested figures, receipt, independent sample counts and actual cash/return series retain their exact inputs.
    """
    observed: dict[str, list[float]] = {}
    original = save_figure

    def save(figure: Figure, path: Path) -> str:
        """
        Observe plotted numeric inputs and delegate normal PNG export without reading an image.

        Args:
            figure (Figure): Fully constructed owned figure.
            path (Path): Exclusive temporary PNG destination.

        Returns:
            str: Standard saver artifact digest.
        """
        for axis in figure.axes:
            for line in axis.lines:
                label = line.get_label()
                if label in {"Server cash", "Starting cash", "Bot settled net (reconciled charges)", "Mean winning share net"}:
                    values = np.asarray(line.get_ydata(), dtype=np.float64).reshape(-1)
                    observed[label] = [float(values[index]) for index in range(values.size)]
        return original(figure, path)

    monkeypatch.setattr(rendering, "save_figure", save)
    output = tmp_path / "plots"
    output.mkdir(mode=0o700)
    snapshot = _snapshot()
    artifacts = rendering.render_session(snapshot, output)
    assert set(artifacts) == {"accuracy.png", "balance.png", "betting.png"}
    assert all(len(digest) == 64 and (output / name).stat().st_size > 0 for name, digest in artifacts.items())
    report = json.loads((output / "session-metrics.json").read_text())
    assert report["session"]["samples"][-1]["forecast"]["scored_rounds"] == 2
    assert report["session"]["samples"][-1]["betting"]["account"]["current_points"] == 9.65
    assert report["artifacts"] == artifacts and report["palette_sha256"]
    assert observed["Server cash"] == [10.0, 9.65]
    assert observed["Starting cash"] == [10.0, 10.0]
    assert observed["Bot settled net (reconciled charges)"] == [0.0, -0.35]
    assert observed["Mean winning share net"][-1] == 0.35
    assert (output / "session-metrics.json").stat().st_mode & 0o077 == 0


def test_plot_worker_coalesces_and_flushes_latest_state_on_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Keep one pending snapshot and join the worker after an interrupted or normal final drain.

    Args:
        tmp_path (Path): New owned plot destination.
        monkeypatch (pytest.MonkeyPatch): Deterministic renderer controlled by synchronization events.

    Returns:
        None: A superseded pending snapshot is skipped and the latest state is rendered before close returns.
    """
    started = Event()
    release = Event()
    seen: list[float] = []

    def render(snapshot: SessionSnapshot, output: Path) -> dict[str, str]:
        """
        Hold the first render while later immutable snapshots replace pending work.

        Args:
            snapshot (SessionSnapshot): Selected immutable worker input.
            output (Path): Newly created owned output directory.

        Returns:
            dict[str, str]: Empty synthetic artifact inventory after explicit release.
        """
        assert output.is_dir()
        seen.append(snapshot.samples[-1].elapsed_seconds)
        started.set()
        assert release.wait(timeout=10)
        return {}

    monkeypatch.setattr(rendering, "render_session", render)
    original = _snapshot()
    first = evolve(original, samples=(evolve(original.samples[-1], elapsed_seconds=0.0),))
    second = evolve(original, samples=(evolve(original.samples[-1], elapsed_seconds=1.0),))
    third = evolve(original, samples=(evolve(original.samples[-1], elapsed_seconds=2.0),))
    owner = SessionPlotter(tmp_path / "plots", 1e300, lambda: 0.0)
    try:
        with owner:
            owner.request(first)
            assert started.wait(timeout=10)
            owner.request(second)
            owner.request(third)
            release.set()
    finally:
        release.set()
        owner.close()
    assert seen == [0.0, 2.0]
    owner.close()
    with pytest.raises(ValueError, match="new plot owner"):
        owner.__enter__()


def test_early_signal_during_plot_worker_startup_collects_the_entering_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Close a real executor when SIGINT arrives before its future reaches the caller's ownership field.

    Args:
        tmp_path (Path): Owned empty plot destination.
        monkeypatch (pytest.MonkeyPatch): Controlled submit boundary and actual main-thread signal.

    Returns:
        None: Entry propagates cancellation only after the worker has been joined and its executor released.
    """
    original_submit = ThreadPoolExecutor.submit

    def submit(executor: ThreadPoolExecutor, function: Callable[[], None]) -> Future[None]:
        """
        Create the real worker and interrupt its owner before returning the future.

        Args:
            executor (ThreadPoolExecutor): Real one-thread owner.
            function (Callable[[], None]): Existing plotting loop.

        Returns:
            Future[None]: Owned worker after the deferred startup signal.
        """
        future = original_submit(executor, function)
        signal.raise_signal(signal.SIGINT)
        return future

    monkeypatch.setattr(ThreadPoolExecutor, "submit", submit)
    owner = SessionPlotter(tmp_path / "early-plots", 10, lambda: 0)
    try:
        with cancellation_scope(), pytest.raises(KeyboardInterrupt):
            owner.__enter__()
        assert owner._executor is None
    finally:
        owner.close()


def test_plot_worker_failure_propagates_and_existing_files_are_preserved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Report export failures and preserve an existing user-selected plot directory.

    Args:
        tmp_path (Path): Isolated existing and new export destinations.
        monkeypatch (pytest.MonkeyPatch): Controlled local I/O failure without any live game transport.

    Returns:
        None: Existing files remain untouched and a failed worker is joined before its error reaches the caller.
    """
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("preserve")
    with pytest.raises(FileExistsError):
        with SessionPlotter(existing, 10.0, lambda: 0.0):
            pytest.fail("An existing plot directory was admitted")
    assert marker.read_text() == "preserve"

    def fail(snapshot: SessionSnapshot, output: Path) -> dict[str, str]:
        """
        Fail one requested local render without touching account or source records.

        Args:
            snapshot (SessionSnapshot): Frozen synthetic numerical input.
            output (Path): Newly owned destination.

        Returns:
            dict[str, str]: Never returned because the controlled export fails.

        Raises:
            OSError: Synthetic disk failure.
        """
        raise OSError("synthetic disk failure")

    monkeypatch.setattr(rendering, "render_session", fail)
    with pytest.raises(OSError, match="synthetic disk failure"):
        with SessionPlotter(tmp_path / "failure", 10.0, lambda: 0.0) as owner:
            owner.request(_snapshot())


def test_plot_failure_does_not_replace_an_existing_order_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Preserve an original unknown-order diagnostic while still joining a failed optional renderer.

    Args:
        tmp_path (Path): New owned synthetic plot destination.
        monkeypatch (pytest.MonkeyPatch): Controlled secondary local export failure.

    Returns:
        None: The primary game error reaches its caller and rendering resources are joined during unwinding.
    """

    def fail(snapshot: SessionSnapshot, output: Path) -> dict[str, str]:
        """
        Fail the optional worker independently of the primary controlled order error.

        Args:
            snapshot (SessionSnapshot): Frozen synthetic measurements.
            output (Path): Owned temporary destination.

        Returns:
            dict[str, str]: Never returned because the controlled disk operation fails.

        Raises:
            OSError: Synthetic secondary export failure.
        """
        raise OSError("synthetic secondary plot error")

    monkeypatch.setattr(rendering, "render_session", fail)
    with pytest.raises(GameError, match="synthetic unknown order"):
        with SessionPlotter(tmp_path / "primary-error", 10.0, lambda: 0.0) as owner:
            owner.request(_snapshot())
            raise GameError("synthetic unknown order")
