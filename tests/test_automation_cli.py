"""
Verify live bet results and diagnostic streams through the real CLI without game access.
"""

from __future__ import annotations

import json
import logging
import shutil
import signal
from collections.abc import Callable
from http import HTTPStatus
from pathlib import Path
from types import TracebackType
from typing import Literal

import pytest
from attrs import evolve
from bouncemarket import env
from bouncemarket.cli.app import main
from bouncemarket.cli.commands import automation as automation_cli
from bouncemarket.cli.parser import build_parser
from bouncemarket.exceptions import GameError, OrderError
from bouncemarket.game import automation, capture
from bouncemarket.game.account import AccountState, ShareHoldings
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.learning.online import ValidationScore
from bouncemarket.studies.live import predictors
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
from bouncemarket.trajectories.records import Arrival, Trajectory

from tests.support import analytic_round


def test_packaged_live_learning_starts_without_ignored_local_captures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Initialize the actual packaged cascade and learner from committed source data through the real CLI.

    Args:
        tmp_path (Path): Clean checkout-shaped source and session directories, with no local captures or player key.
        monkeypatch (pytest.MonkeyPatch): Replace only account configuration and public collection boundaries.
        capsys (pytest.CaptureFixture[str]): Final machine-readable session result.

    Returns:
        None: Real source validation, timing startup and plot cleanup succeed without ignored runtime training inputs.
    """
    from bouncemarket.cli import configuration

    source = Path(__file__).resolve().parents[1] / "datasets/upstream-10000"
    retained = tmp_path / "datasets/upstream-10000"
    shutil.copytree(source, retained)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        configuration,
        "player_config",
        lambda arguments: PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001"),
    )
    collected = []

    def collect(config: PlayerConfig, output: Path, **callbacks: object) -> int:
        """
        Stop after actual local startup without any game connection or settled training admission.

        Args:
            config (PlayerConfig): Synthetic observer, never contacted.
            output (Path): Real locally owned session output.
            **callbacks (object): CLI-owned collection limits and callbacks.

        Returns:
            int: Zero complete drops; initialization and cleanup still execute.
        """
        assert config.base_url == "https://example.test" and output.exists()
        assert callbacks["reconnect"] is True
        collected.append(True)
        return 0

    monkeypatch.setattr(capture, "capture_rounds", collect)
    root = logging.getLogger()
    with monkeypatch.context() as scope:
        scope.setattr(root, "handlers", [])
        scope.setattr(root, "level", root.level)
        try:
            status = main(
                [
                    "--device",
                    "cpu",
                    "auto-bet",
                    "--base-url",
                    "https://example.test",
                    "--max-shares",
                    "2",
                    "--max-points",
                    "2",
                    "--dry-run",
                    "--live-learn",
                    "--training-device",
                    "cpu",
                    "--reuse-player",
                    "--train-every",
                    "10",
                    "--train-epochs",
                    "200",
                    "--plots",
                    "--plot-interval",
                    "10",
                    "--tune-policy",
                    "--output",
                    str(tmp_path / "session"),
                ]
            )
        finally:
            for handler in root.handlers:
                handler.close()
    assert status == 0 and collected == [True] and not (tmp_path / "captures").exists()
    validation = json.loads((tmp_path / "session/learning/validation.json").read_bytes())
    assert validation["original_training_rounds"] == 5625 and len(validation["rounds"]) == 1875
    result = json.loads(next(line for line in capsys.readouterr().out.splitlines() if line.startswith("{")))
    assert result["learning"]["promotions"] == 0
    assert (tmp_path / "session/plots/accuracy.png").is_file()


def test_first_signal_during_normal_cleanup_finishes_the_drain_and_returns_cancellation(capfd: pytest.CaptureFixture[str]) -> None:
    """
    Preserve normal closure when its first and repeated cancellation signals arrive after active work finished.

    Args:
        capfd (pytest.CaptureFixture[str]): Direct stderr waiting notices from actual signal delivery.

    Returns:
        None: Cleanup reaches completion before cancellation propagates, with waiting notices and restored signal ownership.
    """
    from bouncemarket.cli.lifecycle import cancellation_scope

    drained = []
    previous = signal.getsignal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt), cancellation_scope() as cancellation:
        cancellation.begin_cleanup()
        for _ in range(3):
            signal.raise_signal(signal.SIGINT)
        drained.append(True)
    assert drained == [True] and signal.getsignal(signal.SIGINT) == previous
    assert capfd.readouterr().err.count("Waiting for owned command cleanup") == 3


@pytest.mark.parametrize("phase", ["learner", "account"])
def test_early_real_cancellation_keeps_truthful_initial_plots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    """
    Retain plots when the first real Ctrl-C arrives before training or account initialization completes.

    Args:
        tmp_path (Path): Owned empty session outputs.
        monkeypatch (pytest.MonkeyPatch): Synthetic model, account boundary and interrupted learner entry.
        phase (str): Selected early startup boundary.

    Returns:
        None: Cancellation returns 130, all requested figures exist, and zero observed outcomes remain explicit.
    """
    method = ForecastMethod("selected", lambda item, frame: ForecastValue(0.9), (), (), "synthetic", "initial", "Initial")
    monkeypatch.setattr(predictors, "neural_method", lambda path, **kwargs: method)

    class Learner:
        """
        Interrupt owned startup without creating a worker or contacting the game.
        """

        def __init__(
            self, model: Path | None, directories: tuple[Path, ...], output: Path, *, device: str, epochs: int, every: int, window: int
        ) -> None:
            """
            Deliver the selected early cancellation while source admission is starting.

            Args:
                model (Path | None): Selected synthetic model input.
                directories (tuple[Path, ...]): Selected source directories, never read by this fixture.
                output (Path): Owned learner output.
                device (str): Explicit training backend.
                epochs (int): Requested training budget.
                every (int): Requested training cadence.
                window (int): Requested fitting capacity.

            """
            if phase == "learner":
                signal.raise_signal(signal.SIGINT)

        def __enter__(self) -> Learner:
            """
            Enter the fixture after successful startup.

            Returns:
                Learner: This resource-free synthetic owner.
            """
            return self

        def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None) -> None:
            """
            Deliver repeated requests during owned cleanup.

            Args:
                kind (type[BaseException] | None): Original cancellation type.
                error (BaseException | None): Original cancellation instance.
                traceback (TracebackType | None): Original traceback, never retained.

            Returns:
                None: Keeps the first cancellation in progress through repeated signals.
            """
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGINT)

    def account(arguments: object) -> PlayerConfig:
        """
        Cancel before obtaining any account snapshot or opening a game connection.

        Args:
            arguments (object): Parsed CLI state, never inspected by this fixture.

        Returns:
            PlayerConfig: Unreachable synthetic value if cancellation were incorrectly ignored.
        """
        signal.raise_signal(signal.SIGINT)
        pytest.fail("Early account cancellation was ignored")

    monkeypatch.setattr("bouncemarket.learning.online.OnlineLearner", Learner)
    monkeypatch.setattr("bouncemarket.cli.configuration.player_config", account)
    output = tmp_path / phase
    root = logging.getLogger()
    with monkeypatch.context() as logging_scope:
        logging_scope.setattr(root, "handlers", [])
        logging_scope.setattr(root, "level", root.level)
        try:
            status = main(
                [
                    "--device",
                    "cpu",
                    "auto-bet",
                    "--base-url",
                    "https://example.test",
                    "--max-shares",
                    "1",
                    "--max-points",
                    "1",
                    "--live-learn",
                    "--reuse-player",
                    "--training-device",
                    "cpu",
                    "--dry-run",
                    "--plots",
                    "--output",
                    str(output),
                ]
            )
        finally:
            for handler in root.handlers:
                handler.close()
    assert status == 130
    for name in ("accuracy.png", "balance.png", "betting.png"):
        assert (output / "plots" / name).is_file()
    receipt = json.loads((output / "plots/session-metrics.json").read_text())
    assert receipt["session"]["samples"][-1]["forecast"]["settled_rounds"] == 0
    assert not receipt["session"]["forecasts"]


def test_long_run_clock_is_optional_and_account_selection_is_explicit() -> None:
    """
    Parse a large complete-drop target with either no deadline or an explicit retained time option.

    Returns:
        None: Removing the time argument keeps the round target, and incompatible account choices fail before execution.
    """
    base = [
        "auto-bet",
        "--base-url",
        "https://example.test",
        "--max-shares",
        "100000",
        "--max-points",
        "10000000",
        "--rounds",
        "200000",
        "--output",
        "synthetic-session",
    ]
    parser = build_parser()
    continuous = parser.parse_args([*base, "--live-learn", "--training-device", "mps", "--reuse-player"])
    timed = parser.parse_args([*base, "--seconds", "1200"])
    assert continuous.seconds is None and continuous.rounds == 200000 and continuous.reuse_player
    assert continuous.training_device == "mps" and continuous.training_window is None
    assert timed.seconds == 1200 and timed.rounds == 200000
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--reuse-player", "--fresh-player"])


@pytest.mark.parametrize("reuse_player", [False, True])
def test_live_learning_adopts_only_between_rounds_and_scores_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], reuse_player: bool
) -> None:
    """
    Exercise the real CPU betting callbacks with a controlled independent trainer and fresh-account boundary.

    Args:
        tmp_path (Path): Exclusive synthetic session destination.
        monkeypatch (pytest.MonkeyPatch): Fixed model versions, isolated trainer state and offline game callbacks.
        capsys (pytest.CaptureFixture[str]): Separate real CLI stdout and stderr.
        reuse_player (bool): Keep the selected existing account instead of invoking the fresh benchmark boundary.

    Returns:
        None: CPU decisions continue during work, versions stay fixed within a round and scoring precedes training admission.
    """
    first = ForecastMethod("selected", lambda item, frame: ForecastValue(0.1), (), (), "synthetic", "original", "Original")
    second = ForecastMethod("selected", lambda item, frame: ForecastValue(0.9), ("first",), (), "synthetic", "updated", "Updated")
    monkeypatch.setattr(predictors, "neural_method", lambda path, **kwargs: first)
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", "00000000-0000-4000-8000-000000000001")
    fresh = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000002")
    selected = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    fresh_calls: list[bool] = []
    order: list[str] = []
    state = {"ready": False, "adopted": False}

    class Learner:
        """
        Keep a controlled training result pending until the next independent round.
        """

        device = "mps"
        completed_fits = 1
        promotions = 1
        score = ValidationScore(0.1, 1.0)
        window = 6

        def poll(self) -> None:
            """
            Observe background work without waiting for its controlled completion.

            Returns:
                None: The caller remains free to issue the next CPU forecast.
            """

        def adopt(self) -> ForecastMethod | None:
            """
            Release the completed candidate exactly once at the caller's round boundary.

            Returns:
                ForecastMethod | None: New method after independent settlement, otherwise None.
            """
            if state["ready"] and not state["adopted"]:
                state["adopted"] = True
                return second
            return None

        def observe_settlement(self, item: Trajectory) -> None:
            """
            Admit complete data only after its prediction score has already been committed.

            Args:
                item (Trajectory): Synthetic settled independent round.

            Returns:
                None: Marks the candidate ready while retaining callback ordering evidence.
            """
            events = [json.loads(line) for line in (tmp_path / "session/automation-events.jsonl").read_text().splitlines()]
            assert any(event.get("event") == "session_metrics" and event["sample"]["forecast"]["scored_rounds"] >= 1 for event in events)
            order.append(item.round_id)
            state["ready"] = True

    from contextlib import nullcontext

    monkeypatch.setattr("bouncemarket.learning.online.OnlineLearner", lambda *args, **kwargs: nullcontext(Learner()))

    def create_fresh(base_url: str, recovery_key: Path, output: Path) -> PlayerConfig:
        """
        Admit the legacy fresh-account path only when explicitly selected by this case.

        Args:
            base_url (str): Synthetic game origin.
            recovery_key (Path): Existing synthetic recovery recipient input.
            output (Path): Proposed fresh recovery destination.

        Returns:
            PlayerConfig: Controlled fresh account without network or key writes.
        """
        assert not reuse_player
        fresh_calls.append(True)
        return fresh

    monkeypatch.setattr("bouncemarket.game.benchmark_player.fresh_player", create_fresh)

    def collect(config: PlayerConfig, output: Path, **callbacks: Callable[..., object]) -> int:
        """
        Drive multiple observations per round while an independent training result is pending.

        Args:
            config (PlayerConfig): Fresh synthetic benchmark identity.
            output (Path): Owned session root.
            **callbacks (Callable[..., object]): Real CLI observer, settlement and account callbacks.

        Returns:
            int: Two complete independently settled rounds.
        """
        assert config == (selected if reuse_player else fresh) and output.exists()
        account = callbacks["on_account"]
        account(AccountState(10.0, ShareHoldings(0, 0), 0.0, 0.0))
        for name, x in (("first", 30.0), ("second", 140.0)):
            item = evolve(analytic_round(name, x=x), arrivals=(Arrival(0.5, 11, 0, 12),))
            prefix = evolve(item, complete=False, result_added=False, outcome=None, incomplete_reason="Synthetic prefix")
            for frame in (10, 11):
                callbacks["on_market"](prefix, frame, GameState(True, True, MarketPrices(0.5, 0.5), costs=MarketPrices(0.5, 0.5)))
            callbacks["on_result"](item)
            callbacks["on_round"](item)
        return 2

    monkeypatch.setattr(capture, "capture_rounds", collect)
    root = logging.getLogger()
    with monkeypatch.context() as scope:
        scope.setattr(root, "handlers", [])
        scope.setattr(root, "level", root.level)
        try:
            status = main(
                [
                    "--device",
                    "cpu",
                    "auto-bet",
                    "--base-url",
                    "https://example.test",
                    "--player-key",
                    str(tmp_path / "old.gpg"),
                    "--max-shares",
                    "2",
                    "--max-points",
                    "2",
                    "--dry-run",
                    "--live-learn",
                    "--training-device",
                    "mps",
                    "--training-window",
                    "6",
                    *(["--reuse-player"] if reuse_player else []),
                    "--output",
                    str(tmp_path / "session"),
                ]
            )
        finally:
            for handler in root.handlers:
                handler.close()
    captured = capsys.readouterr()
    assert status == 0 and not captured.err and order == ["first", "second"]
    assert bool(fresh_calls) is not reuse_player
    events = [json.loads(line) for line in (tmp_path / "session/automation-events.jsonl").read_text().splitlines()]
    quotes = [event["quote"] for event in events if event["event"] == "quote_forecast"]
    assert [quote["model_sha256"] for quote in quotes] == ["original", "original", "updated", "updated"]
    attempts = [event for event in events if event["event"] == "hypothetical_order_attempt"]
    assert [event["model_sha256"] for event in attempts] == ["original", "updated"]
    final = json.loads(next(line for line in captured.out.splitlines() if line.startswith("{")))
    assert final["forecast_metrics"]["scored_rounds"] == 2 and final["learning"]["promotions"] == 1
    assert final["learning"]["training_device"] == "mps" and final["learning"]["training_window"] == 6


@pytest.mark.parametrize(("share_flag", "edge_flag"), [("--max-shares", "--min-edge"), ("--max-orders", "--minimum-edge")])
def test_purchase_control_names_and_legacy_aliases(share_flag: str, edge_flag: str) -> None:
    """
    Resolve streamlined share controls and compatible legacy names into one canonical namespace.

    Args:
        share_flag (str): Primary run-wide share cap or its existing compatibility alias.
        edge_flag (str): Primary edge threshold or its existing compatibility alias.

    Returns:
        None: Quantities above 100 and every configured eligibility/timing value survive parsing without executing orders.
    """
    arguments = build_parser().parse_args(
        [
            "auto-bet",
            "--dry-run",
            "--base-url",
            "https://example.test",
            share_flag,
            "10000",
            "--max-points",
            "10000",
            edge_flag,
            "0.1",
            "--shares-per-round",
            "5",
            "--bet-interval",
            "1.5",
            "--max-share-price",
            "0.6",
            "--min-share-price",
            "0.25",
            "--min-win-probability",
            "0.8",
            "--output",
            "build/synthetic-orders",
        ]
    )
    assert arguments.max_shares == 10000 and arguments.min_edge == 0.1
    assert arguments.shares_per_round == 5 and arguments.bet_interval == 1.5
    assert arguments.max_share_price == 0.6 and arguments.min_win_probability == 0.8
    assert arguments.min_bet_points == 0.25
    assert arguments.dry_run


@pytest.mark.parametrize(
    "command",
    [
        (
            "auto-bet",
            "--base-url",
            "https://example.test",
            "--max-shares",
            "1",
            "--max-points",
            "1",
            "--output",
            "build/synthetic-orders",
        ),
        ("tuner-study", "run", "--input", "build/synthetic-tuner.json"),
    ],
)
def test_policy_floor_flag_replaces_old_name(command: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> None:
    """
    Accept the minimum share quote on both policy commands and reject the replaced spelling.

    Args:
        command (tuple[str, ...]): Runtime or offline-study command with its required synthetic arguments.
        capsys (pytest.CaptureFixture[str]): Parser diagnostics from the removed flag.

    Returns:
        None: A 0.5 quote floor reaches the existing policy field without running either command.
    """
    arguments = build_parser().parse_args([*command, "--min-share-price", "0.5"])
    assert arguments.min_bet_points == 0.5

    with pytest.raises(SystemExit) as failure:
        build_parser().parse_args([*command, "--min-bet-points", "0.5"])
    assert failure.value.code == 2
    assert "unrecognized arguments: --min-bet-points 0.5" in capsys.readouterr().err


@pytest.mark.parametrize("dry_run", [False, True])
def test_live_plots_and_account_metrics_flush_on_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], dry_run: bool
) -> None:
    """
    Export final accuracy, cash and betting plots after interruption with one winning and one unresolved share.

    Args:
        tmp_path (Path): Exclusive synthetic session output.
        monkeypatch (pytest.MonkeyPatch): Fixed model, synthetic account and controlled interrupted capture.
        capsys (pytest.CaptureFixture[str]): Actual CLI stdout/stderr streams without a terminal.
        dry_run (bool): Whether the same session must leave actual account cash and live transport untouched.

    Returns:
        None: Final plot inputs contain observed balances, correctly priced averages and unresolved status before cancellation returns.
    """
    released: set[str] = set()
    method = ForecastMethod("selected", lambda path, frame: ForecastValue(0.9), (), (), "synthetic", "", "Fixed", released.add)
    monkeypatch.setattr(predictors, "neural_method", lambda path, **kwargs: method)
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", "00000000-0000-4000-8000-000000000001")
    receipts = iter((AccountState(9.35, ShareHoldings(0, 1), 0.65, 0.0), AccountState(9.55, ShareHoldings(0, 1), 0.8, 0.35)))
    orders: list[str] = []

    def buy(config: PlayerConfig, side: Literal["left", "right"], *, account_metrics: bool = False) -> AccountState:
        """
        Acknowledge one synthetic execution or fail immediately if hypothetical mode reaches transport.

        Args:
            config (PlayerConfig): Synthetic explicit player configuration.
            side (Literal["left", "right"]): Fixed method's chosen side.
            account_metrics (bool): Explicit numerical receipt request.

        Returns:
            AccountState: Next synthetic accepted execution snapshot.
        """
        if dry_run:
            pytest.fail("Dry-run plotting submitted an order")
        assert config.base_url == "https://example.test" and side == "right" and account_metrics
        orders.append(side)
        return next(receipts)

    def collect(
        config: PlayerConfig,
        output: Path,
        *,
        rounds: int,
        seconds: float | None,
        reconnect: bool,
        on_market: Callable[[Trajectory, int, GameState], None],
        on_round: Callable[[Trajectory], None],
        on_retire: Callable[[str], None],
        on_result: Callable[[Trajectory], None],
        on_account: Callable[[AccountState], None],
    ) -> int:
        """
        Observe a winning share and a later unsettled share before a controlled cancellation.

        Args:
            config (PlayerConfig): Synthetic selected player.
            output (Path): Owned session destination.
            rounds (int): Requested bounded round target.
            seconds (float | None): Optional overall deadline; omitted for a complete-round target.
            reconnect (bool): Preserve the capture owner across bounded read connections.
            on_market (Callable[[Trajectory, int, GameState], None]): Real causal prediction/order callback.
            on_round (Callable[[Trajectory], None]): Real complete public record callback.
            on_retire (Callable[[str], None]): Real cache ownership release.
            on_result (Callable[[Trajectory], None]): Real independent settlement callback.
            on_account (Callable[[AccountState], None]): Real numeric account observer.

        Returns:
            int: Never returned because the controlled interruption ends collection.

        Raises:
            KeyboardInterrupt: Synthetic cancellation after both attempts and one settlement.
        """
        assert config.base_url == "https://example.test" and output.exists() and rounds == 2 and seconds is None and reconnect
        on_account(AccountState(10.0, ShareHoldings(0, 0), 0.0, 0.0))
        state = GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6))
        won = evolve(analytic_round("won"), outcome="right", arrivals=(Arrival(0.5, 10, 0, 11),))
        on_market(evolve(won, outcome=None, complete=False, result_added=False, incomplete_reason="Synthetic prefix"), 10, state)
        on_retire(won.round_id)
        on_result(won)
        on_round(won)
        on_account(AccountState(10.0 if dry_run else 10.35, ShareHoldings(0, 0), 0.0, 0.0 if dry_run else 0.35))
        pending = evolve(
            analytic_round("pending"),
            outcome=None,
            complete=False,
            result_added=False,
            incomplete_reason="Synthetic interruption",
            arrivals=(Arrival(1.5, 10, 0, 11),),
        )
        on_market(pending, 10, state)
        raise KeyboardInterrupt

    monkeypatch.setattr(automation, "buy_share", buy)
    monkeypatch.setattr(capture, "capture_rounds", collect)
    output = tmp_path / "session"
    arguments = [
        "auto-bet",
        "--base-url",
        "https://example.test",
        "--max-shares",
        "100",
        "--max-points",
        "10000",
        "--max-share-price",
        "2.0",
        "--rounds",
        "2",
        "--plots",
        "--plot-interval",
        "1e300",
        "--output",
        str(output),
    ]
    if dry_run:
        arguments.append("--dry-run")
    root = logging.getLogger()
    with monkeypatch.context() as logging_scope:
        logging_scope.setattr(root, "handlers", [])
        logging_scope.setattr(root, "level", root.level)
        try:
            status = main(arguments)
        finally:
            for handler in root.handlers:
                handler.close()
    captured = capsys.readouterr()
    assert status == 130 and not captured.err
    assert "INFO Account points: start=10.000000" in captured.out
    assert "Session forecast accuracy:" in captured.out and "average_win=" in captured.out
    assert "Closed session plot worker after final export" in captured.out
    assert orders == ([] if dry_run else ["right", "right"])
    assert released == {"won", "pending"}
    events = [json.loads(line) for line in (output / "automation-events.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "automation_summary"
    report = json.loads((output / "plots/session-metrics.json").read_text())
    latest = report["session"]["samples"][-1]
    assert latest["forecast"]["scored_rounds"] == 1 and latest["forecast"]["accuracy"] == 1.0
    assert latest["betting"]["account"]["starting_points"] == 10.0
    assert latest["betting"]["account"]["current_points"] == (10.0 if dry_run else 9.55)
    assert latest["betting"]["performance"]["average_win_points"] == pytest.approx(0.4 if dry_run else 0.35)
    if dry_run:
        assert latest["betting"]["hypothetical"]["unsettled_shares"] == 1 and latest["betting"]["order_attempts"] == 0
    else:
        assert latest["betting"]["unsettled_orders"] == 1 and latest["betting"]["accepted_orders"] == 2
    assert set(report["artifacts"]) == {"accuracy.png", "balance.png", "betting.png"}
    assert all((output / "plots" / name).is_file() for name in report["artifacts"])
    assert (output / "automation-events.jsonl").stat().st_mode & 0o077 == 0
    assert (output / "plots").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("outcome", ["unknown", "accepted", "rejected"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_automation_streams_results_and_preserves_unknown_orders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    debug: bool,
    outcome: Literal["unknown", "accepted", "rejected"],
    dry_run: bool,
) -> None:
    """
    Exercise INFO stdout, DEBUG metrics, settlement results and failure cleanup without a terminal or real orders.

    Args:
        tmp_path (Path): Exclusive synthetic automation output directory.
        monkeypatch (pytest.MonkeyPatch): Fixed model, synthetic player and offline capture/transport boundaries.
        capsys (pytest.CaptureFixture[str]): Separate non-TTY stdout and stderr capture.
        debug (bool): Whether intermediate position and decision diagnostics were requested.
        outcome (Literal["unknown", "accepted", "rejected"]): Synthetic acceptance, uncertain outcome or confirmed refusal.
        dry_run (bool): Whether the CLI must simulate every purchase without calling that transport.

    Returns:
        None: Live feed levels, result counts, evidence, unresolved status and resource cleanup match the actual outcome.
    """
    released: set[str] = set()
    accepted = outcome == "accepted"
    rejected = outcome == "rejected"
    now = 0.0
    monkeypatch.setattr(automation_cli, "monotonic", lambda: now)
    method = ForecastMethod("selected", lambda trajectory, frame: ForecastValue(0.9), (), (), "synthetic", "", "Fixed", released.add)
    monkeypatch.setattr(predictors, "neural_method", lambda path, **kwargs: method)
    player_id = "00000000-0000-4000-8000-000000000001"
    monkeypatch.setitem(env, "BOUNCEMARKET_PLAYER_ID", player_id)

    def buy(config: PlayerConfig, side: Literal["left", "right"], *, account_metrics: bool = False) -> None:
        """
        Confirm one synthetic order or preserve its unknown acceptance.

        Args:
            config (PlayerConfig): Synthetic player used only in memory.
            side (Literal["left", "right"]): Chosen one-share side.
            account_metrics (bool): Explicit request for a numerical accepted-order receipt.

        Returns:
            None: Confirms acceptance without any HTTP request.

        Raises:
            GameError: If the controlled order outcome is unknown.
            OrderError: If the controlled server response confirms refusal.
        """
        if dry_run:
            pytest.fail("Dry-run submitted a live order")
        assert config.player_id == player_id and side == "right" and account_metrics
        if rejected:
            raise OrderError(HTTPStatus.CONFLICT, rejected=True)
        if not accepted:
            raise GameError("Synthetic order outcome is unknown")

    def collect(
        config: PlayerConfig,
        output: Path,
        *,
        rounds: int,
        seconds: float | None,
        reconnect: bool,
        on_market: Callable[[Trajectory, int, GameState], None],
        on_round: Callable[[Trajectory], None],
        on_retire: Callable[[str], None],
        on_result: Callable[[Trajectory], None],
        on_account: Callable[[AccountState], None],
    ) -> int:
        """
        Issue two independent forecasts before their winning and losing settlements.

        Args:
            config (PlayerConfig): Synthetic player configuration.
            output (Path): CLI-owned output root.
            rounds (int): Requested two-round target.
            seconds (float | None): Optional overall deadline; omitted for a complete-round target.
            reconnect (bool): Preserve the capture owner across bounded read connections.
            on_market (Callable[[Trajectory, int, GameState], None]): Real forecast/order callback.
            on_round (Callable[[Trajectory], None]): Real settlement callback.
            on_retire (Callable[[str], None]): Real inference retirement callback.
            on_result (Callable[[Trajectory], None]): Real bet-result callback, independent of complete motion.
            on_account (Callable[[AccountState], None]): Explicit numerical account observer, separate from public trajectory records.

        Returns:
            int: One complete motion record; the other settled bet lacks the observed launch.
        """
        nonlocal now
        assert config.player_id == player_id and output.exists() and rounds == 2 and seconds is None and reconnect
        on_account(AccountState(10.0, ShareHoldings(0, 0), 0.0, 0.0))
        cases: tuple[tuple[str, Literal["left", "right"]], ...] = (("won", "right"), ("lost", "left"))
        for round_id, outcome in cases:
            now = 0.0 if round_id == "won" else 2.0
            trajectory = evolve(analytic_round(round_id), outcome=outcome, arrivals=(Arrival(0.5, 10, 0, 11),))
            if round_id == "lost":
                trajectory = evolve(trajectory, start_observed=False, complete=False, incomplete_reason="Started mid-drop")
            on_market(trajectory, 10, GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6)))
            on_retire(round_id)
            on_result(trajectory)
            if trajectory.complete:
                on_round(trajectory)
        return 1

    monkeypatch.setattr(automation, "buy_share", buy)
    monkeypatch.setattr(capture, "capture_rounds", collect)
    output = tmp_path / "orders"
    arguments = ["--debug"] if debug else []
    arguments.extend(
        [
            "--device",
            "cpu",
            "auto-bet",
            "--base-url",
            "https://example.test",
            "--max-shares",
            "2",
            "--max-points",
            "10000",
            "--shares-per-round",
            "2",
            "--bet-interval",
            "1",
            "--max-share-price",
            "0.6",
            "--min-win-probability",
            "0.9",
            "--min-edge",
            "0.05",
            "--rounds",
            "2",
            "--output",
            str(output),
        ]
    )

    if dry_run:
        arguments.append("--dry-run")

    # Own only this invocation's handlers so pytest's logging configuration cannot mask real CLI stream routing.
    root = logging.getLogger()
    with monkeypatch.context() as logging_scope:
        logging_scope.setattr(root, "handlers", [])
        logging_scope.setattr(root, "level", root.level)
        try:
            status = main(arguments)
        finally:
            for handler in root.handlers:
                handler.close()
    captured = capsys.readouterr()
    assert status == (0 if accepted or rejected or dry_run else 2)
    attempt_label = "Hypothetical bet attempt" if dry_run else "Bet attempt"
    assert "INFO Starting auto-bet command" in captured.out and f"INFO {attempt_label}:" in captured.out
    assert ("DEBUG Betting observation:" in captured.out) == debug
    assert ("DEBUG Betting metrics:" in captured.out) == debug
    events_text = (output / "automation-events.jsonl").read_text()
    events = [json.loads(line) for line in events_text.splitlines()]
    summary = events[-1]
    assert summary["event"] == "automation_summary"
    attempts = [event for event in events if event["event"] == ("hypothetical_order_attempt" if dry_run else "order_attempt")]
    assert attempts[0]["purchase_policy"] == {
        "shares_per_round": 2,
        "bet_interval": 1.0,
        "max_share_price": 0.6,
        "min_win_probability": 0.9,
        "min_bet_points": 0.0,
        "min_points_per_round": 0.0,
    }
    if dry_run:
        assert summary["mode"] == "dry-run"
        assert summary["order_attempts"] == summary["accepted_orders"] == summary["worst_case_points_reserved"] == 0
        assert summary["wins"] == summary["losses"] == summary["failed_or_unknown_orders"] == 0
        assert summary["hypothetical"]["share_attempts"] == summary["hypothetical"]["simulated_shares"] == 2
        assert summary["hypothetical"]["wins"] == summary["hypothetical"]["losses"] == 1
        assert summary["hypothetical"]["settled_net_points"] == pytest.approx(-0.2)
        assert "Hypothetical buy:" in captured.out and "Bet accepted:" not in captured.out
    else:
        assert summary["order_attempts"] == (2 if accepted or rejected else 1)
        assert summary["wins"] == summary["losses"] == int(accepted)
        assert summary["failed_or_unknown_orders"] == (2 if rejected else int(not accepted))
        assert summary["rejected_orders"] == (2 if rejected else 0)
        assert summary["unknown_orders"] == int(not accepted and not rejected)
    assert summary["unsettled_orders"] == 0
    assert "won" in released
    if accepted or dry_run:
        assert "result=WON" in captured.out and "result=LOST" in captured.out
        summaries = [json.loads(line) for line in captured.out.splitlines() if line.startswith("{")]
        assert len(summaries) == 1 and summaries[0]["complete_rounds"] == 1
        assert (summaries[0]["hypothetical"]["wins"] if dry_run else summaries[0]["wins"]) == 1
        assert not captured.err and "lost" in released
    elif rejected:
        warning = " ".join(captured.err.split())
        assert "Bet rejected:" in warning and "holding this drop and continuing collection" in warning
        assert "ERROR" not in captured.err and {"won", "lost"} <= released
        summaries = [json.loads(line) for line in captured.out.splitlines() if line.startswith("{")]
        assert len(summaries) == 1 and summaries[0]["complete_rounds"] == 1
        assert len([event for event in events if event["event"] == "order_rejected"]) == 2
    else:
        assert "Bet failed or outcome unknown" in captured.err and "Bet result:" not in captured.out
    assert player_id not in captured.out + captured.err + events_text
