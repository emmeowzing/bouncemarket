"""
Declare explicit bounded game-point automation with the portable default model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bouncemarket.game.account import AccountState
    from bouncemarket.game.models import GameState
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Load fixed weights for bounded live or hypothetical purchases under the selected limits and policy.

    Args:
        arguments (argparse.Namespace): Observer, fixed model, execution mode, purchase policy, explicit limits and bounded capture output.

    Returns:
        int: Zero after the bounded session; unknown order outcomes propagate without retry.

    Raises:
        ValueError: If the plot refresh interval is nonfinite or below one second.
    """
    if not math.isfinite(arguments.plot_interval) or arguments.plot_interval < 1:
        raise ValueError("--plot-interval must be a finite number of seconds of at least 1")
    import torch
    from attrs import asdict

    from bouncemarket.cli.configuration import player_config
    from bouncemarket.game.automation import AutomaticBuyer, PurchasePolicy
    from bouncemarket.game.capture import capture_rounds
    from bouncemarket.studies.live.market import MarketRecorder
    from bouncemarket.studies.live.plotting import SessionPlotter
    from bouncemarket.studies.live.predictors import neural_method
    from bouncemarket.studies.live.session import SessionMetrics

    torch.set_num_threads(1)
    method = neural_method(arguments.model, key="selected")
    policy = PurchasePolicy(arguments.shares_per_round, arguments.bet_interval, arguments.max_share_price, arguments.min_win_probability)
    buyer = AutomaticBuyer(
        player_config(arguments),
        method,
        arguments.max_shares,
        arguments.max_points,
        arguments.min_edge,
        policy=policy,
        clock=monotonic,
        dry_run=arguments.dry_run,
        require_account=True,
    )
    arguments.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(arguments.output / "automation-events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    metrics = SessionMetrics(method.training_ids, method.training_fingerprints, method.source_sha256)
    started = monotonic()
    with (
        os.fdopen(descriptor, "w", encoding="utf-8") as stream,
        SessionPlotter(arguments.output / "plots", arguments.plot_interval, monotonic) if arguments.plots else nullcontext(None) as plotter,
    ):
        buyer.stream = stream
        recorder = MarketRecorder(method, stream)
        seen: set[str] = set()

        def publish_metrics() -> None:
            """
            Commit changed numerical session state and coalesce an optional background export.

            Returns:
                None: Flushes data without waiting for rendering; unchanged video frames create no duplicate metrics sample.
            """
            snapshot = metrics.sample(buyer.summary(), monotonic() - started)
            if snapshot is not None:
                stream.write(json.dumps({"event": "session_metrics", "sample": asdict(snapshot.samples[-1])}, allow_nan=False) + "\n")
                stream.flush()
                if plotter is not None:
                    plotter.request(snapshot)

        def account(state: AccountState) -> None:
            """
            Consume only the explicitly requested numerical account projection.

            Args:
                state (AccountState): Validated account balance, holdings, spending and previous-round net.

            Returns:
                None: Logs cash changes and updates immutable session metrics without storing names or credentials.
            """
            buyer.observe_account(state)
            publish_metrics()

        def observe(trajectory: Trajectory, frame: int, state: GameState) -> None:
            """
            Commit the shared forecast before evaluating an explicitly budgeted order from that same issued value.

            Args:
                trajectory (Trajectory): Current public prefix.
                frame (int): Announced causal cutoff.
                state (GameState): Same update's executable quote and admission state.

            Returns:
                None: Records a forecast, then delegates at most one qualified share attempt on this fresh frame.
            """
            seen.add(trajectory.round_id)
            quote = recorder.observe(trajectory, frame, state)
            if quote is not None:
                metrics.observe(quote)
            buyer.observe(trajectory, frame, state)
            publish_metrics()

        def retire(round_id: str) -> None:
            """
            Release complete or abandoned inference state independently of settlement and disk publication.

            Args:
                round_id (str): Round whose observation lifecycle ended.

            Returns:
                None: Idempotently frees only the named round's cache and local ownership.
            """
            if method.release_round is not None:
                method.release_round(round_id)
            seen.discard(round_id)

        def settle(trajectory: Trajectory) -> None:
            """
            Commit independent settlement and release only the finished round's inference cache.

            Args:
                trajectory (Trajectory): Collector-validated complete round.

            Returns:
                None: Retains settlement evidence and retires bounded round-owned inference state.
            """
            recorder.settle(trajectory)
            retire(trajectory.round_id)

        def result(trajectory: Trajectory) -> None:
            """
            Settle owned bets and independent-drop model evidence before publishing updated metrics.

            Args:
                trajectory (Trajectory): Newly observed public settlement; incomplete motion remains excluded from model scoring.

            Returns:
                None: Logs win/loss and accuracy once and queues the newest plot inputs.
            """
            buyer.settle(trajectory)
            metrics.settle(trajectory)
            publish_metrics()

        publish_metrics()
        try:
            complete = capture_rounds(
                buyer.config,
                arguments.output,
                rounds=arguments.rounds,
                seconds=arguments.seconds,
                on_market=observe,
                on_round=settle,
                on_retire=retire,
                on_result=result,
                on_account=account,
            )
        finally:
            try:
                try:
                    publish_metrics()
                finally:
                    summary = buyer.report()
            finally:
                if method.release_round is not None:
                    for round_id in seen:
                        method.release_round(round_id)
    print(json.dumps({"complete_rounds": complete, **asdict(summary), "forecast_metrics": asdict(metrics.summary())}), flush=True)
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register bounded live automation and an explicit non-spending hypothetical mode.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Existing root registry.

    Returns:
        None: Adds a lazy command with mandatory limits; --dry-run disables its order transport.
    """
    command = commands.add_parser("auto-bet", help="run bounded live or hypothetical one-share purchases with the selected model")
    command.add_argument("--base-url", required=True)
    command.add_argument("--player-key", type=Path)
    command.add_argument("--model", type=Path, help="portable neural or hybrid JSON model; defaults to the packaged selected model")
    command.add_argument("--dry-run", action="store_true", help="simulate quote-based purchases and outcomes without submitting orders")
    command.add_argument(
        "--plots", action="store_true", help="refresh accuracy, account points and betting PNGs during the run and on exit"
    )
    command.add_argument(
        "--plot-interval", type=float, default=10.0, help="minimum seconds between background plot refreshes (default: 10)"
    )
    command.add_argument(
        "--max-shares",
        "--max-orders",
        dest="max_shares",
        type=int,
        required=True,
        help="positive total single-share attempt limit for this run; --max-orders is a compatibility alias",
    )
    command.add_argument(
        "--max-points", type=float, required=True, help="finite worst-case budget of at least 1 point, without an upper limit"
    )
    command.add_argument("--shares-per-round", type=int, default=1, help="maximum single-share attempts per drop (default: 1)")
    command.add_argument(
        "--bet-interval",
        type=float,
        default=0.0,
        help="minimum seconds after an accepted request finishes before the next share (default: 0)",
    )
    command.add_argument(
        "--max-share-price", type=float, default=1.0, help="finite nonnegative observed-quote ceiling; not a server-enforced fill-price cap"
    )
    command.add_argument("--min-win-probability", type=float, default=0.0, help="minimum modeled win probability for the chosen side, 0-1")
    command.add_argument(
        "--min-edge",
        "--minimum-edge",
        dest="min_edge",
        type=float,
        default=0.05,
        help="minimum modeled probability minus quoted cost (default: 0.05)",
    )
    command.add_argument("--rounds", type=int, default=3)
    command.add_argument("--seconds", type=float, default=180)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(handler=_run, progress_stdout=True)
