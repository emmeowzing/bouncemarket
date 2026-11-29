"""
Declare explicit bounded game-point automation with the portable default model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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
    """
    import torch
    from attrs import asdict

    from bouncemarket.cli.configuration import player_config
    from bouncemarket.game.automation import AutomaticBuyer, PurchasePolicy
    from bouncemarket.game.capture import capture_rounds
    from bouncemarket.studies.live.market import MarketRecorder
    from bouncemarket.studies.live.predictors import neural_method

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
    )
    arguments.output.mkdir(parents=True, exist_ok=True)
    with (arguments.output / "automation-events.jsonl").open("x", encoding="utf-8") as stream:
        buyer.stream = stream
        recorder = MarketRecorder(method, stream)
        seen: set[str] = set()

        def observe(trajectory: Trajectory, frame: int, state: GameState) -> None:
            """
            Commit the shared forecast before evaluating an explicitly budgeted order from that same issued value.

            Args:
                trajectory (Trajectory): Current public prefix.
                frame (int): Announced causal cutoff.
                state (GameState): Same update's executable quote and admission state.

            Returns:
                None: Records a forecast, then delegates at most one bounded order attempt per drop.
            """
            seen.add(trajectory.round_id)
            recorder.observe(trajectory, frame, state)
            buyer.observe(trajectory, frame, state)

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

        try:
            complete = capture_rounds(
                buyer.config,
                arguments.output,
                rounds=arguments.rounds,
                seconds=arguments.seconds,
                on_market=observe,
                on_round=settle,
                on_retire=retire,
                on_result=buyer.settle,
            )
        finally:
            try:
                summary = buyer.report()
            finally:
                if method.release_round is not None:
                    for round_id in seen:
                        method.release_round(round_id)
    print(json.dumps({"complete_rounds": complete, **asdict(summary)}), flush=True)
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
        "--max-share-price", type=float, default=1.0, help="maximum observed one-share quote, 0-1 points; not a fill-price cap"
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
