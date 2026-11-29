"""
Configure resumable capture of independent complete drops.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bouncemarket.game.models import GameState
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["configure"]


def _capture(arguments: argparse.Namespace) -> int:
    """
    Collect independent complete drops and optionally render their retained studies.

    Args:
        arguments (argparse.Namespace): Player origin, dataset destination, count, and time budget.

    Returns:
        int: Zero when the target is reached; one for a bounded incomplete capture.

    Raises:
        ValueError: If the requested round target or time budget is invalid.
    """
    from bouncemarket.cli.configuration import player_config
    from bouncemarket.game.capture import capture_rounds
    from bouncemarket.trajectories.serialization import load_trajectory

    if arguments.rounds < 1 or not math.isfinite(arguments.seconds) or not 1 <= arguments.seconds <= 3600:
        raise ValueError("Use a positive round target and a finite 1-3600 second capture budget")
    before = set(arguments.output.glob("round-*.json"))
    existing = sum(load_trajectory(path).complete for path in before) if arguments.resume else 0
    remaining = max(0, arguments.rounds - existing)
    count = existing
    if remaining:
        if arguments.market_model is not None or arguments.market_output is not None:
            import torch

            from bouncemarket.learning.artifacts import load_model
            from bouncemarket.studies.live.market import MarketRecorder

            if arguments.market_model is None or arguments.market_output is None:
                raise ValueError("Quote capture requires both --market-model and --market-output")
            torch.set_num_threads(1)
            model, _ = load_model(arguments.market_model)
            arguments.market_output.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(arguments.market_output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                recorder = MarketRecorder(model, stream)

                def record_market(trajectory: Trajectory, frame: int, state: GameState) -> None:
                    """
                    Adapt quote-returning recording to the capture observer's no-result contract.

                    Args:
                        trajectory (Trajectory): Current causal public prefix.
                        frame (int): Announced server cutoff.
                        state (GameState): Same update's public quote and admission state.

                    Returns:
                        None: Commits the quote without changing the capture callback interface.
                    """
                    recorder.observe(trajectory, frame, state)

                count += capture_rounds(
                    player_config(arguments),
                    arguments.output,
                    rounds=remaining,
                    seconds=arguments.seconds,
                    on_market=record_market,
                    on_round=recorder.settle,
                )
        else:
            count += capture_rounds(player_config(arguments), arguments.output, rounds=remaining, seconds=arguments.seconds)
    if arguments.plots:
        from bouncemarket.visualization.trajectories import render_study

        for path in sorted(set(arguments.output.glob("round-*.json")) - before):
            trajectory = load_trajectory(path)
            if trajectory.complete:
                render_study(trajectory, arguments.output / "studies" / trajectory.round_id)
    print(json.dumps({"complete_rounds": count, "target_rounds": arguments.rounds, "target_reached": count >= arguments.rounds}))
    return 0 if count >= arguments.rounds else 1


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    capture = commands.add_parser("capture", help="retain independent launch-to-settlement rounds")
    capture.add_argument("--base-url", required=True)
    capture.add_argument("--player-key", type=Path)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--rounds", type=int, default=100)
    capture.add_argument("--seconds", type=float, default=3600.0)
    capture.add_argument("--plots", action="store_true", help="render per-round studies after collection")
    capture.add_argument("--resume", action="store_true", help="count validated existing complete examples toward the target")
    capture.add_argument("--market-model", type=Path, help="fixed CPU model for public quote/decision commitment")
    capture.add_argument("--market-output", type=Path, help="exclusive JSONL of quotes, forecasts and actual betting status")
    capture.set_defaults(handler=_capture)
