"""
Configure bounded public observation and optional causal forecasts.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from bouncemarket.game.tracking import RoundTracker
    from bouncemarket.physics.calibration.records import Calibration
    from bouncemarket.studies.live.predictors import ForecastMethod
from bouncemarket.cli.configuration import player_config

__all__ = ["configure"]


def _watch(arguments: argparse.Namespace) -> int:
    """
    Write only sanitized public game events as JSON Lines.

    Args:
        arguments (argparse.Namespace): Origin, event count, and duration limits.

    Returns:
        int: Zero after the bounded stream ends normally.

    Raises:
        ValueError: If the forecast cadence is outside its supported bounds.
    """
    import cattrs

    from bouncemarket.game.client import watch_game

    if not 1 <= arguments.prediction_stride <= 3600:
        raise ValueError("Use a forecast cadence of 1-3600 server frames")
    config = player_config(arguments)
    tracker: RoundTracker | None = None
    physical: Calibration | None = None
    classifier: ForecastMethod | None = None
    started = time.monotonic()
    last_prediction = -arguments.prediction_stride
    if arguments.parameters is not None or arguments.model is not None:
        from bouncemarket.game.board import fetch_board
        from bouncemarket.game.tracking import RoundTracker

        tracker = RoundTracker(fetch_board(config.base_url), uuid4().hex)
    if arguments.parameters is not None:
        from bouncemarket.physics.calibration.serialization import load_calibration

        physical = load_calibration(arguments.parameters)
    if arguments.model is not None:
        from bouncemarket.studies.live.predictors import neural_method

        classifier = neural_method(arguments.model, key="selected")
    with closing(watch_game(config, events=arguments.events, seconds=arguments.seconds)) as stream:
        for state in stream:
            report: dict[str, object] = cattrs.unstructure(state)
            if tracker is not None:
                completed = tracker.push(state, time.monotonic() - started)
                if completed is not None:
                    last_prediction = -arguments.prediction_stride
                    if classifier is not None and classifier.release_round is not None:
                        classifier.release_round(completed.round_id)
                snapshot = tracker.snapshot()
                if (
                    snapshot is not None
                    and state.dropping
                    and state.frame is not None
                    and state.frame - last_prediction >= arguments.prediction_stride
                    and all(frame in tracker.samples for frame in range(state.frame - 2, state.frame + 1))
                ):
                    forecast: dict[str, object] = {"observed_until_frame": state.frame}
                    if physical is not None:
                        from bouncemarket.physics.engine import trace_ball
                        from bouncemarket.physics.observations import prefix_state

                        trace = trace_ball(
                            snapshot.board, prefix_state(snapshot, state.frame), physical.parameters, frames=arguments.horizon
                        )
                        forecast["landed"] = trace.landed
                        forecast["landing_side"] = (
                            ("left" if trace.states[-1].x < snapshot.board.width / 2 else "right") if trace.landed else None
                        )
                        forecast["unidentified"] = list(physical.unidentified)
                    if classifier is not None:
                        value = classifier.predict(snapshot, state.frame)
                        forecast["probability_right"] = value.probability_right
                        forecast["unavailable_reason"] = value.unavailable_reason
                        if value.hypotheses is not None:
                            forecast["native_hypotheses"] = cattrs.unstructure(value.hypotheses)
                    report["forecast"] = forecast
                    last_prediction = state.frame
            print(json.dumps(report, allow_nan=False), flush=True)
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    watch = commands.add_parser("watch", help="collect sanitized public game events as JSON Lines")
    watch.add_argument("--base-url", required=True)
    watch.add_argument("--player-key", type=Path, help="encrypted generated observer key instead of an existing browser UUID")
    watch.add_argument("--events", type=int, default=10)
    watch.add_argument("--seconds", type=float, default=30.0)
    watch.add_argument("--parameters", type=Path)
    watch.add_argument("--model", type=Path)
    watch.add_argument("--prediction-stride", type=int, default=30, help="minimum server-frame gap between forecasts")
    watch.add_argument("--horizon", type=int, default=1800)
    watch.set_defaults(handler=_watch)
