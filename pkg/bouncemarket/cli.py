"""
Compose lightweight commands and keep audit logs on stderr.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

import httpx
from rich.console import Console
from rich.logging import RichHandler

from bouncemarket import env

if TYPE_CHECKING:
    from bouncemarket.calibration import Calibration
    from bouncemarket.collection import RoundTracker
    from bouncemarket.game import PlayerConfig
    from bouncemarket.study import PathClassifier

__all__ = ["main", "player_config"]


def _study(arguments: argparse.Namespace) -> int:
    """
    Run a bounded CPU study after command selection.

    Args:
        arguments (argparse.Namespace): Parsed study options.

    Returns:
        int: Zero after writing a JSON report to stdout.
    """
    import cattrs
    import torch

    from bouncemarket.study import StudyConfig, run_study

    # Own process-wide thread configuration at the executable boundary.
    torch.set_num_threads(arguments.threads)
    config = StudyConfig(arguments.seed, arguments.train_samples, arguments.test_samples, arguments.epochs)
    result = run_study(config)
    print(json.dumps(cattrs.unstructure(result), indent=2, allow_nan=False))
    return 0


def _board(arguments: argparse.Namespace) -> int:
    """
    Read public geometry without joining a player stream.

    Args:
        arguments (argparse.Namespace): Parsed explicit server origin.

    Returns:
        int: Zero after writing validated geometry to stdout.
    """
    import cattrs

    from bouncemarket.board import fetch_board

    print(json.dumps(cattrs.unstructure(fetch_board(arguments.base_url)), indent=2, allow_nan=False))
    return 0


def _positive_integer(value: str) -> int:
    """
    Parse a positive thread count bounded for a local CPU workload.

    Args:
        value (str): Command-line integer text.

    Returns:
        int: A thread count between one and 64.

    Raises:
        argparse.ArgumentTypeError: If the value is not a bounded positive integer.
    """
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("use an integer from 1 to 64") from error
    if not 1 <= number <= 64:
        raise argparse.ArgumentTypeError("use an integer from 1 to 64")
    return number


def player_config(arguments: argparse.Namespace) -> PlayerConfig:
    """
    Resolve the existing player credential from the central process snapshot.

    Args:
        arguments (argparse.Namespace): Parsed explicit server origin.

    Returns:
        PlayerConfig: Validated origin and credential, without logging the identifier.

    Raises:
        GameError: If the player credential is absent or invalid.
    """
    from bouncemarket.exceptions import GameError
    from bouncemarket.game import PlayerConfig

    player_id = env.get("BOUNCEMARKET_PLAYER_ID")
    if player_id is not None:
        if not player_id:
            raise GameError("BOUNCEMARKET_PLAYER_ID is explicitly empty")
        return PlayerConfig(arguments.base_url, player_id)
    key_path = getattr(arguments, "player_key", None) or env.get("BOUNCEMARKET_PLAYER_KEY")
    if key_path:
        from bouncemarket.player_key import load_player_key

        return load_player_key(Path(key_path), arguments.base_url)
    raise GameError("Supply BOUNCEMARKET_PLAYER_ID or select an encrypted generated identity with --player-key")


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

    from bouncemarket.game import watch_game

    if not 1 <= arguments.prediction_stride <= 3600:
        raise ValueError("Use a forecast cadence of 1-3600 server frames")
    config = player_config(arguments)
    tracker: RoundTracker | None = None
    physical: Calibration | None = None
    classifier: PathClassifier | None = None
    started = time.monotonic()
    last_prediction = -arguments.prediction_stride
    if arguments.parameters is not None or arguments.model is not None:
        from bouncemarket.board import fetch_board
        from bouncemarket.collection import RoundTracker

        tracker = RoundTracker(fetch_board(config.base_url), uuid4().hex)
    if arguments.parameters is not None:
        from bouncemarket.research_cli import load_calibration

        physical = load_calibration(arguments.parameters)
    if arguments.model is not None:
        from bouncemarket.modeling import load_model

        classifier, _ = load_model(arguments.model)
    with closing(watch_game(config, events=arguments.events, seconds=arguments.seconds)) as stream:
        for state in stream:
            report: dict[str, object] = cattrs.unstructure(state)
            if tracker is not None:
                completed = tracker.push(state, time.monotonic() - started)
                if completed is not None:
                    last_prediction = -arguments.prediction_stride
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
                        from bouncemarket.physics import prefix_state, trace_ball

                        trace = trace_ball(
                            snapshot.board, prefix_state(snapshot, state.frame), physical.parameters, frames=arguments.horizon
                        )
                        forecast["landed"] = trace.landed
                        forecast["landing_side"] = (
                            ("left" if trace.states[-1].x < snapshot.board.width / 2 else "right") if trace.landed else None
                        )
                        forecast["unidentified"] = list(physical.unidentified)
                    if classifier is not None:
                        from bouncemarket.modeling import predict_probability

                        forecast["probability_right"] = predict_probability(classifier, snapshot, state.frame)
                    report["forecast"] = forecast
                    last_prediction = state.frame
            print(json.dumps(report, allow_nan=False), flush=True)
    return 0


def _buy(arguments: argparse.Namespace) -> int:
    """
    Submit one explicit user-selected game-points order.

    Args:
        arguments (argparse.Namespace): Origin and selected side.

    Returns:
        int: Zero when the server accepts the order.
    """
    from bouncemarket.game import buy_share

    buy_share(player_config(arguments), arguments.side)
    print(json.dumps({"accepted": True, "side": arguments.side}))
    return 0


def _play(arguments: argparse.Namespace) -> int:
    """
    Refresh public state and prompt before each individual player action.

    Args:
        arguments (argparse.Namespace): Explicit server origin.

    Returns:
        int: Zero when the player quits.
    """
    from bouncemarket.game import buy_share, watch_game

    config = player_config(arguments)
    console = Console()
    while True:
        with closing(watch_game(config, events=1, seconds=10)) as stream:
            state = next(stream, None)
        if state is None:
            console.print("No public update arrived. Refresh to try again.")
        else:
            costs = state.costs if state.costs is not None else state.prices
            console.print(
                f"Trading {'open' if state.betting_open else 'closed'} | one share: left {costs.left:.3f}, right {costs.right:.3f}"
            )
        action = console.input("Buy one share [left/right], [r]efresh, or [q]uit: ").strip().lower()
        if action in {"q", "quit"}:
            return 0
        if action in {"left", "right"}:
            side: Literal["left", "right"] = "left" if action == "left" else "right"
            buy_share(config, side)
            console.print("Server accepted one share.")


def main(argv: Sequence[str] | None = None) -> int:
    """
    Parse once and dispatch the selected command with optional DEBUG logging.

    Args:
        argv (Sequence[str] | None): Explicit arguments; None reads the process arguments.

    Returns:
        int: Zero on success or two for a reported input or transport failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true", help="emit diagnostic audit logs to stderr")
    parser.add_argument(
        "--dataset-byte-budget", type=int, default=256 * 1024 * 1024, help="aggregate source-byte budget for stored datasets"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    study = commands.add_parser("study", help="evaluate a synthetic CPU classifier")
    study.add_argument("--seed", type=int, default=7)
    study.add_argument("--train-samples", type=int, default=1024)
    study.add_argument("--test-samples", type=int, default=256)
    study.add_argument("--epochs", type=int, default=100)
    study.add_argument("--threads", type=_positive_integer, default=1)
    study.set_defaults(handler=_study)
    board = commands.add_parser("board", help="read public board geometry")
    board.add_argument("--base-url", required=True, help="explicit HTTPS game origin")
    board.set_defaults(handler=_board)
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
    buy = commands.add_parser("buy", help="submit exactly one explicit game-points share order")
    buy.add_argument("--base-url", required=True)
    buy.add_argument("--player-key", type=Path)
    buy.add_argument("side", choices=["left", "right"])
    buy.set_defaults(handler=_buy)
    play = commands.add_parser("play", help="interactively refresh the market and choose one-share orders")
    play.add_argument("--base-url", required=True)
    play.add_argument("--player-key", type=Path)
    play.set_defaults(handler=_play)
    from bouncemarket.research_cli import configure_research

    configure_research(commands)
    arguments = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if arguments.debug else logging.INFO,
        handlers=[RichHandler(console=Console(stderr=True), show_path=False)],
        format="%(message)s",
    )
    # HTTP diagnostics can expose URLs or unexpected payloads, even when DEBUG is requested.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.info("Starting %s command", arguments.command)
    handler: Callable[[argparse.Namespace], int] = arguments.handler
    try:
        from bouncemarket.lifecycle import cancellation_scope

        with cancellation_scope():
            status = handler(arguments)
    except (KeyboardInterrupt, EOFError):
        logging.info("Cancelled %s command", arguments.command)
        return 130
    except httpx.HTTPError:
        logging.error("Network request failed; no player action was retried")
        return 2
    except OSError as error:
        logging.error(
            "Local file/tool operation failed (%s, errno=%s); check selected paths, permissions, and prerequisites",
            type(error).__name__,
            error.errno,
        )
        return 2
    except ValueError as error:
        logging.error("%s", error)
        return 2
    logging.info("Completed %s command", arguments.command)
    return status


if __name__ == "__main__":
    sys.exit(main())
