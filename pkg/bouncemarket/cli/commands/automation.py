"""
Declare explicit bounded game-point automation with the portable default model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from attrs import asdict, frozen

from bouncemarket.latency import processing_stage

if TYPE_CHECKING:
    from typing import TextIO

    from bouncemarket.cli.lifecycle import CancellationState
    from bouncemarket.game.account import AccountState
    from bouncemarket.game.automation import PurchasePolicy
    from bouncemarket.game.models import GameState
    from bouncemarket.learning.tuning.records import PolicyParameters, TunerSettings
    from bouncemarket.studies.live.plotting import SessionPlotter
    from bouncemarket.studies.live.predictors import ForecastMethod
    from bouncemarket.studies.live.session import SessionMetrics, SessionSnapshot
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["configure", "configure_policy_filters", "configure_minimum_spending"]


@frozen
class _PreparedSession:
    """
    Retain startup ownership and a truthful plot baseline before learner or account initialization.

    Attributes:
        method (ForecastMethod): Selected initial outcome model.
        policy (PurchasePolicy): Validated starting purchase controls.
        parameters (PolicyParameters): Equivalent initial tuner coordinates.
        tuner_settings (TunerSettings | None): Explicit optional secondary-worker settings.
        metrics (SessionMetrics): Session-owned independent forecasting evidence.
        plotter (SessionPlotter | None): Entered plot worker owned by the outer resource stack.
        stream (TextIO): Entered private numerical evidence sink.
        started (float): Monotonic baseline resolved at the command boundary.
    """

    method: ForecastMethod
    policy: PurchasePolicy
    parameters: PolicyParameters
    tuner_settings: TunerSettings | None
    metrics: SessionMetrics
    plotter: SessionPlotter | None
    stream: TextIO
    started: float


def _run(arguments: argparse.Namespace) -> int:
    """
    Coordinate bounded purchases, metrics and optional validated background learning.

    Args:
        arguments (argparse.Namespace): Observer, model, execution mode, policy, limits, output and optional learner configuration.

    Returns:
        int: Zero after the bounded session; unknown order outcomes propagate without retry.

    """
    from bouncemarket.cli.lifecycle import CancellationState
    from bouncemarket.interruptions import defer_cancellation

    candidate = getattr(arguments, "cancellation", None)
    cancellation = candidate if isinstance(candidate, CancellationState) else None
    with ExitStack() as owners:
        try:
            # Finish imports and initial plot ownership before forwarding an early startup signal.
            with defer_cancellation():
                session = _prepare(arguments, owners)
            if getattr(arguments, "latency_trace", False):
                from time import perf_counter_ns

                from bouncemarket.latency import LatencyRecorder, recording_scope

                descriptor = os.open(arguments.output / "frame-latency.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                timing_stream = owners.enter_context(os.fdopen(descriptor, "w", encoding="utf-8"))
                with recording_scope(LatencyRecorder(timing_stream, perf_counter_ns, arguments.latency_max_frames)):
                    return _run_session(arguments, session, cancellation)
            return _run_session(arguments, session, cancellation)
        finally:
            if cancellation is not None:
                cancellation.begin_cleanup()


def _record_sample(stream: TextIO, snapshot: SessionSnapshot) -> None:
    """
    Flush one already sampled numerical state without copying its retained history into JSONL.

    Args:
        stream (TextIO): Owned private evidence sink.
        snapshot (SessionSnapshot): Immutable snapshot with a newly committed latest sample.

    Returns:
        None: Writes and flushes one finite JSONL record.
    """
    stream.write(json.dumps({"event": "session_metrics", "sample": asdict(snapshot.samples[-1])}, allow_nan=False) + "\n")
    stream.flush()


def _prepare(arguments: argparse.Namespace, owners: ExitStack) -> _PreparedSession:
    """
    Validate local inputs and queue initial plots before starting account or training admission.

    Args:
        arguments (argparse.Namespace): Explicit model, policy and output choices.
        owners (ExitStack): Outer owner that drains plots and closes evidence even if later startup fails.

    Returns:
        _PreparedSession: Entered local sinks and zero-observation evidence without account requests.

    Raises:
        ValueError: If timing, adaptive device selection or tuner selection is invalid.
    """
    if not math.isfinite(arguments.plot_interval) or arguments.plot_interval < 1:
        raise ValueError("--plot-interval must be a finite number of seconds of at least 1")
    import torch

    from bouncemarket.game.automation import BettingSummary, PurchasePolicy
    from bouncemarket.learning.devices import selected_device
    from bouncemarket.learning.tuning.records import PolicyParameters
    from bouncemarket.learning.tuning.runtime import load_tuner_settings
    from bouncemarket.studies.live.plotting import SessionPlotter
    from bouncemarket.studies.live.predictors import neural_method
    from bouncemarket.studies.live.session import SessionMetrics

    torch.set_num_threads(1)
    if (arguments.live_learn or arguments.tune_policy) and selected_device().type != "cpu":
        raise ValueError("Use --device cpu for adaptive live coordination and --training-device for the separate outcome learner")
    if arguments.tuner_config is not None and not arguments.tune_policy:
        raise ValueError("--tuner-config requires explicit --tune-policy")
    tuner_settings = load_tuner_settings(arguments.tuner_config) if arguments.tune_policy else None
    starting_parameters = PolicyParameters(
        arguments.min_win_probability, arguments.min_edge, arguments.max_share_price, arguments.bet_interval, arguments.min_bet_points
    )
    method = neural_method(arguments.model, key="selected")
    policy = PurchasePolicy(
        arguments.shares_per_round,
        arguments.bet_interval,
        arguments.max_share_price,
        arguments.min_win_probability,
        arguments.min_bet_points,
        min_points_per_round=arguments.min_points_per_round,
    )
    arguments.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(arguments.output / "automation-events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    stream = owners.enter_context(os.fdopen(descriptor, "w", encoding="utf-8"))
    metrics = SessionMetrics(method.training_ids, method.training_fingerprints, method.source_sha256, retain_history=arguments.plots)
    metrics.register_model(method)
    started = monotonic()
    plotter = (
        owners.enter_context(SessionPlotter(arguments.output / "plots", arguments.plot_interval, monotonic)) if arguments.plots else None
    )
    initial = metrics.sample(BettingSummary(0, 0, 0, 0, 0, 0, 0, mode="dry-run" if arguments.dry_run else "live"), 0)
    if initial is not None:
        _record_sample(stream, initial)
        if plotter is not None:
            plotter.request(initial)
    return _PreparedSession(method, policy, starting_parameters, tuner_settings, metrics, plotter, stream, started)


def _run_session(arguments: argparse.Namespace, session: _PreparedSession, cancellation: CancellationState | None) -> int:
    """
    Run live observations after local plot and evidence ownership is established.

    Args:
        arguments (argparse.Namespace): Explicit account, workload and optional training choices.
        session (_PreparedSession): Validated local sinks and model prepared before cancellable account initialization.
        cancellation (CancellationState | None): CLI phase owner used to protect final publication and resource drainage.

    Returns:
        int: Zero after normal collection and complete owned-resource cleanup.

    Raises:
        ValueError: If fresh-account recovery is unavailable.
    """
    from bouncemarket.cli.configuration import player_config
    from bouncemarket.cli.lifecycle import cleanup_scope
    from bouncemarket.game.automation import AutomaticBuyer
    from bouncemarket.game.benchmark_player import fresh_player
    from bouncemarket.game.capture import capture_rounds
    from bouncemarket.interruptions import defer_cancellation
    from bouncemarket.learning.online import OnlineLearner
    from bouncemarket.learning.tuning.runtime import RuntimePolicyTuner, parameters_digest
    from bouncemarket.studies.live.market import MarketRecorder

    method, policy, metrics, started = session.method, session.policy, session.metrics, session.started
    tuner_settings, starting_parameters = session.tuner_settings, session.parameters
    with (
        nullcontext(session.stream) as stream,
        OnlineLearner(
            arguments.model,
            tuple(
                arguments.learning_data
                or (Path("datasets/upstream-10000" if arguments.model is None else "studies/cascade-accuracy/data"),)
            ),
            arguments.output / "learning",
            device=arguments.training_device,
            epochs=arguments.train_epochs,
            every=arguments.train_every,
            window=arguments.training_window,
        )
        if arguments.live_learn
        else nullcontext(None) as learner,
        nullcontext(session.plotter) as plotter,
        RuntimePolicyTuner(
            starting_parameters,
            tuner_settings,
            arguments.output / "tuning",
            stream,
            shares_per_round=arguments.shares_per_round,
            max_shares=arguments.max_shares,
            max_points=arguments.max_points,
            min_points_per_round=arguments.min_points_per_round,
        )
        if tuner_settings is not None
        else nullcontext(None) as tuner,
        cleanup_scope(cancellation),
    ):
        config = player_config(arguments)
        buyer = AutomaticBuyer(
            config,
            method,
            arguments.max_shares,
            arguments.max_points,
            arguments.min_edge,
            policy=policy,
            clock=monotonic,
            dry_run=arguments.dry_run,
            require_account=True,
        )
        # Fresh-account creation follows model/cohort admission and preserves recovery before its single remote name request.
        if arguments.fresh_player or (arguments.live_learn and not arguments.reuse_player):
            from bouncemarket import env

            recovery = arguments.player_key or env.get("BOUNCEMARKET_PLAYER_KEY")
            if not recovery:
                raise ValueError("Fresh benchmarks require --player-key selecting an existing encrypted recovery recipient")
            destination = arguments.benchmark_key or Path(".config/local/benchmarks") / f"player-{secrets.token_hex(8)}.gpg"
            config = fresh_player(arguments.base_url, Path(recovery), destination)
            buyer.config = config
        buyer.stream = stream
        recorder = MarketRecorder(method, stream)
        seen: set[str] = set()
        active_round: str | None = None
        last_plot = started

        def publish_metrics(*, force_plot: bool = False) -> None:
            """
            Commit changed numerical session state and coalesce an optional background export.

            Args:
                force_plot (bool): Flush the complete latest retained history during final cleanup, regardless of cadence.

            Returns:
                None: Flushes data without waiting for rendering; unchanged video frames create no duplicate metrics sample.
            """
            nonlocal last_plot
            with defer_cancellation():
                now = monotonic()
                snapshot = metrics.sample(buyer.summary(), now - started, include_history=False)
                if snapshot is not None:
                    _record_sample(stream, snapshot)
                if plotter is not None and (force_plot or now - last_plot >= arguments.plot_interval):
                    # Retain exact per-change evidence while copying growing plot history only at export cadence.
                    full = metrics.snapshot()
                    if full is not None:
                        plotter.request(full)
                        last_plot = now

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

            Raises:
                ValueError: If a tuner attempts to change purchase controls inside the current drop.
            """
            nonlocal active_round, method
            if learner is not None:
                learner.poll()
                if active_round != trajectory.round_id:
                    replacement = learner.adopt()
                    if replacement is not None:
                        method = replacement
                        buyer.model = recorder.model = method
                        metrics.register_model(method)
                        stream.write(
                            json.dumps({"event": "model_adopted", "round_id": trajectory.round_id, "model_sha256": method.source_sha256})
                            + "\n"
                        )
                        stream.flush()
            if tuner is not None:
                parameters = tuner.begin_round(trajectory.round_id, method)
                digest = parameters_digest(parameters)
                if digest != buyer.policy_sha256:
                    if active_round == trajectory.round_id and buyer.policy_sha256:
                        raise ValueError("Tuned purchase controls cannot change inside a drop")
                    buyer.policy = parameters.purchase_policy(
                        arguments.shares_per_round, min_points_per_round=arguments.min_points_per_round
                    )
                    buyer.minimum_edge = parameters.min_edge
                    buyer.policy_sha256 = digest
            active_round = trajectory.round_id
            seen.add(trajectory.round_id)
            with processing_stage("Commit causal forecast and quote evidence"):
                quote = recorder.observe(trajectory, frame, state)
            if quote is not None:
                metrics.observe(quote)
                if tuner is not None:
                    tuner.observe(quote)
            with processing_stage("Order admission and decision filters"):
                buyer.observe(trajectory, frame, state)
            with processing_stage("Publish numerical session metrics"):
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
            if learner is not None:
                learner.observe_settlement(trajectory)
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
            if tuner is not None:
                tuner.settle(trajectory)

        publish_metrics()
        try:
            complete = capture_rounds(
                buyer.config,
                arguments.output,
                rounds=arguments.rounds,
                seconds=arguments.seconds,
                reconnect=True,
                on_market=observe,
                on_round=settle,
                on_retire=retire,
                on_result=result,
                on_account=account,
            )
        finally:
            if cancellation is not None:
                cancellation.begin_cleanup()
            try:
                try:
                    publish_metrics(force_plot=True)
                finally:
                    summary = buyer.report()
            finally:
                if method.release_round is not None:
                    for round_id in seen:
                        method.release_round(round_id)
    learning = (
        {
            "training_device": learner.device,
            "completed_fits": learner.completed_fits,
            "promotions": learner.promotions,
            "validation": asdict(learner.score),
            "training_window": learner.window,
        }
        if learner is not None
        else None
    )
    print(
        json.dumps(
            {
                "complete_rounds": complete,
                **asdict(summary),
                "forecast_metrics": asdict(metrics.summary()),
                "learning": learning,
                "tuning": {
                    "completed_fits": tuner.completed_fits,
                    "adoptions": tuner.adoptions,
                    "parameters": asdict(tuner.current),
                    "basis": "stressed quoted shadow bankroll",
                }
                if tuner is not None
                else None,
            }
        ),
        flush=True,
    )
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
    command.add_argument("--latency-trace", action="store_true", help="record bounded per-frame receipt, CPU, GPU and transfer spans")
    command.add_argument("--latency-max-frames", type=int, default=10000, help="retain at most this many public-event timing records")
    command.add_argument(
        "--tune-policy",
        action="store_true",
        help="initialize a secondary NN from command filters and tune between drops using past stressed-quote shadow growth",
    )
    command.add_argument(
        "--tuner-config",
        type=Path,
        help="optional grouped objective/search JSON; requires --tune-policy and never changes share or point authorization",
    )
    command.add_argument(
        "--live-learn",
        action="store_true",
        help="train settled rounds and gate adoption on fixed validation; fresh benchmark by default, or --reuse-player",
    )
    command.add_argument(
        "--training-device",
        choices=("auto", "mps", "cuda", "cpu"),
        default="auto",
        help="background training backend, independent of --device cpu",
    )
    command.add_argument(
        "--learning-data",
        nargs="+",
        type=Path,
        help="original training/validation datasets; packaged-model checkout default: datasets/upstream-10000",
    )
    command.add_argument("--train-epochs", type=int, default=200, help="optimizer steps per settled-round batch, 1-1000 (default: 200)")
    command.add_argument("--train-every", type=int, default=1, help="new independent settled rounds per coalesced fit, 1-100 (default: 1)")
    command.add_argument(
        "--training-window",
        type=int,
        help="pinned original plus rolling recent rounds, 4-10000 (default: original anchors plus 512, at least 512)",
    )
    player_selection = command.add_mutually_exclusive_group()
    player_selection.add_argument(
        "--fresh-player", action="store_true", help="encrypt and claim a random benchmark account instead of reusing the selected observer"
    )
    player_selection.add_argument(
        "--reuse-player", action="store_true", help="keep the selected existing observer during live learning, without creating an account"
    )
    command.add_argument(
        "--benchmark-key", type=Path, help="new encrypted benchmark recovery destination; defaults under ignored .config/local/benchmarks"
    )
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
    configure_minimum_spending(command)
    configure_policy_filters(command)
    command.add_argument("--rounds", type=int, default=3)
    command.add_argument(
        "--seconds", type=float, help="optional total wall-clock limit; omitted runs to --rounds with bounded stream reconnections"
    )
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(handler=_run, progress_stdout=True)


def configure_minimum_spending(command: argparse.ArgumentParser) -> None:
    """
    Declare the fixed spending target separately from tunable purchase filters.

    Args:
        command (argparse.ArgumentParser): Owning live or offline-study leaf parser.

    Returns:
        None: Adds one optional nonnegative spending target, disabled by default.
    """
    command.add_argument(
        "--min-points-per-round",
        type=float,
        default=0.0,
        help="force a per-drop spending target by bypassing probability/edge filters; "
        "price, funds, timing and caps still apply (default: 0)",
    )


def configure_policy_filters(command: argparse.ArgumentParser) -> None:
    """
    Share the five runtime starting filters with their independent study command.

    Args:
        command (argparse.ArgumentParser): Owning runtime or offline-study leaf parser.

    Returns:
        None: Adds the existing option names, aliases, domains and starting defaults once.
    """
    command.add_argument(
        "--bet-interval",
        type=float,
        default=0.0,
        help="minimum seconds after an accepted request finishes before the next share (default: 0)",
    )
    command.add_argument(
        "--max-share-price", type=float, default=1.0, help="finite nonnegative observed-quote ceiling; not a server-enforced fill-price cap"
    )
    command.add_argument(
        "--min-share-price",
        dest="min_bet_points",
        metavar="MIN_SHARE_PRICE",
        type=float,
        default=0.0,
        help="minimum observed one-share cost in points; not a server-enforced minimum charge (default: 0)",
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
