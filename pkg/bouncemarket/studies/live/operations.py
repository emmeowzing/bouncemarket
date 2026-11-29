"""
Separate bounded headless forecast/order collection from replayable scoring and presentation.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

from attrs import asdict

from bouncemarket.game.automation import AutomaticBuyer, BettingSummary, PurchasePolicy
from bouncemarket.game.capture import capture_rounds
from bouncemarket.game.layout import require_canonical_layout
from bouncemarket.learning.artifacts import load_model
from bouncemarket.studies.live.market import MarketRecorder

if TYPE_CHECKING:
    from bouncemarket.game.models import GameState, PlayerConfig
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["collect_market", "render_market"]

_LOGGER = logging.getLogger(__name__)


def collect_market(
    config: PlayerConfig,
    output: Path,
    *,
    rounds: int,
    seconds: float,
    model_path: Path | None = None,
    max_orders: int | None = None,
    max_points: float | None = None,
    minimum_edge: float = 0.05,
    purchase_policy: PurchasePolicy | None = None,
    dry_run: bool = False,
) -> dict[str, object]:
    """
    Collect public observations and optional explicitly bounded orders with weights frozen before the stream.

    Args:
        config (PlayerConfig): Existing observer, held only in memory.
        output (Path): New exclusively owned study root.
        rounds (int): Requested complete independent drops.
        seconds (float): Bounded stream duration.
        model_path (Path | None): Explicit portable weights; None selects the packaged default.
        max_orders (int | None): Explicit attempt limit; None disables orders.
        max_points (float | None): Explicit worst-case point budget; required together with max_orders.
        minimum_edge (float): Minimum model probability minus actual quoted one-share cost.
        purchase_policy (PurchasePolicy | None): Optional fixed per-round quantity, timing and observed-quote filters; None uses defaults.
        dry_run (bool): Simulate quoted purchases and outcomes without submitting orders; requires explicit simulation limits.

    Returns:
        dict[str, object]: Actual complete-drop and attempted-order counts, retained even after a failed stream.

    Raises:
        ValueError: If output ownership, board layout or explicit order limits are invalid.
    """
    from bouncemarket.game.board import fetch_board

    if output.exists() or (max_orders is None) != (max_points is None):
        raise ValueError("Choose a new collection directory and supply both order limits or neither")
    if dry_run and max_orders is None:
        raise ValueError("Dry-run collection requires both share and point simulation limits")
    require_canonical_layout(fetch_board(config.base_url))
    model, _ = load_model(model_path)
    output.mkdir(parents=True)
    data = output / "data"
    raw = data / datetime.now(UTC).date().isoformat() / "rounds"
    data.mkdir()
    (data / "model.json").write_bytes(
        model_path.read_bytes() if model_path is not None else files("bouncemarket").joinpath("assets/default-model.json").read_bytes()
    )
    count = 0
    observed_complete = 0
    selected_policy = purchase_policy if purchase_policy is not None else PurchasePolicy()
    report: dict[str, object] = {
        "target_rounds": rounds,
        "complete_rounds": 0,
        "orders_enabled": max_orders is not None and not dry_run,
        "dry_run": dry_run,
        "max_orders": max_orders,
        "max_points": max_points,
        "minimum_edge": minimum_edge,
        "purchase_policy": asdict(selected_policy),
        "order_attempts": 0,
        "execution_price": "Unavailable; quoted costs are not asserted execution charges",
    }
    with (data / "events.jsonl").open("x", encoding="utf-8") as stream:
        recorder = MarketRecorder(model, stream)
        buyer = (
            AutomaticBuyer(
                config,
                model,
                max_orders,
                max_points,
                minimum_edge,
                stream=stream,
                policy=selected_policy,
                clock=time.monotonic,
                dry_run=dry_run,
            )
            if max_orders is not None and max_points is not None
            else None
        )

        def observe(trajectory: Trajectory, frame: int, state: GameState) -> None:
            """
            Commit the forecast before any optional one-share attempt from that same observation.

            Args:
                trajectory (Trajectory): Current caller-owned prefix.
                frame (int): Announced causal cutoff.
                state (GameState): Same update's public quote and admission state.

            Returns:
                None: Flushes a forecast, then optionally one bounded non-retryable order attempt.
            """
            require_canonical_layout(trajectory.board)
            recorder.observe(trajectory, frame, state)
            if buyer is not None:
                buyer.observe(trajectory, frame, state)

        def settle(trajectory: Trajectory) -> None:
            """
            Retain complete settlement counts even when a later stream operation fails.

            Args:
                trajectory (Trajectory): Collector-saved independent complete drop.

            Returns:
                None: Flushes settlement before admitting the next complete-drop count.
            """
            nonlocal observed_complete
            recorder.settle(trajectory)
            observed_complete += 1

        try:
            count = capture_rounds(
                config,
                raw,
                rounds=rounds,
                seconds=seconds,
                on_market=observe,
                on_round=settle,
                on_result=buyer.settle if buyer is not None else None,
            )
        finally:
            report["complete_rounds"] = observed_complete
            report["order_attempts"] = buyer.orders if buyer is not None else 0
            if buyer is not None:
                report.update(asdict(buyer.report()))
            (data / "collection.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    _LOGGER.info("Completed headless collection: %d/%d drops and %d order attempts", count, rounds, report["order_attempts"])
    return report


def render_market(output: Path) -> dict[str, object]:
    """
    Score only committed observed-open probabilities and render frozen collected inputs without network or orders.

    Args:
        output (Path): Existing exclusively owned collection root.

    Returns:
        dict[str, object]: Forecast metrics, accepted/unknown order counts and generated artifact inventory.
    """
    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.studies.live.market import MarketQuote
    from bouncemarket.studies.live.records import OnlinePrediction
    from bouncemarket.studies.live.rendering import render_live_study
    from bouncemarket.studies.live.reporting import write_report
    from bouncemarket.studies.live.scoring import score_predictions
    from bouncemarket.studies.models.records import ProbabilityPoint
    from bouncemarket.trajectories.serialization import record_converter
    from bouncemarket.visualization.trajectories import render_study

    data = output / "data"
    rounds = combine_datasets(tuple(sorted(data.glob("*/rounds"))))
    completed = {trajectory.round_id: trajectory for trajectory in rounds}
    model, ids = load_model(data / "model.json")
    predictions = []
    orders: list[dict[str, object]] = []
    summary: BettingSummary | None = None
    with (data / "events.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("event") == "automation_summary":
                summary = record_converter().structure({key: value for key, value in event.items() if key != "event"}, BettingSummary)
            if str(event.get("event", "")).startswith("order_"):
                orders.append(event)
            if event.get("event") != "quote_forecast":
                continue
            quote = record_converter().structure(event["quote"], MarketQuote)
            if not quote.betting_open or quote.round_id not in completed:
                continue
            trajectory = completed[quote.round_id]
            sample = next(sample for sample in trajectory.samples if sample.frame == quote.frame)
            predictions.append(
                OnlinePrediction(
                    quote.round_id,
                    ProbabilityPoint(
                        quote.frame,
                        quote.seconds,
                        sample.y / (trajectory.board.height - trajectory.board.ball_r),
                        quote.probability_right,
                    ),
                    quote.received_seconds,
                )
            )
    selected = tuple(predictions)
    evaluation = score_predictions(selected, completed, training_ids=ids, training_fingerprints=model.training_fingerprints)
    figures = output / ".rendering"
    figures.mkdir()
    artifacts = render_live_study(
        evaluation, figures, label="Frozen headless model", model=model, training_contract=model.training_fingerprint_contract
    )
    report = write_report(evaluation, selected, completed, data, training_contract=model.training_fingerprint_contract, artifacts=artifacts)
    for index, trajectory in enumerate(rounds, start=1):
        require_canonical_layout(trajectory.board)
        render_study(trajectory, figures / f"drop-{index:03d}")
    from bouncemarket.visualization.saved import publish_flat_studies

    flat = output / ".flat"
    publish_flat_studies(figures, flat)
    import shutil

    for path in flat.iterdir():
        shutil.move(path, (output if path.suffix in {".png", ".gif"} else data) / path.name)
    shutil.rmtree(figures)
    flat.rmdir()
    report["order_attempts"] = sum(event["event"] == "order_attempt" for event in orders)
    report["orders_accepted"] = sum(event["event"] == "order_accepted" for event in orders)
    report["orders_failed_or_unknown"] = sum(event["event"] == "order_failed_or_unknown" for event in orders)
    if summary is not None:
        report.update(asdict(summary))
    report["net_profit"] = None
    report["execution_price"] = "Unavailable; quotes are not asserted execution charges"
    (data / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    _LOGGER.info("Rendered %d complete headless drops from frozen event evidence", len(rounds))
    return report
