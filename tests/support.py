"""
Construct analytic round evidence independently of the candidate rigid-body engine.
"""

from __future__ import annotations

import json
from pathlib import Path

import cattrs
import numpy as np
from attrs import evolve
from bouncemarket.game.board import Board
from bouncemarket.learning.tuning.records import QuoteRound, TuningQuote
from bouncemarket.studies.opportunity.records import PublicQuote
from bouncemarket.trajectories.records import Sample, Trajectory
from bouncemarket.trajectories.serialization import save_trajectory

__all__ = ["analytic_round", "canonical_round", "tuning_round", "market_capture"]


def analytic_round(round_id: str = "synthetic-analytic", *, x: float = 40.0, vx: float = 10.0, noise: float = 0.0) -> Trajectory:
    """
    Generate known constant-gravity motion with optional interior measurement noise.

    Args:
        round_id (str): Synthetic independent example identity.
        x (float): Initial horizontal position in pixels.
        vx (float): Constant horizontal velocity in pixels/second.
        noise (float): Interior coordinate standard deviation in pixels.

    Returns:
        Trajectory: Complete one-second round with gravity 200 pixels/second squared.
    """
    board = Board(200, 102, 2, 1, 90, (), 0, 5)
    times = np.arange(61, dtype=np.float64) / 60
    positions = np.column_stack((x + vx * times, 100 * times**2))
    if noise:
        positions[3:-3] += np.random.default_rng(19).normal(0, noise, size=positions[3:-3].shape)
    samples = tuple(Sample(frame, float(point[0]), float(point[1])) for frame, point in enumerate(positions))
    return Trajectory(
        round_id,
        "synthetic",
        board,
        samples,
        start_observed=True,
        result_added=True,
        outcome="right" if samples[-1].x >= board.width / 2 else "left",
        complete=True,
    )


def canonical_round(round_id: str = "canonical-example", *, start: float = 180) -> Trajectory:
    """
    Build a complete deterministic test drop using the reviewed real pin layout.

    Args:
        round_id (str): Synthetic independent test identity.
        start (float): Explicit resting launch coordinate within the physical board.

    Returns:
        Trajectory: Source-matched synthetic positions on the canonical 90-pin board.

    Raises:
        ValueError: If a symmetric or trapped launch does not reach the floor within the solver horizon.
    """
    from bouncemarket.game.layout import canonical_board
    from bouncemarket.physics.server.solver import simulate_server

    board = canonical_board()
    trace = simulate_server(board, start)
    if not trace.landed or trace.outcome is None or trace.floor_x is None:
        raise ValueError("Choose a canonical test launch that reaches the floor within the solver horizon")
    samples = tuple(Sample(index, round(state.x, 1), round(state.y, 1)) for index, state in enumerate(trace.states))
    # The broadcast omits its terminal crossing; the synthetic fixture can retain the modeled floor contact explicitly.
    if samples[-1].y < board.height - board.ball_r:
        samples += (Sample(len(samples), trace.floor_x, board.height - board.ball_r),)
    return Trajectory(round_id, "synthetic", board, samples, start_observed=True, result_added=True, outcome=trace.outcome, complete=True)


def tuning_round(index: int, *, won: bool = True, cost: float = 0.3) -> QuoteRound:
    """
    Construct an explicitly synthetic independent tape with a monotonic capture clock.

    Args:
        index (int): Independent identity and receipt-clock offset.
        won (bool): Later right outcome.
        cost (float): Executable right quote.

    Returns:
        QuoteRound: Three actual-announcement stand-ins with a fixed causal forecast.
    """
    return QuoteRound(
        f"synthetic-{index}",
        f"motion-{index}",
        "frozen-model",
        tuple(TuningQuote(frame, index * 10.0 + seconds, 0.2, 0.8, 0.8, cost, True) for frame, seconds in ((5, 0.1), (6, 0.2), (10, 0.8))),
        won,
    )


def market_capture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """
    Build synthetic ownership fixtures on canonical geometry without collecting or spending points.

    Args:
        tmp_path (Path): Isolated pytest directory.

    Returns:
        tuple[Path, Path, Path]: Earlier development, later evaluation and mixed public/private test stream.
    """
    development, confirmation, events = tmp_path / "development", tmp_path / "confirmation", tmp_path / "events.jsonl"
    development.mkdir()
    confirmation.mkdir()
    template = canonical_round()
    quotes = []
    for index in range(12):
        identity = f"opportunity-fixture-{index:02}"
        samples = (evolve(template.samples[0], x=template.samples[0].x + index * 0.01), *template.samples[1:])
        trajectory = evolve(template, round_id=identity, source="historical", samples=samples)
        save_trajectory(trajectory, (development if index < 8 else confirmation) / f"round-{identity}.json")
        for frame in (5, 29, 35, 65):
            quote = PublicQuote(identity, frame, 0.75, 0.25, 0.8, 0.3, True)
            quotes.append(
                {
                    "event": "quote_forecast",
                    "quote": {
                        **cattrs.unstructure(quote),
                        "unused_private_field": "never-export",
                        "received_seconds": index * 10.0 + frame / 60,
                    },
                }
            )
    events.write_text("\n".join(json.dumps(item) for item in [*quotes, {"event": "private_account", "secret": "never-export"}]) + "\n")
    return development, confirmation, events
