"""
Generate explicitly synthetic fixed-step rounds compatible with the conditional launch mesh.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs
import numpy as np

from bouncemarket.physics.server.prior import LaunchPrior
from bouncemarket.physics.server.records import SOURCE_REVISION, ServerParameters
from bouncemarket.physics.server.solver import simulate_server
from bouncemarket.trajectories.records import Sample, Trajectory, bottom_contact
from bouncemarket.trajectories.serialization import save_trajectory

if TYPE_CHECKING:
    from bouncemarket.game.board import Board

__all__ = ["simulate_server_dataset"]

_DEFAULT_PARAMETERS = ServerParameters()


def simulate_server_dataset(
    board: Board, output: Path, *, rounds: int = 1, seed: int = 7, parameters: ServerParameters = _DEFAULT_PARAMETERS, sample_hz: int = 240
) -> tuple[Trajectory, ...]:
    """
    Simulate independent resting launches with the published-step assumptions and declared truth.

    Args:
        board (Board): Explicit physical geometry.
        output (Path): New raw synthetic dataset directory.
        rounds (int): Positive independent example count.
        seed (int): Explicit base seed for independent NumPy substreams.
        parameters (ServerParameters): Fixed gravity and normal restitution.
        sample_hz (int): Synthetic state cadence, 60, 120 or native 240 Hz, independent of web broadcasts.

    Returns:
        tuple[Trajectory, ...]: Retained synthetic rounds, with incomplete horizons kept explicit.

    Raises:
        ValueError: If workload, seed or output ownership is invalid.
    """
    if rounds < 1 or not 0 <= seed < 2**32 or sample_hz not in {60, 120, 240} or output.exists() and any(output.iterdir()):
        raise ValueError("Use a positive sample count, bounded seed and new synthetic dataset directory")
    output.mkdir(parents=True, exist_ok=True)
    prior = LaunchPrior(board.width)
    result = []
    logging.info("Simulating %d independent fixed-step synthetic launches", rounds)
    for index in range(rounds):
        random = np.random.default_rng(np.random.SeedSequence([seed, index]))
        start = prior.start(int(random.integers(0, 2**53)))
        trace = simulate_server(board, start, parameters, frames=1800 * sample_hz // 60, sample_hz=sample_hz)
        samples = tuple(Sample(frame, round(state.x, 1), round(state.y, 1)) for frame, state in enumerate(trace.states))
        complete = trace.landed and bottom_contact(samples, board) != "unobserved"
        trajectory = Trajectory(
            f"synthetic-server-{seed}-{index:06d}",
            "synthetic",
            board,
            samples,
            fps=sample_hz,
            start_observed=True,
            result_added=trace.landed,
            outcome=trace.outcome,
            complete=complete,
            incomplete_reason="" if complete else "Fixed-step horizon or terminal contact evidence is incomplete",
        )
        save_trajectory(trajectory, output / f"round-{trajectory.round_id}.json")
        result.append(trajectory)
    with (output / "simulation.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "generator": "published-fixed-step-v1",
                "source_revision": SOURCE_REVISION,
                "seed": seed,
                "parameters": cattrs.unstructure(parameters),
                "board": cattrs.unstructure(board),
                "fps": sample_hz,
                "physics_hz": 240,
                "position_decimals": 1,
                "process_noise": 0,
                "measurement_noise": 0,
            },
            stream,
            indent=2,
        )
        stream.write("\n")
    return tuple(result)
