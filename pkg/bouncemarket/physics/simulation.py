"""
Generate independently seeded synthetic rounds with declared force and noise truth.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Literal

import cattrs
import numpy as np

from bouncemarket.game.board import Board
from bouncemarket.physics.engine import trace_ball
from bouncemarket.physics.parameters import PhysicsParameters
from bouncemarket.physics.records import BallState
from bouncemarket.trajectories.records import Sample, Trajectory, bottom_contact
from bouncemarket.trajectories.serialization import save_trajectory

__all__ = ["simulate_dataset"]


def simulate_dataset(
    board: Board,
    output: Path,
    *,
    rounds: int = 8,
    seed: int = 7,
    parameters: PhysicsParameters | None = None,
    measurement_noise: float = 0.0,
    process_noise: float = 0.0,
    quantization: float = 0.1,
    sample_hz: int = 60,
) -> tuple[Trajectory, ...]:
    """
    Create a bounded CPU dataset whose noise is explicitly synthetic.

    Args:
        board (Board): Explicit pin and wall geometry.
        output (Path): New dataset directory; existing files are never overwritten.
        rounds (int): Positive number of independently seeded examples.
        seed (int): Base seed; each round has an independent deterministic substream.
        parameters (PhysicsParameters | None): Known candidate physics; None selects the declared default model.
        measurement_noise (float): Gaussian coordinate noise standard deviation in pixels.
        process_noise (float): Gaussian per-frame acceleration noise standard deviation in pixels/second squared.
        quantization (float): Coordinate rounding interval in pixels.
        sample_hz (int): Synthetic measurement cadence, 60 through 1000 Hz; integration follows the declared smaller step.

    Returns:
        tuple[Trajectory, ...]: Retained complete or explicitly partial synthetic examples.

    Raises:
        ValueError: If workload, numerical noise bounds, or output ownership is invalid.
    """
    if (
        rounds < 1
        or not 60 <= sample_hz <= 1000
        or not 0 <= seed < 2**32
        or not all(math.isfinite(value) for value in (measurement_noise, process_noise, quantization))
        or not 0 <= measurement_noise <= 10
        or not 0 <= process_noise <= 10000
        or not 0 < quantization <= 10
    ):
        raise ValueError("Use bounded round count, seed, and finite synthetic noise/quantization inputs")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty synthetic dataset directory")
    parameters = parameters if parameters is not None else PhysicsParameters()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "generator": "pymunk-independent-rounds-v1",
        "seed": seed,
        "parameters": cattrs.unstructure(parameters),
        "board": cattrs.unstructure(board),
        "measurement_noise_pixels": measurement_noise,
        "process_noise_acceleration": process_noise,
        "quantization_pixels": quantization,
        "sample_hz": sample_hz,
    }
    identity = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:12]
    result: list[Trajectory] = []
    digests: dict[str, str] = {}
    logging.info("Generating %d independent synthetic CPU rounds", rounds)
    for index in range(rounds):
        random = np.random.default_rng(np.random.SeedSequence([seed, index]))
        initial = BallState(float(random.uniform(board.width * 0.15, board.width * 0.85)), 0, float(random.uniform(-20, 20)), 0)
        trace = trace_ball(
            board,
            initial,
            parameters,
            fps=sample_hz,
            frames=min(10000, 30 * sample_hz),
            acceleration_noise=process_noise,
            seed=(seed + index) % 2**32,
        )
        positions = np.asarray([(state.x, state.y) for state in trace.states])
        if measurement_noise:
            positions += random.normal(0.0, measurement_noise, size=positions.shape)
        positions = np.round(positions / quantization) * quantization
        samples = tuple(Sample(frame, float(point[0]), float(point[1])) for frame, point in enumerate(positions))
        outcome: Literal["left", "right"] = "left" if trace.states[-1].x < board.width / 2 else "right"
        complete = trace.landed and bottom_contact(samples, board) != "unobserved"
        trajectory = Trajectory(
            f"synthetic-{identity}-{index:06d}",
            "synthetic",
            board,
            samples,
            fps=sample_hz,
            start_observed=True,
            result_added=trace.landed,
            outcome=outcome if trace.landed else None,
            complete=complete,
            incomplete_reason="" if complete else "Model horizon or noisy bottom evidence prevents completion",
        )
        digests[trajectory.round_id] = save_trajectory(trajectory, output / f"round-{trajectory.round_id}.json")
        result.append(trajectory)
    metadata["round_digests"] = digests
    (output / "simulation.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logging.info("Saved %d synthetic examples with declared force/noise truth", len(result))
    return tuple(result)
