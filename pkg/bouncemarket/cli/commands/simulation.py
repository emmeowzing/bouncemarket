"""
Configure bounded synthetic trajectory dataset generation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _simulate(arguments: argparse.Namespace) -> int:
    """
    Generate offline rounds with known force and noise truth for pipeline studies.

    Args:
        arguments (argparse.Namespace): New dataset output, optional board, seeds, and noise levels.

    Returns:
        int: Zero after the synthetic dataset is retained.

    Raises:
        ValueError: If a mesh animation is requested for the unsupported candidate engine.
    """
    from importlib.resources import files

    from bouncemarket.game.board import parse_board
    from bouncemarket.physics.simulation import simulate_dataset

    board_data = (
        arguments.board.read_text(encoding="utf-8")
        if arguments.board is not None
        else files("bouncemarket").joinpath("assets/demo-board.json").read_text(encoding="utf-8")
    )
    board = parse_board(json.loads(board_data))
    if arguments.engine == "server":
        from bouncemarket.physics.server.simulation import simulate_server_dataset

        if arguments.measurement_noise or arguments.process_noise or arguments.quantization != 0.1:
            raise ValueError("The fixed-step server mode uses noiseless tenths-pixel observations")
        rounds = simulate_server_dataset(
            board, arguments.output, rounds=arguments.rounds, seed=arguments.seed, sample_hz=arguments.sample_hz
        )
    else:
        if arguments.mesh_output is not None:
            raise ValueError("Mesh animations require --engine server so simulated truth matches the declared mesh model")
        rounds = simulate_dataset(
            board,
            arguments.output,
            rounds=arguments.rounds,
            seed=arguments.seed,
            measurement_noise=arguments.measurement_noise,
            process_noise=arguments.process_noise,
            quantization=arguments.quantization,
            sample_hz=arguments.sample_hz,
        )
    if arguments.mesh_output is not None:
        from bouncemarket.visualization.mesh import render_mesh_animations

        for index, trajectory in enumerate(rounds, start=1):
            render_mesh_animations(
                trajectory,
                arguments.mesh_output,
                name=f"simulation-{index:03d}",
                resolution=arguments.mesh_resolution,
                speed=arguments.mesh_speed,
            )
    print(
        json.dumps({"examples": len(rounds), "complete_rounds": sum(trajectory.complete for trajectory in rounds), "source": "synthetic"})
    )
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    simulate = commands.add_parser("simulate", help="generate CPU rounds with declared force and noise truth")
    simulate.add_argument("--output", type=Path, required=True)
    simulate.add_argument("--board", type=Path)
    simulate.add_argument("--rounds", type=int, default=8)
    simulate.add_argument("--seed", type=int, default=7)
    simulate.add_argument("--engine", choices=("pymunk", "server"), default="pymunk")
    simulate.add_argument(
        "--sample-hz",
        type=int,
        choices=(60, 120, 240, 500, 1000),
        default=240,
        help="synthetic measurements per second; published-step engine supports at most its native 240 Hz",
    )
    simulate.add_argument("--mesh-output", type=Path, help="flat GIF destination; requires --engine server")
    simulate.add_argument("--mesh-resolution", type=int, default=10, help="1-16x actual mesh/grid resolution when GIFs are requested")
    simulate.add_argument("--mesh-speed", type=float, default=1.0, help="GIF playback speed relative to physical motion time")
    simulate.add_argument("--measurement-noise", type=float, default=0.0)
    simulate.add_argument("--process-noise", type=float, default=0.0)
    simulate.add_argument("--quantization", type=float, default=0.1)
    simulate.set_defaults(handler=_simulate)
