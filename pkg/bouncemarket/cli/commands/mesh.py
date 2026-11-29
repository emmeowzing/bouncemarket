"""
Declare stored-round adaptive mesh and spatial probability animations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _likelihood(arguments: argparse.Namespace) -> int:
    """
    Estimate independent synthetic endpoint likelihoods on explicitly selected board geometry.

    Args:
        arguments (argparse.Namespace): Reference geometry, bounded simulation/grid inputs and new study output.

    Returns:
        int: Zero after figures and per-run endpoint/visit evidence are retained.
    """
    from bouncemarket.studies.likelihood import render_likelihood_study

    if arguments.report is not None:
        from bouncemarket.studies.likelihood_rendering import replay_likelihood_study

        report = replay_likelihood_study(arguments.report, arguments.output, bootstrap_samples=arguments.bootstrap_samples)
    else:
        from bouncemarket.trajectories.serialization import load_trajectory

        report = render_likelihood_study(
            load_trajectory(arguments.input).board,
            arguments.output,
            runs=arguments.runs,
            seed=arguments.seed,
            sample_hz=arguments.sample_hz,
            columns=arguments.columns,
            rows=arguments.rows,
            minimum_visits=arguments.minimum_visits,
        )
    print(json.dumps({"runs": report["runs"], "unresolved_runs": report["unresolved_runs"], "output": str(arguments.output)}))
    return 0


def _mesh(arguments: argparse.Namespace) -> int:
    """
    Animate a stored launch without collecting data, fitting a model or placing orders.

    Args:
        arguments (argparse.Namespace): Stored round, output prefix and bounded animation inputs.

    Returns:
        int: Zero after both GIFs and their interpretation receipt are written.
    """
    from bouncemarket.game.layout import require_canonical_layout
    from bouncemarket.physics.server.records import ServerParameters
    from bouncemarket.trajectories.serialization import load_trajectory
    from bouncemarket.visualization.mesh import render_mesh_animations

    trajectory = load_trajectory(arguments.input)
    require_canonical_layout(trajectory.board)
    report = render_mesh_animations(
        trajectory,
        arguments.output,
        parameters=ServerParameters(arguments.gravity, arguments.restitution),
        every=arguments.every,
        animation_fps=arguments.fps,
        max_frames=arguments.max_frames,
        points=arguments.points,
        resolution=arguments.resolution,
        speed=arguments.speed,
        bandwidth=arguments.bandwidth,
        name=arguments.name,
        density_decades=arguments.density_decades,
        replay=arguments.replay,
        launch_samples=arguments.launch_points,
        endpoint_samples=arguments.endpoint_points,
    )
    print(json.dumps({"animations": 2, "sampled_paths": report["sampled_paths"], "output": str(arguments.output)}))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register bounded mesh animation without importing Matplotlib or physics runtimes.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds the stored-round mesh animation command.
    """
    command = commands.add_parser("mesh-study", help="animate adaptive launch intervals and a sampled probability mesh across the board")
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--output", type=Path, default=Path("studies/mesh"))
    command.add_argument("--name", default="")
    command.add_argument("--gravity", type=float, default=400.0)
    command.add_argument("--restitution", type=float, default=0.85)
    command.add_argument("--every", type=int, default=3)
    command.add_argument("--fps", type=int, default=20)
    command.add_argument("--max-frames", type=int, default=160)
    command.add_argument("--points", type=int, default=128)
    command.add_argument(
        "--launch-points", type=int, help="16-4096 finer frozen launch strata; defaults to the resolution budget, capped at 2048"
    )
    command.add_argument("--endpoint-points", type=int, default=16, help="4-64 current-state endpoint simulations per displayed cutoff")
    command.add_argument("--resolution", type=int, default=10, help="1-16x multiplier for mesh computation and each spatial grid axis")
    command.add_argument("--speed", type=float, default=1.0, help="playback relative to physical motion time; 0.75 slows and 1.1 speeds up")
    command.add_argument("--bandwidth", type=float, default=8.0, help="probability-field smoothing in pixels")
    command.add_argument(
        "--density-decades", type=float, default=5.0, help="logarithmic density contrast below the global peak, 1-12 decades"
    )
    command.add_argument("--replay", type=Path, help="saved mesh-inputs.json; reuses exact numerical paths, cells and timing")
    command.set_defaults(handler=_mesh)
    likelihood = commands.add_parser(
        "likelihood-study", help="plot independent-run pre-close visit and endpoint likelihoods over the board"
    )
    likelihood_source = likelihood.add_mutually_exclusive_group(required=True)
    likelihood_source.add_argument("--input", type=Path, help="stored round supplying board geometry for new simulations")
    likelihood_source.add_argument("--report", type=Path, help="retained likelihood.json; render without simulation")
    likelihood.add_argument(
        "--bootstrap-samples", type=int, default=1000, help="independent-run bootstrap replicates for saved-report rendering"
    )
    likelihood.add_argument("--output", type=Path, default=Path("studies/endpoint-likelihood"))
    likelihood.add_argument("--runs", type=int, default=1000)
    likelihood.add_argument("--seed", type=int, default=7)
    likelihood.add_argument("--sample-hz", type=int, choices=(60, 120, 240), default=240)
    likelihood.add_argument("--columns", type=int, default=64)
    likelihood.add_argument("--rows", type=int, default=96)
    likelihood.add_argument("--minimum-visits", type=int, default=5)
    likelihood.set_defaults(handler=_likelihood)
