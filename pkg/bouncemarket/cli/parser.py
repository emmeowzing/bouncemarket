"""
Compose lightweight command declarations while preserving the existing CLI contract.
"""

from __future__ import annotations

import argparse

from bouncemarket.cli.commands import (
    analysis,
    architectures,
    automation,
    benchmark,
    betting_results,
    boundary,
    brier,
    capture,
    corners,
    game,
    history,
    history_cache,
    hybrid,
    latency,
    live,
    matrix,
    mesh,
    minimal,
    modeling,
    necessity,
    opportunity,
    player_key,
    prediction,
    refresh,
    rendering,
    replay,
    simulation,
    staged,
    stochastic,
    studies,
    synthetic,
    tuner,
    watch,
)

__all__ = ["build_parser", "configure_globals"]


def build_parser() -> argparse.ArgumentParser:
    """
    Build independent parser declarations without loading scientific runtimes.

    Returns:
        argparse.ArgumentParser: A fresh root parser with the existing commands and option ownership.
    """
    parser = argparse.ArgumentParser(description="Bounce Market Prediction: trajectory studies and explicit public-game workflows.")
    configure_globals(parser)
    commands = parser.add_subparsers(dest="command", required=True)

    # Each family owns its declarations and selected handlers; root options are resolved once.
    for configure in (
        synthetic.configure,
        benchmark.configure,
        game.configure_board,
        watch.configure,
        game.configure_orders,
        brier.configure_brier,
        capture.configure,
        history.configure,
        history_cache.configure,
        player_key.configure,
        analysis.configure,
        prediction.configure,
        replay.configure,
        modeling.configure,
        studies.configure,
        architectures.configure,
        stochastic.configure,
        latency.configure,
        matrix.configure,
        necessity.configure,
        opportunity.configure,
        tuner.configure,
        minimal.configure,
        hybrid.configure,
        boundary.configure,
        live.configure,
        simulation.configure,
        refresh.configure,
        mesh.configure,
        rendering.configure,
        corners.configure,
        staged.configure,
        automation.configure,
        betting_results.configure,
    ):
        configure(commands)
    return parser


def configure_globals(parser: argparse.ArgumentParser) -> None:
    """
    Declare process-owned options once for root and standalone mounts.

    Args:
        parser (argparse.ArgumentParser): Fresh owning parser.

    Returns:
        None: Adds logging, backend and source-budget declarations.
    """
    parser.set_defaults(progress_stdout=False)
    parser.add_argument("--debug", action="store_true", help="emit diagnostic logs; auto-bet progress uses stdout, other commands stderr")
    parser.add_argument(
        "--device", choices=("cpu", "mps", "cuda", "auto"), help="neural backend; overrides BOUNCEMARKET_DEVICE (CPU default)"
    )
    parser.add_argument(
        "--dataset-byte-budget", type=int, default=256 * 1024 * 1024, help="aggregate source-byte budget for stored datasets"
    )
