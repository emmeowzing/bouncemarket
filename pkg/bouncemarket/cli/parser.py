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
    boundary,
    brier,
    capture,
    corners,
    game,
    history,
    hybrid,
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
    studies,
    synthetic,
    tuner,
    watch,
)

__all__ = ["build_parser"]


def build_parser() -> argparse.ArgumentParser:
    """
    Build independent parser declarations without loading scientific runtimes.

    Returns:
        argparse.ArgumentParser: A fresh root parser with the existing commands and option ownership.
    """
    parser = argparse.ArgumentParser(description="Bounce Market Prediction: trajectory studies and explicit public-game workflows.")
    parser.set_defaults(progress_stdout=False)
    parser.add_argument("--debug", action="store_true", help="emit diagnostic logs; auto-bet progress uses stdout, other commands stderr")
    parser.add_argument(
        "--device", choices=("cpu", "mps", "cuda", "auto"), help="neural backend; overrides BOUNCEMARKET_DEVICE (CPU default)"
    )
    parser.add_argument(
        "--dataset-byte-budget", type=int, default=256 * 1024 * 1024, help="aggregate source-byte budget for stored datasets"
    )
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
        player_key.configure,
        analysis.configure,
        prediction.configure,
        replay.configure,
        modeling.configure,
        studies.configure,
        architectures.configure,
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
    ):
        configure(commands)
    return parser
