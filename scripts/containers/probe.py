"""
Verify image ownership, CPU resources, Tini and the separation of runtime and development dependencies.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def check_hypothetical_orders() -> None:
    """
    Verify installed dry-run decision and settlement code without an order transport call.

    Returns:
        None: Requires one simulated winning share, quote-based net points and zero live order reservations.
    """
    from attrs import evolve
    from bouncemarket.game.account import parse_account
    from bouncemarket.game.automation import AutomaticBuyer
    from bouncemarket.game.layout import canonical_board
    from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
    from bouncemarket.studies.live.market import MarketQuote
    from bouncemarket.studies.live.plotting import SessionPlotter
    from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue
    from bouncemarket.studies.live.session import SessionMetrics
    from bouncemarket.trajectories.records import Sample, Trajectory

    logging.info("Checking dry-run purchase and settlement without order transport")
    board = canonical_board()
    trajectory = Trajectory(
        "container-paper",
        "synthetic",
        board,
        (Sample(0, 210, 0), Sample(1, 210, 200), Sample(2, 210, board.height - board.ball_r)),
        start_observed=True,
        result_added=True,
        outcome="right",
        complete=True,
    )
    prefix = evolve(trajectory, complete=False, result_added=False, outcome=None, incomplete_reason="Synthetic prefix")
    method = ForecastMethod("paper", lambda path, frame: ForecastValue(0.9), (), (), "synthetic", "", "Synthetic dry-run probe")
    player = PlayerConfig("https://example.test", "00000000-0000-4000-8000-000000000001")
    buyer = AutomaticBuyer(player, method, max_orders=2, max_points=10000, dry_run=True)
    buyer.observe_account(
        parse_account(
            json.dumps(
                {"points": 10, "shares": {"left": 0, "right": 0}, "spent": 0, "last_won": 0, "name": "synthetic-private-name"}
            ).encode()
        )
    )
    metrics = SessionMetrics((), (), "synthetic")
    metrics.observe(MarketQuote(trajectory.round_id, 1, 1 / 60, 1 / 60, 0.9, 0.4, 0.6, 0.4, 0.6, True, "right"))
    with patch("bouncemarket.game.automation.buy_share", side_effect=AssertionError("Dry-run reached order transport")) as submit:
        buyer.observe(prefix, 1, GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6)))
        buyer.settle(trajectory)
        metrics.settle(trajectory)
        result = buyer.report()
        submit.assert_not_called()
    assert result.order_attempts == result.accepted_orders == result.worst_case_points_reserved == 0
    assert result.mode == "dry-run" and result.hypothetical is not None
    assert result.hypothetical.simulated_shares == result.hypothetical.wins == 1
    assert result.hypothetical.losses == result.hypothetical.unsettled_shares == 0
    assert abs(result.hypothetical.settled_net_points - 0.4) < 1e-12
    assert result.account is not None and result.account.current_points == 10
    assert result.performance is not None and result.performance.basis == "quoted"
    snapshot = metrics.sample(result, 1.0)
    assert snapshot is not None and snapshot.samples[-1].forecast.scored_rounds == 1
    with TemporaryDirectory(prefix="bouncemarket-paper-plots-") as directory:
        destination = Path(directory) / "plots"
        with SessionPlotter(destination, 10.0, lambda: 0.0) as plotter:
            plotter.request(snapshot)
        receipt = json.loads((destination / "session-metrics.json").read_text())
        assert set(receipt["artifacts"]) == {"accuracy.png", "balance.png", "betting.png"}
        assert all((destination / name).is_file() for name in receipt["artifacts"])
        assert "synthetic-private-name" not in json.dumps(receipt)
    logging.info("Verified simulated win, quoted point result and zero live order calls")


def main() -> int:
    """
    Exercise the installed image contract from a caller-mounted read-only probe.

    Returns:
        int: Zero after the selected image satisfies its runtime and dependency contract.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    logging.info("Starting non-root container contract probe")
    assert os.getuid() != 0
    assert Path("/proc/1/comm").read_text().strip() == "tini"
    for name in ("pytest", "ruff", "mypy", "poetry"):
        present = importlib.util.find_spec(name) is not None
        if name == "poetry" and arguments.development:
            present = shutil.which(name) is not None
        assert present == arguments.development, name
    assert (shutil.which("git") is not None) == arguments.development
    assert not Path("/workspace/.git").exists() and not Path("/workspace/.config").exists()
    assert not Path("/workspace/captures").exists() and not Path("/workspace/studies").exists()

    import torch
    from bouncemarket.game.layout import canonical_board
    from bouncemarket.learning.artifacts import load_model

    model, identities = load_model()
    assert identities and all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert torch.version.cuda is None
    assert len(canonical_board().pins) == 90
    check_hypothetical_orders()
    package = importlib.util.find_spec("bouncemarket")
    assert package is not None and package.origin is not None
    assert ("/workspace/pkg/" in package.origin) == arguments.development
    logging.info("Verified Tini, non-root execution, CPU weights, canonical geometry and dependency ownership")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
