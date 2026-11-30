"""
Verify manual research routes, immutable artifacts, canonical geometry and explicit per-dispatch spend ownership.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from attrs import evolve
from bouncemarket import env
from bouncemarket.game.layout import canonical_board, require_canonical_layout
from bouncemarket.game.models import GameState, MarketPrices, PlayerConfig
from bouncemarket.studies.live import operations
from bouncemarket.trajectories.records import Arrival, Trajectory
from bouncemarket.trajectories.serialization import save_trajectory

from scripts.ci.research import ResearchConfig, collect, manifest, present, resolve, verify_input
from tests.support import canonical_round


@pytest.mark.parametrize("module", ["scripts.setup_research", "scripts.ci.research", "scripts.ci.publication"])
def test_research_entrypoints_expose_help_before_external_actions(module: str) -> None:
    """
    Exercise the actual documented module launchers before any provider action.

    Args:
        module (str): Maintained setup, phase or publication entrypoint.

    Returns:
        None: Help exits successfully without collection credentials or GitHub action outputs.
    """
    result = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True, text=True, check=False, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout and "--debug" in result.stdout


@pytest.mark.parametrize("mode", ["refresh", "live", "train", "bet"])
def test_manual_routes_freeze_inputs_and_detect_changed_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """
    Admit every declared route and reject producer drift before a later stage consumes it.

    Args:
        tmp_path (Path): Isolated immutable stage state.
        monkeypatch (pytest.MonkeyPatch): Synthetic platform context without credentials.
        mode (str): Declared manual research route.

    Returns:
        None: Required input ownership, explicit limits and source-byte verification are established.
    """
    fixture = Path(__file__).parent / f"fixtures/events/research/{mode}.json"
    for name, value in {
        "GITHUB_EVENT_PATH": str(fixture),
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_SHA": "a" * 40,
        "GITHUB_REPOSITORY": "example/research",
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1",
        "BOUNCEMARKET_BASE_URL": "https://game.example",
    }.items():
        monkeypatch.setitem(env, name, value)
    root = tmp_path / "state"
    config = resolve(root)
    assert config.mode == mode
    if mode == "train":
        with pytest.raises(ValueError, match="100 minutes"):
            evolve(config, rounds=100, seconds=3600)
    manifest(root, "resolve", config)
    verify_input(root, "resolve", config)
    if mode == "live":
        (root / "redirect").symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(ValueError, match="symlinks"):
            verify_input(root, "resolve", config)
        (root / "redirect").unlink()
    (root / "settings.json").write_bytes((root / "settings.json").read_bytes() + b" ")
    with pytest.raises(ValueError, match="bytes differ"):
        verify_input(root, "resolve", config)
    if mode == "bet":
        monkeypatch.setitem(env, "GITHUB_RUN_ATTEMPT", "2")
        with pytest.raises(ValueError, match="not retryable"):
            collect(root, config)


def test_betting_limits_are_required_before_run_state_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reject a manual betting request without both independently explicit caps.

    Args:
        tmp_path (Path): Isolated malformed event and untouched run destination.
        monkeypatch (pytest.MonkeyPatch): Synthetic default-branch platform context.

    Returns:
        None: No game access or run-state write occurs before spend authorization is complete.
    """
    event = json.loads((Path(__file__).parent / "fixtures/events/research/bet.json").read_text())
    event["inputs"]["max_points"] = "10000"
    path = tmp_path / "event.json"
    path.write_text(json.dumps(event))
    for name, value in {
        "GITHUB_EVENT_PATH": str(path),
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_SHA": "a" * 40,
        "GITHUB_REPOSITORY": "example/research",
        "GITHUB_RUN_ID": "123",
        "GITHUB_RUN_ATTEMPT": "1",
    }.items():
        monkeypatch.setitem(env, name, value)
    assert resolve(tmp_path / "valid-state").max_points == 10000
    event["inputs"]["max_points"] = ""
    path.write_text(json.dumps(event))
    with pytest.raises(ValueError, match="explicitly supply"):
        resolve(tmp_path / "state")
    assert not (tmp_path / "state").exists()


def test_canonical_pin_layout_accepts_only_the_reviewed_physical_geometry() -> None:
    """
    Preserve exact ordered pins while keeping unrelated countdown timing independent.

    Returns:
        None: Different pins, dimensions and radii cannot silently become study inputs.
    """
    board = canonical_board()
    assert len(board.pins) == 90 and (board.width, board.height) == (400, 560)
    require_canonical_layout(evolve(board, countdown_seconds=board.countdown_seconds + 1))
    for changed in (evolve(board, pins=board.pins[:-1]), evolve(board, pin_r=board.pin_r + 1), evolve(board, width=401)):
        with pytest.raises(ValueError, match="reviewed game pin layout"):
            require_canonical_layout(changed)


def test_publication_preserves_authored_guides_and_includes_complete_plot_data_navigation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Prepare a real local publication tree without replacing existing findings or omitting its plotted evidence.

    Args:
        tmp_path (Path): Isolated synthetic run and destination collection.
        monkeypatch (pytest.MonkeyPatch): Select the isolated checkout without any provider calls.

    Returns:
        None: The new guide links the plot and data, all bytes survive and existing authored guidance remains exact.
    """
    monkeypatch.chdir(tmp_path)
    manual = tmp_path / "studies/reviewed"
    manual.mkdir(parents=True)
    guide = b"# Actual findings\n\nPreserve this reviewed result.\n"
    (manual / "README.md").write_bytes(guide)
    root = tmp_path / "run"
    (root / "study/data").mkdir(parents=True)
    (root / "study/outcome.png").write_bytes(b"retained plot bytes")
    (root / "study/data/result.json").write_bytes(b'{"accuracy":0.5}\n')
    (root / "result.json").write_text('{"accuracy":0.5}\n')
    config = ResearchConfig("live", 2, 4, 120, 1, None, None, 0.05, "", "https://game.example", "a" * 40, "example/research", "123-1")
    result = present(root, config)
    destination = Path(str(result["study"]))
    assert (destination / "outcome.png").read_bytes() == b"retained plot bytes"
    assert (destination / "data/result.json").read_bytes() == b'{"accuracy":0.5}\n'
    assert "[outcome.png](outcome.png)" in (destination / "README.md").read_text()
    assert "[Data](data/)" in (destination / "README.md").read_text()
    assert (manual / "README.md").read_bytes() == guide


@pytest.mark.parametrize("dry_run", [False, True])
def test_headless_collection_commits_forecasts_and_defers_all_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dry_run: bool
) -> None:
    """
    Collect two canonical drops with one mocked order, then score/render without any game credential or transport call.

    Args:
        tmp_path (Path): Exclusive public study evidence destination.
        monkeypatch (pytest.MonkeyPatch): Deterministic board, observation and order boundaries.
        dry_run (bool): Whether purchases must remain hypothetical through collection and offline rendering.

    Returns:
        None: Collection/render separation, order audit, worst-case budgeting and credential exclusion are verified.
    """
    from bouncemarket.game import automation
    from bouncemarket.game import board as geometry

    monkeypatch.setattr(geometry, "fetch_board", lambda base_url: canonical_board())
    # Retain the same explicit constant weights for online commitment and retrospective input-rounding replay.
    model_path = tmp_path / "constant-model.json"
    model_path.write_text(
        json.dumps(
            {
                "version": 3,
                "device": "cpu",
                "feature_contract": "causal-prefix-polynomial-v2",
                "features": {"kind": "position", "window": 3},
                "network": {"hidden_layers": [1], "activation": "tanh", "optimizer": "adam", "learning_rate": 0.02},
                "training_rounds": [],
                "training_motion_sha256": [],
                "motion_fingerprint_contract": "unavailable",
                "weights": {"hidden_weight": [[0.0], [0.0]], "hidden_bias": [0.0], "output_weight": [[0.0]], "output_bias": [math.log(9)]},
            }
        )
    )
    calls: list[str] = []
    monkeypatch.setattr(automation, "buy_share", lambda config, side: calls.append(side))

    def capture(
        config: PlayerConfig,
        output: Path,
        *,
        rounds: int,
        seconds: float,
        on_market: Callable[[Trajectory, int, GameState], None],
        on_round: Callable[[Trajectory], None],
        on_result: Callable[[Trajectory], None] | None,
    ) -> int:
        """
        Supply source-matched synthetic public updates in actual collector callback order.

        Args:
            config (PlayerConfig): Synthetic existing observer, never contacted.
            output (Path): Owned raw-record directory.
            rounds (int): Requested independent complete samples.
            seconds (float): Bounded synthetic duration.
            on_market (Callable[[Trajectory, int, GameState], None]): Forecast/order callback before settlement.
            on_round (Callable[[Trajectory], None]): Complete saved settlement callback.
            on_result (Callable[[Trajectory], None] | None): Optional independent bet-result callback.

        Returns:
            int: Complete independently saved examples.
        """
        assert seconds > 0 and config.base_url == "https://game.example"
        output.mkdir(parents=True)
        for index in range(rounds):
            trajectory = evolve(canonical_round(f"headless-{index}", start=181 + 20 * index), source="live")
            snapshot = evolve(
                trajectory, complete=False, outcome=None, result_added=False, incomplete_reason="Falling", arrivals=(Arrival(0.5, 3, 0, 4),)
            )
            on_market(snapshot, 3, GameState(True, True, MarketPrices(0.4, 0.6), costs=MarketPrices(0.4, 0.6)))
            save_trajectory(trajectory, output / f"round-{trajectory.round_id}.json")
            if on_result is not None:
                on_result(trajectory)
            on_round(trajectory)
        return rounds

    monkeypatch.setattr(operations, "capture_rounds", capture)
    player = PlayerConfig("https://game.example", "00000000-0000-4000-8000-000000000001")
    output = tmp_path / "study"
    report = operations.collect_market(
        player, output, rounds=2, seconds=30, model_path=model_path, max_orders=2, max_points=1, dry_run=dry_run
    )
    assert report["complete_rounds"] == 2 and calls == ([] if dry_run else ["right"])
    assert not list(output.rglob("*.png"))
    data = (output / "data/events.jsonl").read_text()
    assert player.player_id not in data
    events = [json.loads(line)["event"] for line in data.splitlines()]
    assert events[:3] == (
        ["quote_forecast", "hypothetical_order_attempt", "hypothetical_order"]
        if dry_run
        else ["quote_forecast", "order_attempt", "order_accepted"]
    )
    assert events.count("hypothetical_bet_result" if dry_run else "bet_result") == 1 and events[-1] == "automation_summary"
    assert report["unsettled_orders"] == 0
    if dry_run:
        assert report["orders_enabled"] is False and report["order_attempts"] == report["accepted_orders"] == 0
        assert isinstance(report["hypothetical"], dict) and report["hypothetical"]["simulated_shares"] == 1
    else:
        assert (report["wins"], report["losses"]) in [(0, 1), (1, 0)]
    monkeypatch.delenv("BOUNCEMARKET_PLAYER_ID", raising=False)
    monkeypatch.setattr(geometry, "fetch_board", lambda *args, **kwargs: pytest.fail("Offline rendering contacted the game"))
    monkeypatch.setattr(operations, "capture_rounds", lambda *args, **kwargs: pytest.fail("Offline rendering reconnected"))
    monkeypatch.setattr(automation, "buy_share", lambda *args, **kwargs: pytest.fail("Offline rendering placed an order"))
    rendered = operations.render_market(output)
    assert rendered["orders_accepted"] == (0 if dry_run else 1) and rendered["net_profit"] is None
    assert rendered["hypothetical"] == report["hypothetical"]
    assert list(output.glob("*.png")) and (output / "data/results.json").exists()


def test_manual_workflow_keeps_real_dependencies_and_secret_ownership() -> None:
    """
    Validate actual producers, optional routes, immutable checkouts and publication privilege.

    Returns:
        None: Source checks stay independent, spending waits for checks, and only the publisher receives write permissions.
    """
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/research.yml").read_text())
    jobs = workflow["jobs"]
    assert workflow["on"].keys() == {"workflow_dispatch"}
    assert "needs" not in jobs["quality"] and "needs" not in jobs["test"]
    assert jobs["fit"]["needs"] == "acquire"
    assert set(jobs["bet"]["needs"]) == {"resolve", "quality", "test"}
    assert set(jobs["publish"]["needs"]) == {"quality", "test", "render"}
    assert jobs["publish"]["permissions"] == {"contents": "write", "pull-requests": "write"}
    assert jobs["required"]["if"] == "${{ always() }}"
    assert workflow["concurrency"]["cancel-in-progress"] is False
    producer = yaml.safe_load((root / ".github/workflows/stage-research.yml").read_text())
    assert "environment" not in producer["jobs"]["compute"]
    assert producer["jobs"]["collection"]["environment"] == "${{ inputs.environment }}"
    publisher = yaml.safe_load((root / ".github/workflows/stage-research-publish.yml").read_text())
    action = next(step for step in publisher["jobs"]["publish"]["steps"] if step.get("id") == "pr")
    assert action["with"]["sign-commits"] is True
    assert action["with"]["delete-branch"] is False


def test_environment_setup_preserves_existing_reviewers_and_rejects_additional_refs(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Check scoped environment policy without projecting a credential or contacting GitHub.

    Args:
        monkeypatch (pytest.MonkeyPatch): Structured public-provider responses and a mutation spy.

    Returns:
        None: Matching existing protection causes no writes, while broader admission is rejected without removing it.
    """
    from scripts import setup_research

    responses: list[object] = []
    mutations: list[list[str]] = []

    def github(arguments: list[str], *, payload: bytes | None = None) -> bytes:
        """
        Supply one controlled environment metadata response.

        Args:
            arguments (list[str]): Explicit supported GitHub CLI operation.
            payload (bytes | None): Optional JSON mutation, never a real secret.

        Returns:
            bytes: Synthetic structured provider response.
        """
        if payload is not None:
            mutations.append(arguments)
            return b"{}"
        return json.dumps(responses.pop(0)).encode()

    monkeypatch.setattr(setup_research, "github", github)
    environment = {
        "name": "research",
        "deployment_branch_policy": {"protected_branches": False, "custom_branch_policies": True},
        "protection_rules": [{"type": "required_reviewers", "reviewers": [{"id": 1}]}],
    }
    responses[:] = [{"environments": [environment]}, {"branch_policies": [{"name": "main", "type": "branch"}]}]
    setup_research.configure_environment("example/research", "research", "main")
    assert not mutations
    responses[:] = [{"environments": [environment]}, {"branch_policies": [{"name": "*", "type": "branch"}]}]
    with pytest.raises(ValueError, match="additional refs"):
        setup_research.configure_environment("example/research", "research", "main")
    assert not mutations
