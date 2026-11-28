"""
Resolve, collect, fit, render and prepare bounded manual research runs for reviewed PR publication.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import shutil
import subprocess
from pathlib import Path

import cattrs
import httpx
from attrs import frozen
from bouncemarket import env
from bouncemarket.game.layout import require_canonical_layout
from bouncemarket.game.models import PlayerConfig
from bouncemarket.studies.refresh import RefreshConfig

_LOGGER = logging.getLogger(__name__)
_MODES = {"refresh", "live", "train", "bet"}


@frozen
class ResearchConfig:
    """
    Freeze manual authorization and immutable source before any game access.

    Attributes:
        mode (str): Explicit refresh, live, train or bet operation.
        rounds (int): Requested later independent live examples.
        development_rounds (int): Refresh development cohort count.
        seconds (float): Per-collection connection budget.
        epochs (int): Fixed model-fitting budget.
        max_orders (int | None): Explicit per-dispatch order limit; required only for bet.
        max_points (float | None): Explicit worst-case points; required only for bet.
        minimum_edge (float): Required quoted model edge for a one-share attempt.
        history_reference (str): Repository-owned retained historical trajectory.
        base_url (str): Explicit configured public game origin.
        source_revision (str): Immutable triggering source commit.
        repository (str): Authoritative GitHub repository, without credentials.
        run_id (str): Unique workflow run and original attempt identifier.
    """

    mode: str
    rounds: int
    development_rounds: int
    seconds: float
    epochs: int
    max_orders: int | None
    max_points: float | None
    minimum_edge: float
    history_reference: str
    base_url: str
    source_revision: str
    repository: str
    run_id: str

    def __attrs_post_init__(self) -> None:
        """
        Reject missing spend authorization and unsafe workload/source inputs before collection.

        Returns:
            None: Confirms explicit bounded operation and source identity.

        Raises:
            ValueError: If inputs are outside the supported manual operation domain.
        """
        if (
            self.mode not in _MODES
            or not 1 <= self.rounds <= 100
            or not 4 <= self.development_rounds <= 100
            or not math.isfinite(self.seconds)
            or not 1 <= self.seconds <= 3600
            or not 1 <= self.epochs <= 1000
            or not math.isfinite(self.minimum_edge)
            or not 0 < self.minimum_edge < 1
            or not re.fullmatch(r"[0-9a-f]{40}", self.source_revision)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", self.repository)
            or not re.fullmatch(r"[0-9]+-[0-9]+", self.run_id)
        ):
            raise ValueError("Use a supported manual mode, bounded workload and immutable workflow source")
        if self.mode == "bet" and (
            self.max_orders is None
            or self.max_points is None
            or not 1 <= self.max_orders <= 100
            or not math.isfinite(self.max_points)
            or not 1 <= self.max_points <= 100
        ):
            raise ValueError("Every betting dispatch must explicitly supply max_orders and max_points")
        if self.mode != "bet" and (self.max_orders is not None or self.max_points is not None):
            raise ValueError("Order limits belong only to an explicit betting dispatch")
        connections = (self.rounds + 4) // 5 if self.mode == "train" else 1
        if self.seconds * connections > 6000:
            raise ValueError(
                "Keep the total collection connection budget within 100 minutes, leaving room for setup and staged CPU fitting"
            )


def _write(path: Path, value: object) -> None:
    """
    Exclusively retain a strict structured stage artifact.

    Args:
        path (Path): New owned destination.
        value (object): Non-sensitive JSON-compatible value or attrs record.

    Returns:
        None: Writes complete deterministic JSON without replacing earlier evidence.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(cattrs.unstructure(value), stream, indent=2, allow_nan=False)
        stream.write("\n")


def resolve(root: Path) -> ResearchConfig:
    """
    Admit a manual default-branch operation and freeze its configured budgets before secrets enter collection jobs.

    Args:
        root (Path): New per-run state directory.

    Returns:
        ResearchConfig: Validated immutable settings retained for all downstream stages.

    Raises:
        ValueError: If event/ref ownership, public visibility or explicit betting authorization is missing.
    """
    event = json.loads(Path(env.get("GITHUB_EVENT_PATH", "")).read_bytes())
    repository = event["repository"]
    if (
        env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or repository.get("private") is not False
        or repository.get("full_name") != env.get("GITHUB_REPOSITORY")
        or env.get("GITHUB_REF") != "refs/heads/" + str(repository.get("default_branch"))
        or root.exists()
    ):
        raise ValueError("Research dispatch requires the public repository's reviewed default branch and new run state")
    inputs = event.get("inputs", {})
    mode = str(inputs.get("mode", "refresh"))
    orders = str(inputs.get("max_orders", "")).strip()
    points = str(inputs.get("max_points", "")).strip()
    config = ResearchConfig(
        mode,
        int(inputs.get("rounds", 10)),
        int(inputs.get("development_rounds", 20)),
        float(inputs.get("seconds", 1200)),
        int(inputs.get("epochs", 200)),
        int(orders) if orders else None,
        float(points) if points else None,
        float(inputs.get("minimum_edge", 0.05)),
        str(inputs.get("history_reference", "")),
        env.get("BOUNCEMARKET_BASE_URL", ""),
        env.get("GITHUB_SHA", ""),
        env.get("GITHUB_REPOSITORY", ""),
        env.get("GITHUB_RUN_ID", "") + "-" + env.get("GITHUB_RUN_ATTEMPT", ""),
    )
    if config.mode == "bet" and env.get("GITHUB_RUN_ATTEMPT") != "1":
        raise ValueError(
            "A betting collection cannot be rerun within one dispatch; inspect existing orders and dispatch new explicit limits"
        )
    _write(root / "settings.json", config)
    _LOGGER.info("Admitted %s run %s for source %s", config.mode, config.run_id, config.source_revision[:12])
    return config


def read_config(root: Path) -> ResearchConfig:
    """
    Reload frozen settings while enforcing their original triggering repository and source.

    Args:
        root (Path): Downloaded same-run state directory.

    Returns:
        ResearchConfig: Validated immutable original authorization.

    Raises:
        ValueError: If source or repository differs from the current workflow.
    """
    config = cattrs.structure(json.loads((root / "settings.json").read_bytes()), ResearchConfig)
    if config.source_revision != env.get("GITHUB_SHA") or config.repository != env.get("GITHUB_REPOSITORY"):
        raise ValueError("Research artifact is not bound to this workflow's immutable repository and source")
    return config


def manifest(root: Path, phase: str, config: ResearchConfig) -> dict[str, object]:
    """
    Bind each stage's exact regular files and reject credential-bearing public artifacts.

    Args:
        root (Path): Owned stage output.
        phase (str): Explicit producer responsibility.
        config (ResearchConfig): Frozen source and authorization.

    Returns:
        dict[str, object]: Exact artifact hashes and producer source/run binding.

    Raises:
        ValueError: If an artifact redirects outside ownership or contains a credential-bearing field.
    """
    files: dict[str, str] = {}
    forbidden = re.compile(rb'"(?:player_id|playerId|salt|authorization|password|private_key|access_token)"\s*:')
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Research artifacts must not cross symlink boundaries")
        if not path.is_file() or path.relative_to(root).parts[0] == "receipts":
            continue
        data = path.read_bytes()
        if path.suffix in {".json", ".jsonl"} and forbidden.search(data):
            raise ValueError("Research publication contains a credential-bearing field")
        files[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
    result: dict[str, object] = {"phase": phase, "source_revision": config.source_revision, "run_id": config.run_id, "files": files}
    _write(root / "receipts" / (phase + "-" + env.get("GITHUB_RUN_ATTEMPT", "1") + ".json"), result)
    return result


def _settings(root: Path, config: ResearchConfig) -> RefreshConfig:
    """
    Bind a retained selected replay and stage-owned refresh paths.

    Args:
        root (Path): Owned pipeline state.
        config (ResearchConfig): Frozen public inputs.

    Returns:
        RefreshConfig: Existing or new campaign with the exact selected historical identity.

    Raises:
        ValueError: If history selection leaves the retained study boundary or is not historical evidence.
    """
    from bouncemarket.trajectories.serialization import load_trajectory

    reference = Path(config.history_reference)
    if not reference.resolve().is_relative_to((Path.cwd() / "studies").resolve()):
        raise ValueError("Select a retained historical reference beneath studies/")
    history = load_trajectory(reference)
    require_canonical_layout(history.board)
    if history.source != "historical" or not history.round_id.startswith("replay-"):
        raise ValueError("Refresh requires an explicitly selected retained historical replay")
    campaign = root / "campaign"
    return RefreshConfig(
        campaign,
        (history.round_id.removeprefix("replay-"),),
        config.development_rounds,
        config.rounds,
        config.seconds,
        7,
        config.epochs,
        30,
        existing_campaign=campaign.exists(),
    )


def verify_input(root: Path, phase: str, config: ResearchConfig) -> None:
    """
    Verify the exact immutable producer inventory before a consuming stage runs.

    Args:
        root (Path): Downloaded same-run output.
        phase (str): Required producer responsibility.
        config (ResearchConfig): Expected source and original authorization.

    Returns:
        None: Confirms exact regular-file inventory and producer digests.

    Raises:
        ValueError: If producer evidence is missing, redirected, altered or bound to another source/run.
    """
    receipts = sorted((root / "receipts").glob(phase + "-*.json"), key=lambda path: int(path.stem.rsplit("-", 1)[1]))
    if not receipts:
        raise ValueError("Required research producer receipt is absent")
    receipt = json.loads(receipts[-1].read_bytes())
    expected = receipt.get("files")
    if (
        receipt.get("source_revision") != config.source_revision
        or receipt.get("run_id") != config.run_id
        or receipt.get("phase") != phase
        or not isinstance(expected, dict)
    ):
        raise ValueError("Research producer identity or inventory differs from the accepted source")
    actual: set[str] = set()
    for path in root.rglob("*"):
        # Directory links can be followed by a later copy even when recursive file enumeration ignores them.
        if path.is_symlink():
            raise ValueError("Research producer inventory must not contain file or directory symlinks")
        if path.is_file() and path.relative_to(root).parts[0] != "receipts":
            actual.add(path.relative_to(root).as_posix())
    if actual != set(expected):
        raise ValueError("Research producer file inventory changed after publication")
    for name, checksum in expected.items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root.resolve())
            or path.is_symlink()
            or hashlib.sha256(path.read_bytes()).hexdigest() != checksum
        ):
            raise ValueError("Research producer bytes differ from their immutable receipt")


def _player(config: ResearchConfig) -> PlayerConfig:
    """
    Resolve the already selected CI observer secret in memory at the collection boundary.

    Args:
        config (ResearchConfig): Configured public game origin.

    Returns:
        PlayerConfig: Existing observer with no credential persistence or output.
    """
    return PlayerConfig(config.base_url, env.get("BOUNCEMARKET_PLAYER_ID", ""))


def collect(root: Path, config: ResearchConfig) -> dict[str, object]:
    """
    Execute one authorized collection boundary without generating figures.

    Args:
        root (Path): Owned same-run artifact state.
        config (ResearchConfig): Frozen operation, source and explicit spend limits.

    Returns:
        dict[str, object]: Actual collection outcome and target completeness.

    Raises:
        ValueError: If betting is retried, source cohorts are incomplete or a required collection target is not attained.
    """
    from bouncemarket.studies.live.operations import collect_market
    from bouncemarket.studies.live.staged import run_staged_study
    from bouncemarket.studies.refresh import collect_refresh

    if config.mode == "bet" and env.get("GITHUB_RUN_ATTEMPT") != "1":
        raise ValueError("Betting collection is not retryable within a dispatch; existing attempts retain their original budget")
    if config.mode == "refresh":
        count = collect_refresh(_player(config), _settings(root, config))
        report: dict[str, object] = {"complete_rounds": count, "target_rounds": config.rounds}
    elif config.mode == "train":
        from bouncemarket.game.board import fetch_board
        from bouncemarket.trajectories.serialization import load_trajectory

        require_canonical_layout(fetch_board(config.base_url))
        baseline = Path("pkg/bouncemarket/assets/default-model.json")
        metadata = json.loads(baseline.read_bytes())
        selected = set(metadata["training_rounds"]) | set(metadata["test_rounds"])
        base = root / "base"
        base.mkdir()
        for path in sorted(Path("studies").rglob("round-*.json")):
            payload = json.loads(path.read_bytes())
            if payload.get("round_id") in selected:
                target = base / ("round-" + payload["round_id"] + ".json")
                if not target.exists():
                    require_canonical_layout(load_trajectory(path).board)
                    shutil.copyfile(path, target)
        if {load_trajectory(path).round_id for path in base.glob("round-*.json")} != selected:
            raise ValueError("Staged training requires every original baseline training and validation example")
        report = run_staged_study(
            _player(config),
            (base,),
            baseline,
            root / "study",
            root / "default-model.json",
            target=config.rounds,
            stage_size=min(5, config.rounds),
            seconds_per_stage=config.seconds,
            epochs=config.epochs,
            render=False,
        )
        count = int(str(report["complete_drops"]))
    else:
        report = collect_market(
            _player(config),
            root / "study",
            rounds=config.rounds,
            seconds=config.seconds,
            max_orders=config.max_orders,
            max_points=config.max_points,
            minimum_edge=config.minimum_edge,
        )
        count = int(str(report["complete_rounds"]))
    if count != config.rounds:
        raise ValueError("Collection target was not attained; retained partial evidence is not a completed research publication")
    return report


def render(root: Path, config: ResearchConfig) -> dict[str, object]:
    """
    Render immutable saved observations and fitted artifacts without game credentials or order calls.

    Args:
        root (Path): Complete same-run collection and fit outputs.
        config (ResearchConfig): Original operation and source binding.

    Returns:
        dict[str, object]: Measured result summary and all publication-ready plots/data.
    """
    from bouncemarket.studies.live.operations import render_market
    from bouncemarket.studies.live.staged_rendering import render_staged_report
    from bouncemarket.studies.refresh import finish_refresh
    from bouncemarket.visualization.saved import publish_flat_studies

    if config.mode == "refresh":
        report = finish_refresh(_settings(root, config))
        flat = root / "flat"
        publish_flat_studies(root / "campaign", flat)
        study = root / "study"
        study.mkdir()
        (study / "data").mkdir()
        for path in flat.iterdir():
            shutil.move(path, (study if path.suffix in {".png", ".gif"} else study / "data") / path.name)
        flat.rmdir()
        shutil.copytree(root / "campaign", study / "data/campaign", ignore=shutil.ignore_patterns("*.png", "*.gif"))
    elif config.mode == "train":
        replayed = root / "replayed"
        report = render_staged_report(root / "study/data/progress.json", replayed)
        shutil.copytree(replayed, root / "study", dirs_exist_ok=True)
    else:
        report = render_market(root / "study")
    _write(root / "result.json", report)
    return report


def present(root: Path, config: ResearchConfig) -> dict[str, object]:
    """
    Prepare an allowlisted new study and factual PR body from the accepted immutable run.

    Args:
        root (Path): Rendered same-run state.
        config (ResearchConfig): Explicit original operation and source provenance.

    Returns:
        dict[str, object]: Publication branch, retained study path and PR body path; no remote writes occur here.

    """
    from bouncemarket.trajectories.serialization import load_trajectory
    from bouncemarket.visualization.organization import refresh_study_indexes

    for path in (root / "study").rglob("round-*.json"):
        require_canonical_layout(load_trajectory(path).board)
    name = "ci-" + config.mode + "-" + config.run_id
    destination = Path("studies") / name
    shutil.copytree(root / "study", destination)
    if config.mode == "train":
        from bouncemarket.learning.artifacts import load_model

        load_model(root / "default-model.json")
        shutil.copyfile(root / "default-model.json", "pkg/bouncemarket/assets/default-model.json")
    refresh_study_indexes(Path("studies"))
    branch = "automation/research-" + config.run_id
    base = f"https://github.com/{config.repository}/blob/{branch}/{destination.as_posix()}"
    run = f"https://github.com/{config.repository}/actions/runs/{config.run_id.split('-')[0]}"
    graph = "flowchart LR\n  S[Immutable source] --> C[Collection]\n  C --> R[Scoring and rendering]\n  R --> P[Reviewed results PR]\n"
    if config.mode == "refresh":
        graph = (
            "flowchart LR\n  S[Immutable source] --> D[Development collection]\n  D --> F[Frozen fitting]\n"
            "  F --> C[Later live collection]\n  C --> R[Scoring and rendering]\n  R --> P[Reviewed results PR]\n"
        )
    _write(
        destination / "data/work-graph.json",
        {
            "kind": "research-pipeline",
            "mode": config.mode,
            "source_revision": config.source_revision,
            "run_url": run,
            "input": "reviewed research workflow stage dependencies",
            "mermaid": graph,
        },
    )
    (destination / "data/work-graph.md").write_text("```mermaid\n" + graph + "```\n")
    result = json.loads((root / "result.json").read_bytes())
    body = (
        f"**What:** Retain the manually requested `{config.mode}` study, all observations and rendered results.\n\n"
        f"**Why:** Make this bounded run reviewable and replayable.\n\n"
        f"**How:** [Workflow run]({run}) used immutable source [{config.source_revision[:12]}]"
        f"(https://github.com/{config.repository}/commit/{config.source_revision}). "
        "Collection and fitting precede separate offline scoring/rendering.\n\n"
        f"**Validation:** Source quality/tests and artifact/board checks are required before publication. "
        f"[Complete plots and retained data]({base}/README.md). "
        "Raw execution prices are unavailable; quote values are not net-profit evidence.\n\n"
        "```mermaid\n" + graph + "```\n\n"
        "```mermaid\nflowchart LR\n  A[Generated observations and figures] --> B[Source implementation unchanged]\n```\n\n"
        "The changed-code intent view is empty: publication is restricted to study artifacts and an optional portable model export.\n\n"
        "<details><summary>Measured result</summary>\n\n```json\n"
        + json.dumps(
            {
                key: value
                for key, value in result.items()
                if key
                in {
                    "complete_rounds",
                    "unseen_rounds",
                    "accuracy",
                    "brier_score",
                    "order_attempts",
                    "orders_accepted",
                    "orders_failed_or_unknown",
                    "later_live_test_rounds",
                    "target_reached",
                }
            },
            indent=2,
        )
        + "\n```\n\n</details>\n"
    )
    (root / "pr-body.md").write_text(body)
    values: dict[str, object] = {"branch": branch, "study": destination.as_posix(), "body": str(root / "pr-body.md")}
    _write(root / "publication.json", values)
    return values


def main() -> int:
    """
    Execute one bounded CI responsibility with machine-readable output and non-sensitive audit logs.

    Returns:
        int: Zero after the phase succeeds, otherwise two with retained evidence and a bounded diagnostic.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("resolve", "acquire", "fit", "collect", "render", "present"))
    parser.add_argument("--root", type=Path, default=Path("build/research"))
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    _LOGGER.info("Starting research phase %s", arguments.phase)
    try:
        import torch
        from bouncemarket.cli.lifecycle import cancellation_scope
        from bouncemarket.studies.refresh import acquire_refresh, fit_refresh

        torch.set_num_threads(1)
        with cancellation_scope():
            config = resolve(arguments.root) if arguments.phase == "resolve" else read_config(arguments.root)
            producers = {
                "acquire": "resolve",
                "fit": "acquire",
                "collect": "fit" if config.mode == "refresh" else "resolve",
                "render": "collect",
                "present": "render",
            }
            if arguments.phase in producers:
                verify_input(arguments.root, producers[arguments.phase], config)
            if arguments.phase == "acquire":
                acquire_refresh(_player(config), _settings(arguments.root, config))
            elif arguments.phase == "fit":
                fit_refresh(_settings(arguments.root, config))
            elif arguments.phase == "collect":
                collect(arguments.root, config)
            elif arguments.phase == "render":
                render(arguments.root, config)
            elif arguments.phase == "present":
                present(arguments.root, config)
            report = manifest(arguments.root, arguments.phase, config)
        print(json.dumps({"phase": arguments.phase, "files": len(report["files"]) if isinstance(report["files"], dict) else 0}))
        _LOGGER.info("Completed research phase %s", arguments.phase)
        return 0
    except KeyboardInterrupt:
        _LOGGER.info("Cancelled research phase %s", arguments.phase)
        return 130
    except httpx.HTTPError:
        _LOGGER.error("Public game request failed; no order was retried")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        _LOGGER.error("Research phase failed: %s", str(error) if isinstance(error, ValueError) else type(error).__name__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
