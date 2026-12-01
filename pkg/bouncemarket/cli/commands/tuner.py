"""
Declare a separate offline runtime-policy tuner study and bounded saved-evidence queries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bouncemarket.cli.commands.automation import configure_minimum_spending, configure_policy_filters

__all__ = ["configure"]


def _run(arguments: argparse.Namespace) -> int:
    """
    Freeze source and settings before procuring the new cold-start investor-objective study.

    Args:
        arguments (argparse.Namespace): Source or saved tapes, starting controls and bounded experiment settings.

    Returns:
        int: Zero after complete numerical evidence and study figures are retained.

    Raises:
        ValueError: If CPU ownership, clean source or source selection is invalid.
    """
    import subprocess
    from datetime import UTC, datetime
    from time import perf_counter

    import torch

    from bouncemarket.learning.devices import selected_device
    from bouncemarket.learning.tuning.records import PolicyParameters
    from bouncemarket.learning.tuning.runtime import load_tuner_settings
    from bouncemarket.studies.tuner.data import prepare_tuner_input, read_tuner_input
    from bouncemarket.studies.tuner.operations import run_tuner_study
    from bouncemarket.studies.tuner.records import TunerStudySettings
    from bouncemarket.studies.tuner.rendering import render_tuner_report

    if selected_device().type != "cpu":
        raise ValueError("The runtime policy tuner study uses explicit CPU arithmetic")
    if subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout:
        raise ValueError("Commit the new tuner study implementation before freezing its source")
    if (arguments.source_study is not None) != bool(arguments.market_events):
        raise ValueError("--source-study requires original --market-events; saved --input tapes do not use those streams")
    torch.set_num_threads(1)
    settings = TunerStudySettings(
        PolicyParameters(
            arguments.min_win_probability, arguments.min_edge, arguments.max_share_price, arguments.bet_interval, arguments.min_bet_points
        ),
        load_tuner_settings(arguments.tuner_config),
        tuple(arguments.seeds),
        arguments.shares_per_round,
        arguments.max_shares,
        arguments.max_points,
        arguments.minimum_confirmation,
        arguments.bootstrap_samples,
        arguments.min_points_per_round,
    )
    data = (
        prepare_tuner_input(arguments.source_study, tuple(arguments.market_events), max_bytes=arguments.dataset_byte_budget)
        if arguments.source_study is not None
        else read_tuner_input(arguments.input, allow_synthetic=arguments.allow_synthetic)
    )
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    report = run_tuner_study(
        data, arguments.output, settings, source_revision=revision, timestamp=lambda: datetime.now(UTC).isoformat(), timer=perf_counter
    )
    artifacts = render_tuner_report(report, arguments.output)
    print(
        json.dumps(
            {"qualified": report.qualifies, "reasons": report.reasons, "figures": len(artifacts), "orders": 0, "outcome_nn_changed": False}
        )
    )
    return 0


def _results(arguments: argparse.Namespace) -> int:
    """
    Recompute saved sequential decisions and print one bounded campaign/seed comparison.

    Args:
        arguments (argparse.Namespace): Existing study, requested phase and optional seed.

    Returns:
        int: Zero after four policy summaries and the fixed primary result.

    Raises:
        ValueError: If the requested seed was not declared.
    """
    import cattrs

    from bouncemarket.studies.tuner.operations import read_tuner_report

    report, _ = read_tuner_report(arguments.output)
    seed = arguments.seed if arguments.seed is not None else report.settings.seeds[0]
    if seed not in report.settings.seeds:
        raise ValueError("Select a seed declared in this tuner study")
    print(
        json.dumps(
            {
                "qualified": report.qualifies,
                "reasons": report.reasons,
                "primary_paired_gain": report.paired_gain,
                "descriptive_paired_interval": report.paired_interval,
                "bounded_conditional_gain_interval": report.bounded_gain_interval,
                "arms": [
                    {
                        "method": arm.method,
                        "seed": arm.seed,
                        "score": cattrs.unstructure(arm.path.score),
                        "adoptions": arm.adoptions,
                        "last_issued_parameters": cattrs.unstructure(arm.path.steps[-1].parameters),
                    }
                    for arm in report.arms
                    if arm.phase == arguments.phase and arm.seed == seed
                ],
            },
            allow_nan=False,
        )
    )
    return 0


def _status(arguments: argparse.Namespace) -> int:
    """
    Inspect absence, frozen specification or completed evidence without starting work.

    Args:
        arguments (argparse.Namespace): Selected named-study root.

    Returns:
        int: Zero after bounded structured status.
    """
    from bouncemarket.studies.tuner.operations import read_tuner_report

    if (arguments.output / "data/tuner-report.json").is_file():
        report, data = read_tuner_report(arguments.output)
        result: dict[str, object] = {
            "state": "complete",
            "development": len(data.development),
            "confirmation": len(data.confirmation),
            "qualified": report.qualifies,
            "source_kind": data.source_kind,
        }
    else:
        result = {"state": "specification-frozen" if (arguments.output / "data/specification.json").is_file() else "absent"}
    print(json.dumps(result))
    return 0


def _render(arguments: argparse.Namespace) -> int:
    """
    Copy only allowlisted numerical evidence and redraw without outcome forecasting or fitting.

    Args:
        arguments (argparse.Namespace): Existing study and unused replay destination.

    Returns:
        int: Zero after figures and source receipts are retained.
    """
    from bouncemarket.studies.tuner.rendering import replay_tuner_report

    print(json.dumps({"artifacts": replay_tuner_report(arguments.output, arguments.destination), "outcome_forecasts": 0, "fits": 0}))
    return 0


def _settings(arguments: argparse.Namespace) -> int:
    """
    Export authoritative grouped tuner defaults for optional runtime customization.

    Args:
        arguments (argparse.Namespace): Parsed settings leaf without external sources.

    Returns:
        int: Zero after strict JSON settings output.
    """
    import cattrs

    from bouncemarket.learning.tuning.records import TunerSettings

    print(json.dumps(cattrs.unstructure(TunerSettings()), indent=2, allow_nan=False))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register the new study without eagerly importing scientific runtimes.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning root registry.

    Returns:
        None: Adds run, status, results, render and settings leaves.
    """
    command = commands.add_parser("tuner-study", help="study runtime-initialized NN controls with a bankroll-growth investor objective")
    command.add_argument("--output", type=Path, default=Path("studies/runtime-tuner"))
    leaves = command.add_subparsers(dest="tuner_action", required=True)
    run = leaves.add_parser("run", help="compare cold-start NN tuning, fixed controls, grid tuning and cash")
    sources = run.add_mutually_exclusive_group(required=True)
    sources.add_argument("--source-study", type=Path, help="owned opportunity study with original complete real motion and model")
    sources.add_argument("--input", type=Path, help="saved public tuner-input.json; no original streams or outcome inference")
    run.add_argument("--market-events", type=Path, nargs="+", help="original receipt-clock streams bound by --source-study")
    run.add_argument("--tuner-config", type=Path)
    run.add_argument("--seeds", type=int, nargs="+", default=(7, 17, 29))
    run.add_argument("--shares-per-round", type=int, default=1)
    configure_minimum_spending(run)
    run.add_argument("--max-shares", type=int, default=512)
    run.add_argument("--max-points", type=float, default=512.0)
    run.add_argument("--minimum-confirmation", type=int, default=20)
    run.add_argument("--bootstrap-samples", type=int, default=2000)
    run.add_argument("--allow-synthetic", action="store_true", help="explicitly admit a separate synthetic input control")
    configure_policy_filters(run)
    run.set_defaults(handler=_run)
    leaves.add_parser("status", help="inspect saved state without starting work").set_defaults(handler=_status)
    results = leaves.add_parser("results", help="recompute bounded saved investor metrics without fitting")
    results.add_argument("--phase", choices=("development", "confirmation"), default="confirmation")
    results.add_argument("--seed", type=int)
    results.set_defaults(handler=_results)
    render = leaves.add_parser("render", help="redraw saved measurements without refitting")
    render.add_argument("--destination", type=Path, required=True)
    render.set_defaults(handler=_render)
    leaves.add_parser("settings", help="print grouped runtime tuner defaults as strict JSON").set_defaults(handler=_settings)
