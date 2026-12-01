"""
Declare local replay of saved studies with flat white-background output.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

__all__ = ["configure"]


def _index(arguments: argparse.Namespace) -> int:
    """
    Refresh only generated per-study navigation from the existing artifact inventory.

    Args:
        arguments (argparse.Namespace): Existing study root.

    Returns:
        int: Zero after preserving manual guides and refreshing owned indexes.
    """
    from bouncemarket.visualization.catalog import refresh_default_context
    from bouncemarket.visualization.organization import refresh_study_indexes

    count = refresh_study_indexes(arguments.input, preserve_manual=True)
    context = refresh_default_context(arguments.input, include_manual=arguments.refresh_default_context)
    print(json.dumps({"study_indexes": count, "default_context": context}))
    return 0


def _organize(arguments: argparse.Namespace) -> int:
    """
    Move receipt-owned results into named study folders without rerunning calculations.

    Args:
        arguments (argparse.Namespace): Study root and original collection cohorts.

    Returns:
        int: Zero after ownership-checked restructuring.

    Raises:
        ValueError: If dataset inputs conflict with the selected consolidation or organization mode.
    """
    from bouncemarket.visualization.organization import consolidate_studies, organize_studies

    if arguments.retire_legacy_physics:
        from bouncemarket.visualization.retirement import retire_legacy_physics

        if arguments.dataset:
            raise ValueError("Diagnostic retirement uses existing receipts without campaign datasets")
        print(json.dumps(retire_legacy_physics(arguments.input)))
        return 0
    if arguments.consolidate:
        if arguments.dataset:
            raise ValueError("Consolidation reuses organized evidence without campaign datasets")
        consolidated = consolidate_studies(arguments.input)
        print(json.dumps({"output": str(arguments.input), "moved_files": len(consolidated)}))
        return 0
    if not arguments.dataset:
        raise ValueError("Flat campaign organization requires its original --dataset inputs")
    organize_studies(arguments.input, tuple(arguments.dataset))
    print(json.dumps({"output": str(arguments.input), "layout": "named studies with nested data"}))
    return 0


def _render(arguments: argparse.Namespace) -> int:
    """
    Render saved values without acquisition, training or player actions.

    Args:
        arguments (argparse.Namespace): Original campaign, explicit datasets and flat destination.

    Returns:
        int: Zero after every supported saved study family is rendered and published.

    Raises:
        ValueError: If replay modes, original datasets or the explicit staged output are inconsistent.
    """
    import torch

    from bouncemarket.studies.live.staged_rendering import render_staged_report
    from bouncemarket.visualization.saved import render_motion_studies, render_saved_studies
    from bouncemarket.visualization.uncertainty_replay import render_uncertainty_studies

    torch.set_num_threads(1)
    cache = Path.cwd() / ".cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="study-layout-", dir=cache) as temporary:
        rendered = Path(temporary) / "studies"
        if arguments.summaries_only:
            from bouncemarket.visualization.summaries import render_study_summaries

            if arguments.dataset or arguments.staged_report or arguments.brier_report:
                raise ValueError("Summary plots use only their retained reports")
            report = render_study_summaries(arguments.input, rendered)
        elif arguments.staged_report is not None:
            if arguments.output == Path("studies"):
                raise ValueError("Staged replay requires an explicit named study directory through --output")
            if arguments.dataset or arguments.brier_report or arguments.motion_only or arguments.uncertainty_only:
                raise ValueError("A staged replay uses its retained forecasts directly; do not combine it with model datasets")
            report = render_staged_report(arguments.staged_report, rendered)
        else:
            if not arguments.dataset:
                raise ValueError("A saved campaign replay requires its original datasets")
            if arguments.uncertainty_only:
                if arguments.brier_report:
                    raise ValueError("Organized uncertainty replay discovers receipt-owned reports; do not combine extra Brier reports")
                report = render_uncertainty_studies(
                    arguments.input,
                    tuple(arguments.dataset),
                    rendered,
                    max_bytes=arguments.dataset_byte_budget,
                    corner_model=arguments.corner_model,
                )
            elif arguments.motion_only:
                if arguments.brier_report:
                    raise ValueError("Motion-only rendering uses stored motion and calibrations; do not combine Brier reports")
                report = render_motion_studies(arguments.input, tuple(arguments.dataset), rendered, max_bytes=arguments.dataset_byte_budget)
            else:
                report = render_saved_studies(
                    arguments.input, tuple(arguments.dataset), rendered, brier_reports=tuple(arguments.brier_report or ())
                )
        arguments.output.mkdir(parents=True, exist_ok=True)
        shutil.copytree(rendered, arguments.output, dirs_exist_ok=True)
    print(
        json.dumps(
            {
                "artifacts": len(report["artifacts"]) if isinstance(report["artifacts"], dict) else 0,
                "output": str(arguments.output),
                "background": "white",
            }
        )
    )
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register a lightweight saved-study renderer.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds the flat study rendering command.
    """
    command = commands.add_parser("render-studies", help="repaint saved measurements into named white-background studies with nested data")
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="saved fixed-method campaign")
    source.add_argument("--staged-report", type=Path, help="saved staged progress report; no acquisition, inference or training")
    command.add_argument("--dataset", type=Path, action="append")
    command.add_argument("--brier-report", type=Path, action="append")
    command.add_argument(
        "--corner-model", type=Path, help="original fixed model required by organized uncertainty replay of corner reports"
    )
    mode = command.add_mutually_exclusive_group()
    mode.add_argument("--summaries-only", action="store_true", help="plot retained physical fits and neural timings without recomputation")
    mode.add_argument(
        "--motion-only",
        action="store_true",
        help="refresh only saved per-round linear-motion views with their original calibrations",
    )
    mode.add_argument(
        "--uncertainty-only",
        action="store_true",
        help="refresh organized saved model, corner, live, Brier, distribution and motion figures with separately labeled uncertainty",
    )
    command.add_argument("--output", type=Path, default=Path("studies"))
    command.set_defaults(handler=_render)
    organize = commands.add_parser("organize-studies", help="restructure owned plots under named studies with nested data")
    organize.add_argument("--input", type=Path, default=Path("studies"))
    organize.add_argument("--dataset", type=Path, action="append")
    organization = organize.add_mutually_exclusive_group()
    organization.add_argument("--consolidate", action="store_true", help="merge organized feature variants and campaign metadata")
    organization.add_argument(
        "--retire-legacy-physics", action="store_true", help="retire unsupported old physics studies with exact recovery copies"
    )
    organize.set_defaults(handler=_organize)
    index = commands.add_parser("index-studies", help="refresh owned study README navigation without recalculation")
    index.add_argument("--input", type=Path, default=Path("studies"))
    index.add_argument(
        "--refresh-default-context", action="store_true", help="add a managed current-default notice to existing manual guides"
    )
    index.set_defaults(handler=_index)
