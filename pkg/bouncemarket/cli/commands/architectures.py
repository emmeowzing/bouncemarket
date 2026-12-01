"""
Expose offline architecture fits, saved-result lookup and rendering beneath one lightweight command group.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from bouncemarket.cli.commands import weights

if TYPE_CHECKING:
    from bouncemarket.trajectories.records import Trajectory

__all__ = ["configure"]


def _shapes(arguments: argparse.Namespace) -> int:
    """
    Query requested shapes and parameter counts without fitting or importing tensor runtimes.

    Args:
        arguments (argparse.Namespace): Selected architecture family.

    Returns:
        int: Zero after deterministic architecture declarations are emitted.
    """
    import cattrs

    from bouncemarket.studies.architectures import architectures, parameter_count

    logging.info("Reading predeclared classifier architecture controls")
    print(
        json.dumps(
            [
                {**cattrs.unstructure(method), "parameters": parameter_count(method.hidden_layers)}
                for method in architectures(arguments.family)
            ]
        )
    )
    return 0


def _run(arguments: argparse.Namespace) -> int:
    """
    Resolve one fixed reference-model partition and execute the declared offline comparison.

    Args:
        arguments (argparse.Namespace): Retained datasets, reference model, new output and fitting budget.

    Returns:
        int: Zero after completed saved-data fits, scores and plots.

    Raises:
        ValueError: If the checkout is dirty or retained inputs disagree with the frozen reference partition.
    """
    import subprocess
    from datetime import UTC, datetime
    from importlib.resources import files
    from time import perf_counter

    import torch

    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.datasets import combine_datasets, split_rounds
    from bouncemarket.learning.devices import selected_device
    from bouncemarket.learning.fingerprints import dataset_fingerprint
    from bouncemarket.studies.architectures import render_report, run_study

    if subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout:
        raise ValueError("Commit reviewed experiment source before running the architecture study")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    rounds = combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget)
    testing: tuple[Trajectory, ...] = ()
    device = "cpu"
    if arguments.family == "board-resolution":
        if arguments.reference_model is not None:
            raise ValueError("Board-resolution uses its own predeclared whole-drop split; omit --reference-model")
        development, testing = split_rounds(rounds, 7)
        training, validation = split_rounds(development, 19)
        device = selected_device().type
    else:
        load_model(arguments.reference_model, device="cpu")
        payload = json.loads(
            arguments.reference_model.read_bytes()
            if arguments.reference_model is not None
            else files("bouncemarket").joinpath("assets/default-model.json").read_bytes()
        )
        training_ids = tuple(payload["training_rounds"])
        validation_ids = payload.get("test_rounds")
        records = {item.round_id: item for item in rounds}
        if (
            not isinstance(validation_ids, list)
            or not validation_ids
            or any(type(item) is not str for item in validation_ids)
            or not set((*training_ids, *validation_ids)) <= records.keys()
        ):
            raise ValueError("Supply every original fitting and fixed validation drop from the reference model")
        training = tuple(records[key] for key in training_ids)
        validation = tuple(records[key] for key in validation_ids)
        if payload.get("input_sha256") != dataset_fingerprint((*training, *validation)):
            raise ValueError("Retained architecture-study motion differs from the frozen reference cohort")
    torch.set_num_threads(1)
    report = run_study(
        training,
        validation,
        arguments.output,
        family=arguments.family,
        seeds=tuple(arguments.seeds),
        epochs=arguments.epochs,
        source_revision=revision,
        recorded_at=datetime.now(UTC).isoformat(),
        clock=perf_counter,
        testing=testing,
        device=device,
    )
    render_report(report, arguments.output)
    print(
        json.dumps(
            {
                "fits": len(report.runs),
                "training_drops": len(training),
                "validation_drops": len(validation),
                "test_drops": len(testing),
                "training_device": device,
                "source_revision": revision,
                "default_promoted": False,
                "orders": 0,
            }
        )
    )
    return 0


def _results(arguments: argparse.Namespace) -> int:
    """
    Query bounded saved method/seed results without refitting or recomputing forecasts.

    Args:
        arguments (argparse.Namespace): Existing study, method prefix and maximum matching runs.

    Returns:
        int: Zero after structured retained results are emitted.

    Raises:
        ValueError: If the row limit is outside the supported domain.
    """
    import cattrs

    from bouncemarket.studies.architectures import read_report, scores

    if not 1 <= arguments.limit <= 100:
        raise ValueError("Select one through 100 saved runs")
    report = read_report(arguments.output / "data/architecture-report.json")
    selected = tuple(run for run in report.runs if run.method.startswith(arguments.method_prefix))
    metrics = tuple(
        score
        for score in scores(report, partition=arguments.partition)
        if score.method.startswith(arguments.method_prefix) and (arguments.depth is None or abs(score.depth - arguments.depth) < 1e-9)
    )
    logging.info("Read %d/%d matching saved architecture runs", min(len(selected), arguments.limit), len(selected))
    print(
        json.dumps(
            {
                "scope": report.scope,
                "training_drops": len(report.training_ids),
                "validation_drops": len(report.validation_ids),
                "test_drops": len(report.test_ids),
                "partition": arguments.partition,
                "matching_runs": len(selected),
                "runs": cattrs.unstructure(selected[: arguments.limit]),
                "scores": cattrs.unstructure(metrics),
            },
            allow_nan=False,
        )
    )
    return 0


def _render(arguments: argparse.Namespace) -> int:
    """
    Render retained forecasts at a new destination without fitting, acquisition or inference.

    Args:
        arguments (argparse.Namespace): Existing study and exclusive rendering destination.

    Returns:
        int: Zero after figures and source/palette receipts are written.
    """
    from bouncemarket.studies.architectures import read_report, render_report

    report = read_report(arguments.output / "data/architecture-report.json")
    print(json.dumps({"artifacts": render_report(report, arguments.destination, model_source=arguments.output), "refitted": False}))
    return 0


def _parameters(arguments: argparse.Namespace) -> int:
    """
    Query a bounded exact parameter page from a digest-bound retained study model.

    Args:
        arguments (argparse.Namespace): Saved study, exact method/seed, tensor name and bounded flat offset/limit.

    Returns:
        int: Zero after structured tensor-role, shape and value metadata, without fitting or source refresh.

    Raises:
        ValueError: If the model selection, digest, tensor or page bounds are invalid.
    """
    import hashlib

    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.studies.architectures import read_report

    if not 1 <= arguments.limit <= 1000 or arguments.offset < 0:
        raise ValueError("Use a parameter limit of 1-1000 and a nonnegative offset")
    report = read_report(arguments.output / "data/architecture-report.json")
    selected = tuple(run for run in report.runs if run.method == arguments.method and run.seed == arguments.seed)
    if len(selected) != 1:
        raise ValueError("Select an exact retained method and initialization seed")
    path = arguments.output / selected[0].model
    if hashlib.sha256(path.read_bytes()).hexdigest() != selected[0].sha256:
        raise ValueError("Retained parameter model SHA-256 mismatch")
    model, _ = load_model(path, device="cpu")
    tensors = model.state_dict()
    if arguments.tensor not in tensors:
        raise ValueError("Select an existing portable tensor name")
    tensor = tensors[arguments.tensor]
    role = (
        (
            "normalized Gaussian centers (input coordinate, field)"
            if arguments.tensor == "hidden_weight"
            else "Gaussian log radii (field)"
            if arguments.tensor == "hidden_bias"
            else "affine weights or biases"
        )
        if model.network.input_basis == "local-rbf"
        else "affine weights or biases"
    )
    logging.info("Read %s parameter page; no fitting or acquisition", arguments.tensor)
    print(
        json.dumps(
            {
                "method": arguments.method,
                "seed": arguments.seed,
                "sha256": selected[0].sha256,
                "input_basis": model.network.input_basis,
                "tensor": arguments.tensor,
                "role": role,
                "shape": list(tensor.shape),
                "total_values": tensor.numel(),
                "offset": arguments.offset,
                "values": tensor.flatten()[arguments.offset : arguments.offset + arguments.limit].tolist(),
            }
        )
    )
    return 0


def _confirm(arguments: argparse.Namespace) -> int:
    """
    Freeze the old-validation-selected cascade before collecting one fixed fresh paired cohort.

    Args:
        arguments (argparse.Namespace): Existing observer, retained source study and fixed collection budget.

    Returns:
        int: Zero after the full eligible target completes, or one for an incomplete bounded collection.

    Raises:
        ValueError: If implementation source is dirty or CPU placement is not selected.
    """
    import subprocess
    from datetime import UTC, datetime
    from time import monotonic

    import torch

    from bouncemarket.cli.configuration import player_config
    from bouncemarket.learning.devices import selected_device
    from bouncemarket.studies.cascade_confirmation import collect_confirmation, prepare_confirmation

    if subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout:
        raise ValueError("Commit the reviewed confirmation source before collecting fresh outcomes")
    if selected_device().type != "cpu":
        raise ValueError("Use --device cpu for the frozen paired live confirmation")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    torch.set_num_threads(1)
    config = player_config(arguments)
    plan = prepare_confirmation(
        arguments.source_study,
        arguments.baseline,
        arguments.output,
        source_revision=revision,
        recorded_at=datetime.now(UTC).isoformat(),
        target=arguments.rounds,
        maximum_complete=arguments.max_complete,
        seconds=arguments.seconds,
        stride=arguments.prediction_stride,
    )
    report = collect_confirmation(config, arguments.output, plan, clock=monotonic)
    print(
        json.dumps(
            {
                "eligible_drops": len(report.pairs),
                "target": plan.target,
                "qualifies": report.qualifies,
                "baseline_accuracy": report.baseline_accuracy,
                "candidate_accuracy": report.candidate_accuracy,
                "baseline_brier": report.baseline_brier,
                "candidate_brier": report.candidate_brier,
                "paired_brier_gain_interval": report.paired_interval,
                "reasons": report.reasons,
                "orders": 0,
            },
            allow_nan=False,
        )
    )
    return 0 if report.collection_succeeded else 1


def _confirmation_results(arguments: argparse.Namespace) -> int:
    """
    Read the evidence-verified fixed-sample decision without fresh collection or inference.

    Args:
        arguments (argparse.Namespace): Existing prospective confirmation root.

    Returns:
        int: Zero after a bounded aggregate result without per-frame data.
    """
    from bouncemarket.studies.cascade_confirmation import read_confirmation

    report = read_confirmation(arguments.output)
    logging.info("Read the frozen prospective confirmation; no collection or prediction was repeated")
    print(
        json.dumps(
            {
                "eligible_drops": len(report.pairs),
                "target": report.plan.target,
                "qualifies": report.qualifies,
                "baseline_accuracy": report.baseline_accuracy,
                "candidate_accuracy": report.candidate_accuracy,
                "baseline_brier": report.baseline_brier,
                "candidate_brier": report.candidate_brier,
                "paired_brier_gain": report.brier_gain,
                "paired_interval": report.paired_interval,
                "reasons": report.reasons,
            },
            allow_nan=False,
        )
    )
    return 0


def _promote(arguments: argparse.Namespace) -> int:
    """
    Replace the exact tested baseline under the explicitly selected evidence policy.

    Args:
        arguments (argparse.Namespace): Existing study and explicit model destination.

    Returns:
        int: Zero after atomic model replacement, without committing, pushing or placing orders.
    """
    from bouncemarket.studies.cascade_confirmation import promote_confirmation

    print(
        json.dumps(
            {
                "promoted_sha256": promote_confirmation(arguments.output, arguments.destination, policy=arguments.policy),
                "policy": arguments.policy,
            }
        )
    )
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register lazy deterministic study operations with shared options owned by their parent.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Root command registry.

    Returns:
        None: Adds run, shape lookup, saved-result filtering and saved-data rendering.
    """
    command = commands.add_parser("architecture-study", help="compare cascade or pin-row-shaped classifiers on retained fixed cohorts")
    command.add_argument("--output", type=Path, default=Path("studies/architecture-study"), help="study root; place before the subcommand")
    leaves = command.add_subparsers(dest="architecture_command", required=True)
    weights.configure(leaves)
    shapes = leaves.add_parser("shapes", help="query requested architectures and controls without fitting")
    shapes.add_argument("--family", choices=("cascade", "pin-rows", "board-resolution"), required=True)
    shapes.set_defaults(handler=_shapes)
    run = leaves.add_parser("run", help="fit matched retained-data models and save held-out forecasts; no collection or orders")
    run.add_argument("--family", choices=("cascade", "pin-rows", "board-resolution"), required=True)
    run.add_argument("--dataset", type=Path, action="append", required=True)
    run.add_argument("--reference-model", type=Path, help="freeze its exact original partitions; defaults to packaged model")
    run.add_argument("--seeds", type=int, nargs="+", default=(7, 19, 43))
    run.add_argument("--epochs", type=int, default=200)
    run.set_defaults(handler=_run)
    results = leaves.add_parser("results", help="query saved forecasts without fitting or source refresh")
    results.add_argument("--method-prefix", default="")
    results.add_argument("--partition", choices=("validation", "test"), default="validation")
    results.add_argument("--limit", type=int, default=12)
    results.add_argument(
        "--depth", type=float, choices=tuple(index / 10 for index in range(1, 10)), help="filter score summaries to a depth cutoff"
    )
    results.set_defaults(handler=_results)
    render = leaves.add_parser("render", help="render only saved numerical evidence")
    render.add_argument("--destination", type=Path, required=True)
    render.set_defaults(handler=_render)
    parameters = leaves.add_parser("parameters", help="query exact retained centers, widths, connections or biases")
    parameters.add_argument("--method", required=True)
    parameters.add_argument("--seed", type=int, default=7)
    parameters.add_argument("--tensor", default="hidden_weight")
    parameters.add_argument("--offset", type=int, default=0)
    parameters.add_argument("--limit", type=int, default=20)
    parameters.set_defaults(handler=_parameters)
    confirm = leaves.add_parser(
        "confirm", help="freeze the selected cascade and exact baseline before fresh paired live confirmation; no orders"
    )
    confirm.add_argument("--source-study", type=Path, default=Path("studies/cascade-accuracy"))
    confirm.add_argument("--baseline", type=Path, default=Path("pkg/bouncemarket/assets/default-model.json"))
    confirm.add_argument("--base-url", required=True)
    confirm.add_argument("--player-key", type=Path)
    confirm.add_argument("--rounds", type=int, default=100, help="fixed eligible independent-drop target")
    confirm.add_argument("--max-complete", type=int, default=200, help="complete-drop allowance including exclusions")
    confirm.add_argument("--seconds", type=float, default=3600)
    confirm.add_argument("--prediction-stride", type=int, default=15)
    confirm.set_defaults(handler=_confirm)
    confirmation_results = leaves.add_parser(
        "confirmation-results", help="query validated prospective scores without collection or inference"
    )
    confirmation_results.set_defaults(handler=_confirmation_results)
    promote = leaves.add_parser(
        "promote", help="atomically select the candidate under an explicit evidence policy; no Git or game operations"
    )
    promote.add_argument("--destination", type=Path, default=Path("pkg/bouncemarket/assets/default-model.json"))
    promote.add_argument("--policy", choices=("confirmed-brier", "observed-accuracy"), default="confirmed-brier")
    promote.set_defaults(handler=_promote)
