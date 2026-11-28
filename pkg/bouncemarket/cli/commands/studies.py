"""
Configure matched run, model, and derivative comparisons.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["configure"]


def _compare(arguments: argparse.Namespace) -> int:
    """
    Compare run distributions using explicit sample sizes and shared histogram bins.

    Args:
        arguments (argparse.Namespace): Repeated datasets/labels, optional sample sizes, and output directory.

    Returns:
        int: Zero after per-size bounce, landing, and speed comparisons are retained.

    Raises:
        ValueError: If label counts do not match the selected datasets.
    """
    from bouncemarket.learning.datasets import dataset_rounds
    from bouncemarket.studies.distributions.rendering import compare_runs

    labels = arguments.label or [f"Run {index + 1}" for index in range(len(arguments.dataset))]
    if len(labels) != len(arguments.dataset):
        raise ValueError("Supply one label for every selected dataset")
    if (
        arguments.dataset_byte_budget < 1
        or sum(path.stat().st_size for directory in arguments.dataset for path in directory.glob("round-*.json"))
        > arguments.dataset_byte_budget
    ):
        raise ValueError("Selected comparison datasets exceed the positive aggregate source-byte budget")
    runs = tuple(
        (label, dataset_rounds(path, max_bytes=arguments.dataset_byte_budget))
        for label, path in zip(labels, arguments.dataset, strict=True)
    )
    report = compare_runs(runs, arguments.output, sample_sizes=tuple(arguments.sample_size or []), bins=arguments.bins)
    print(json.dumps({"figures": len(report["artifacts"]) if isinstance(report["artifacts"], dict) else 0}))
    return 0


def _model_study(arguments: argparse.Namespace) -> int:
    """
    Plot a fixed NN's decisions and depth accuracy across separate source/partition groups.

    Args:
        arguments (argparse.Namespace): Model, repeated datasets, trace budget, and new output directory.

    Returns:
        int: Zero after probability traces and accuracy-depth figures are saved.
    """
    import torch

    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.studies.models.rendering import render_model_study

    torch.set_num_threads(1)
    model, training_ids = load_model(arguments.model)
    rounds = combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget)
    render_model_study(model, training_ids, rounds, arguments.output, examples=arguments.examples, every=arguments.every)
    print(json.dumps({"rounds": len(rounds), "study_written": True}))
    return 0


def _feature_study(arguments: argparse.Namespace) -> int:
    """
    Compare derivative feature variants against the same independent held-out rounds.

    Args:
        arguments (argparse.Namespace): Datasets, derivative windows, shared seed/epochs, and output directory.

    Returns:
        int: Zero after controlled feature comparisons and safe model artifacts are retained.
    """
    import torch

    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.studies.models.comparison import render_feature_study

    torch.set_num_threads(1)
    rounds = combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget)
    evaluation_rounds = (
        combine_datasets(tuple(arguments.evaluation_dataset), max_bytes=arguments.dataset_byte_budget)
        if arguments.evaluation_dataset is not None
        else None
    )
    render_feature_study(
        rounds,
        arguments.output,
        windows=tuple(arguments.windows),
        seed=arguments.seed,
        epochs=arguments.epochs,
        evaluation_rounds=evaluation_rounds,
        required_training_ids=tuple(arguments.required_training_id or ()),
    )
    print(json.dumps({"rounds": len(rounds), "comparison_written": True}))
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    comparison = commands.add_parser("compare", help="plot bounce, landing, and speed distributions by run and sample size")
    comparison.add_argument("--dataset", type=Path, action="append", required=True)
    comparison.add_argument("--label", action="append", help="one label per dataset, in the same order")
    comparison.add_argument("--sample-size", type=int, action="append", help="positive number of drops; repeat for multiple sample sizes")
    comparison.add_argument("--bins", type=int, default=20)
    comparison.add_argument("--output", type=Path, required=True)
    comparison.set_defaults(handler=_compare)
    model_study = commands.add_parser("model-study", help="plot NN probability traces and accuracy versus physical depth")
    model_study.add_argument("--dataset", type=Path, action="append", required=True)
    model_study.add_argument("--model", type=Path, required=True)
    model_study.add_argument("--output", type=Path, required=True)
    model_study.add_argument("--examples", type=int, default=3)
    model_study.add_argument("--every", type=int, default=3)
    model_study.set_defaults(handler=_model_study)
    feature_study = commands.add_parser(
        "feature-study", help="compare position, velocity, and acceleration NN inputs with causal smoothing"
    )
    feature_study.add_argument("--dataset", type=Path, action="append", required=True)
    feature_study.add_argument("--output", type=Path, required=True)
    feature_study.add_argument(
        "--evaluation-dataset", type=Path, action="append", help="common external captured test data; disjoint from development datasets"
    )
    feature_study.add_argument("--windows", type=int, nargs="+", default=[3, 9])
    feature_study.add_argument("--seed", type=int, default=7)
    feature_study.add_argument("--epochs", type=int, default=200)
    feature_study.add_argument("--required-training-id", action="append", help="development round retained in every training split")
    feature_study.set_defaults(handler=_feature_study)
