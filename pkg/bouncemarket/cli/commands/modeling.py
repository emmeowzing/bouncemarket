"""
Configure device-selected model training and overlap-aware evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bouncemarket.cli.output import _save_report

__all__ = ["configure"]


def _train(arguments: argparse.Namespace) -> int:
    """
    Train a classifier on the selected backend using whole-round training and test partitions.

    Args:
        arguments (argparse.Namespace): Dataset, output artifact, seed, and fixed training budget.

    Returns:
        int: Zero after saving safe weights and held-out evidence.
    """
    import torch

    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.learning.features import DEFAULT_FEATURE_SPEC, FeatureSpec
    from bouncemarket.learning.network import NETWORK_SETTINGS, NetworkSpec
    from bouncemarket.learning.training import train_model

    torch.set_num_threads(1)
    specification = FeatureSpec(arguments.features or DEFAULT_FEATURE_SPEC.kind, arguments.derivative_window)
    report = train_model(
        combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget),
        arguments.output,
        seed=arguments.seed,
        epochs=arguments.epochs,
        specification=specification,
        required_training_ids=tuple(arguments.required_training_id or ()),
        validation_ids=tuple(arguments.validation_id) if arguments.validation_id is not None else None,
        network=NetworkSpec(
            tuple(arguments.hidden_layers) if arguments.hidden_layers is not None else NETWORK_SETTINGS["hidden_layers"],
            arguments.activation or NETWORK_SETTINGS["activation"],
            arguments.optimizer or NETWORK_SETTINGS["optimizer"],
            arguments.learning_rate if arguments.learning_rate is not None else NETWORK_SETTINGS["learning_rate"],
            arguments.input_basis or NETWORK_SETTINGS["input_basis"],
        ),
    )
    print(json.dumps(report["evaluation"], indent=2, allow_nan=False))
    return 0


def _evaluate(arguments: argparse.Namespace) -> int:
    """
    Evaluate historical or new complete examples with training overlap excluded.

    Args:
        arguments (argparse.Namespace): Dataset, saved CPU model, and optional new output file.

    Returns:
        int: Zero after held-out metrics and play-by-play forecasts are emitted.
    """
    from bouncemarket.learning.artifacts import load_model
    from bouncemarket.learning.datasets import combine_datasets
    from bouncemarket.learning.evaluation import evaluate_model

    model, training_ids = load_model(arguments.model)
    _save_report(
        evaluate_model(model, combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget), training_ids),
        arguments.output,
    )
    return 0


def configure(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Register this command family without loading its execution dependencies.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning command registry.

    Returns:
        None: Adds parser declarations and their selected handlers.
    """
    train = commands.add_parser("train", help="train a classifier on the selected backend with whole-round holdout")
    train.add_argument("--dataset", type=Path, action="append", required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--epochs", type=int, default=200)
    train.add_argument(
        "--features", choices=("position", "velocity", "acceleration"), help="causal inputs (default: central position contract)"
    )
    train.add_argument("--derivative-window", type=int, default=3)
    train.add_argument("--hidden-layers", type=int, nargs="+", help="one neuron count per hidden layer, for example 64 32 16")
    train.add_argument("--input-basis", choices=("affine", "local-rbf"), help="first layer; local-rbf requires --features position")
    train.add_argument("--activation", choices=("tanh", "relu", "gelu"), help="hidden activation; defaults to NETWORK_SETTINGS")
    train.add_argument("--optimizer", choices=("adam", "sgd"), help="optimizer; defaults to NETWORK_SETTINGS")
    train.add_argument("--learning-rate", type=float, help="optimizer step size; defaults to NETWORK_SETTINGS")
    train.add_argument("--required-training-id", action="append", help="development round to retain in training; repeat as needed")
    train.add_argument("--validation-id", action="append", help="fixed held-out identity; repeat to freeze a validation cohort")
    train.set_defaults(handler=_train)
    evaluate = commands.add_parser("evaluate", help="test stored or newly captured rounds excluded from training")
    evaluate.add_argument("--dataset", type=Path, action="append", required=True)
    evaluate.add_argument("--model", type=Path, help="portable JSON model; defaults to the packaged selected weights")
    evaluate.add_argument("--output", type=Path)
    evaluate.set_defaults(handler=_evaluate)
