"""
Expose capture, historical replay, physical studies, and stored-data model workflows.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

import cattrs

from bouncemarket import env

if TYPE_CHECKING:
    from bouncemarket.calibration import Calibration
    from bouncemarket.trajectories import Trajectory

__all__ = ["configure_research", "load_calibration"]


def _save_report(payload: object, output: Path | None) -> None:
    """
    Emit JSON to stdout or exclusively create the selected report file.

    Args:
        payload (object): Finite JSON-compatible report data.
        output (Path | None): New destination, or None for stdout.

    Returns:
        None: Writes one report without overwriting previous evidence.
    """
    data = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if output is None:
        print(data, end="")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(data)
        logging.info("Saved research report")


def load_calibration(path: Path) -> Calibration:
    """
    Read a bounded saved physical fit without accepting executable serialization.

    Args:
        path (Path): Fit JSON or study JSON containing a calibration object.

    Returns:
        Calibration: Strict finite candidate coefficients and training identities.

    Raises:
        ValueError: If the file is oversized or its calibration record is malformed.
    """
    from bouncemarket.calibration import Calibration
    from bouncemarket.trajectories import record_converter

    with path.open("rb") as stream:
        data = stream.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Calibration report exceeds eight MiB")
    try:
        payload = json.loads(data)
        return record_converter().structure(payload.get("calibration", payload), Calibration)
    except (ValueError, TypeError, AttributeError, cattrs.ClassValidationError) as error:
        raise ValueError("Invalid calibration report") from error


def _capture(arguments: argparse.Namespace) -> int:
    """
    Collect independent complete drops and optionally render their retained studies.

    Args:
        arguments (argparse.Namespace): Player origin, dataset destination, count, and time budget.

    Returns:
        int: Zero when the target is reached; one for a bounded incomplete capture.

    Raises:
        ValueError: If the requested round target or time budget is invalid.
    """
    from bouncemarket.cli import player_config
    from bouncemarket.collection import capture_rounds
    from bouncemarket.trajectories import load_trajectory

    if arguments.rounds < 1 or not math.isfinite(arguments.seconds) or not 1 <= arguments.seconds <= 3600:
        raise ValueError("Use a positive round target and a finite 1-3600 second capture budget")
    before = set(arguments.output.glob("round-*.json"))
    existing = sum(load_trajectory(path).complete for path in before) if arguments.resume else 0
    remaining = max(0, arguments.rounds - existing)
    count = existing
    if remaining:
        count += capture_rounds(player_config(arguments), arguments.output, rounds=remaining, seconds=arguments.seconds)
    if arguments.plots:
        from bouncemarket.plots import render_study

        for path in sorted(set(arguments.output.glob("round-*.json")) - before):
            trajectory = load_trajectory(path)
            if trajectory.complete:
                render_study(trajectory, arguments.output / "studies" / trajectory.round_id)
    print(json.dumps({"complete_rounds": count, "target_rounds": arguments.rounds, "target_reached": count >= arguments.rounds}))
    return 0 if count >= arguments.rounds else 1


def _import_replay(arguments: argparse.Namespace) -> int:
    """
    Save a public historical example with player and trade fields discarded.

    Args:
        arguments (argparse.Namespace): Explicit game origin, public share ID, and new file destination.

    Returns:
        int: Zero after validated historical motion and settlement are saved.
    """
    from bouncemarket.collection import fetch_replay
    from bouncemarket.trajectories import save_trajectory

    trajectory = fetch_replay(arguments.base_url, arguments.share_id)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    digest = save_trajectory(trajectory, arguments.output)
    print(json.dumps({"frames": len(trajectory.samples), "complete": trajectory.complete, "sha256": digest}))
    return 0


def _analyze(arguments: argparse.Namespace) -> int:
    """
    Render independent optional studies from one path or a stored dataset.

    Args:
        arguments (argparse.Namespace): Round/dataset input, output directory, and optional prior fit.

    Returns:
        int: Zero after all selected per-round outputs are written.
    """
    from bouncemarket.modeling import combine_datasets
    from bouncemarket.plots import render_study
    from bouncemarket.trajectories import load_trajectory

    model = load_calibration(arguments.parameters) if arguments.parameters is not None else None
    rounds = (
        (load_trajectory(arguments.input),)
        if arguments.input is not None
        else combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget)
    )
    for trajectory in rounds:
        destination = arguments.output if arguments.input is not None else arguments.output / trajectory.round_id
        render_study(trajectory, destination, calibration=model, quantization=arguments.quantization)
    print(json.dumps({"round_studies": len(rounds)}))
    return 0


def _fit(arguments: argparse.Namespace) -> int:
    """
    Fit physical coefficients with an explicit whole-round evaluation boundary.

    Args:
        arguments (argparse.Namespace): Single-round or dataset input, partition seed, and new report path.

    Returns:
        int: Zero after fitting and retaining its exact example identities.
    """
    from bouncemarket.calibration import calibrate, flight_residuals
    from bouncemarket.modeling import combine_datasets, split_rounds
    from bouncemarket.trajectories import load_trajectory

    training: tuple[Trajectory, ...]
    testing: tuple[Trajectory, ...]
    if arguments.input is not None:
        training, testing = (load_trajectory(arguments.input),), ()
    else:
        training, testing = split_rounds(
            combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget), arguments.seed
        )
    calibration = calibrate(training)
    evaluation = []
    for trajectory in testing:
        residuals = flight_residuals(trajectory, calibration.parameters)
        evaluation.append(
            {
                "round_id": trajectory.round_id,
                "independent_flight_triplets": len(residuals),
                "position_rmse_pixels": float((residuals[:, 1:] ** 2).mean() ** 0.5) if len(residuals) else None,
            }
        )
    _save_report({"calibration": cattrs.unstructure(calibration), "held_out_rounds": evaluation}, arguments.output)
    return 0


def _predict(arguments: argparse.Namespace) -> int:
    """
    Forecast a collision path and optional learned outcome from an explicit observation prefix.

    Args:
        arguments (argparse.Namespace): Example, cutoff frame, prior physical fit, optional CPU model, and horizon.

    Returns:
        int: Zero after a source-cutoff-bound forecast is emitted.

    Raises:
        ValueError: If the cutoff is outside the measured path.
    """
    from bouncemarket.physics import prefix_state, trace_ball
    from bouncemarket.trajectories import load_trajectory

    trajectory = load_trajectory(arguments.input)
    if not 2 <= arguments.frame <= trajectory.samples[-1].frame:
        raise ValueError("Select an observed forecast frame from 2 through the last measured frame")
    calibration = load_calibration(arguments.parameters)
    trace = trace_ball(
        trajectory.board, prefix_state(trajectory, arguments.frame), calibration.parameters, frames=arguments.horizon, fps=trajectory.fps
    )
    report: dict[str, object] = {
        "round_id": trajectory.round_id,
        "observed_until_frame": arguments.frame,
        "physical_fit_contains_this_round": trajectory.round_id in calibration.training_rounds,
        "unidentified": list(calibration.unidentified),
        "prediction": cattrs.unstructure(trace),
    }
    if arguments.model is not None:
        from bouncemarket.modeling import load_model, predict_probability

        model, training_ids = load_model(arguments.model)
        report["probability_right"] = predict_probability(model, trajectory, arguments.frame)
        report["classifier_training_contains_this_round"] = trajectory.round_id in training_ids
    if arguments.ensemble:
        from bouncemarket.forecast import forecast_ensemble

        report["uncertainty"] = forecast_ensemble(
            trajectory,
            arguments.frame,
            calibration.parameters,
            members=arguments.ensemble,
            frames=arguments.horizon,
            quantization=arguments.quantization,
            process_noise=arguments.process_noise,
            seed=arguments.seed,
        )
    _save_report(report, arguments.output)
    return 0


def _replay(arguments: argparse.Namespace) -> int:
    """
    Emit per-frame ephemerides and optional prefix predictions without placing orders.

    Args:
        arguments (argparse.Namespace): Stored round, frame stride, optional model, and optional plot directory.

    Returns:
        int: Zero after the independent round is replayed.

    Raises:
        ValueError: If the frame stride is nonpositive.
    """
    from bouncemarket.trajectories import ephemerides, load_trajectory

    if arguments.every < 1:
        raise ValueError("Use a positive replay frame stride")
    trajectory = load_trajectory(arguments.input)
    motion = ephemerides(trajectory)
    model = None
    if arguments.model is not None:
        from bouncemarket.modeling import load_model

        model, _ = load_model(arguments.model)
    for index in range(0, len(motion), arguments.every):
        row = motion[index]
        frame = trajectory.samples[index].frame
        record: dict[str, object] = {
            "round_id": trajectory.round_id,
            "frame": frame,
            "seconds": float(row[0]),
            "x": float(row[1]),
            "y": float(row[2]),
            "vx": float(row[3]),
            "vy": float(row[4]),
            "ax": float(row[5]),
            "ay": float(row[6]),
            "derivatives": "retrospective finite differences within this round",
        }
        if model is not None and index >= 2:
            from bouncemarket.modeling import predict_probability

            record["probability_right"] = predict_probability(model, trajectory, frame)
        print(json.dumps(record, allow_nan=False))
    if arguments.plots is not None:
        from bouncemarket.plots import render_study

        render_study(trajectory, arguments.plots)
    return 0


def _train(arguments: argparse.Namespace) -> int:
    """
    Train a CPU classifier using whole-round training and test partitions.

    Args:
        arguments (argparse.Namespace): Dataset, output artifact, seed, and fixed training budget.

    Returns:
        int: Zero after saving safe weights and held-out evidence.
    """
    import torch

    from bouncemarket.features import FeatureSpec
    from bouncemarket.modeling import combine_datasets, train_model

    torch.set_num_threads(1)
    specification = FeatureSpec(arguments.features, arguments.derivative_window)
    report = train_model(
        combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget),
        arguments.output,
        seed=arguments.seed,
        epochs=arguments.epochs,
        specification=specification,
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
    from bouncemarket.modeling import combine_datasets, evaluate_model, load_model

    model, training_ids = load_model(arguments.model)
    _save_report(
        evaluate_model(model, combine_datasets(tuple(arguments.dataset), max_bytes=arguments.dataset_byte_budget), training_ids),
        arguments.output,
    )
    return 0


def _simulate(arguments: argparse.Namespace) -> int:
    """
    Generate offline rounds with known force and noise truth for pipeline studies.

    Args:
        arguments (argparse.Namespace): New dataset output, optional board, seeds, and noise levels.

    Returns:
        int: Zero after the synthetic dataset is retained.
    """
    from importlib.resources import files

    from bouncemarket.board import parse_board
    from bouncemarket.simulation import simulate_dataset

    board_data = (
        arguments.board.read_text(encoding="utf-8")
        if arguments.board is not None
        else files("bouncemarket").joinpath("assets/demo-board.json").read_text(encoding="utf-8")
    )
    rounds = simulate_dataset(
        parse_board(json.loads(board_data)),
        arguments.output,
        rounds=arguments.rounds,
        seed=arguments.seed,
        measurement_noise=arguments.measurement_noise,
        process_noise=arguments.process_noise,
        quantization=arguments.quantization,
    )
    print(
        json.dumps({"examples": len(rounds), "complete_rounds": sum(trajectory.complete for trajectory in rounds), "source": "synthetic"})
    )
    return 0


def _player_key(arguments: argparse.Namespace) -> int:
    """
    Encrypt recoverable inputs for a username-keyed pseudonymous observer.

    Args:
        arguments (argparse.Namespace): Explicit origin, username, recipient fingerprint, and new encrypted destination.

    Returns:
        int: Zero after encrypted inputs are saved without emitting the bearer UUID.
    """
    from bouncemarket.player_key import create_player_key

    create_player_key(
        arguments.base_url, arguments.username, arguments.output, arguments.recipient, salt=env.get("BOUNCEMARKET_PLAYER_SALT")
    )
    print(json.dumps({"created": True, "derivation": "username + origin + secret salt; HMAC-SHA256 then UUIDv5"}))
    return 0


def _import_history(arguments: argparse.Namespace) -> int:
    """
    Import an explicit public replay list into a resumable historical dataset.

    Args:
        arguments (argparse.Namespace): Origin, repeated share IDs or JSON list, and dataset destination.

    Returns:
        int: Zero after all requested replay records are validated and retained.

    Raises:
        ValueError: If the list is missing, malformed, oversized, or conflicts with an existing record.
    """
    import re

    from bouncemarket.collection import fetch_replay
    from bouncemarket.trajectories import load_trajectory, save_trajectory

    identifiers = list(arguments.share_id or [])
    if arguments.manifest is not None:
        with arguments.manifest.open("rb") as stream:
            data = stream.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            raise ValueError("Public replay manifest exceeds one MiB")
        manifest = json.loads(data)
        if not isinstance(manifest, list) or any(not isinstance(value, str) for value in manifest):
            raise ValueError("Public replay manifest must be a JSON list of share-ID strings")
        identifiers.extend(manifest)
    if not identifiers or any(not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", value) for value in identifiers):
        raise ValueError("Supply known public share IDs with --share-id or a JSON --manifest")
    imported = 0
    skipped = 0
    arguments.output.mkdir(parents=True, exist_ok=True)
    for identifier in dict.fromkeys(identifiers):
        destination = arguments.output / f"round-replay-{identifier}.json"
        if destination.exists():
            existing = load_trajectory(destination)
            if not arguments.resume or existing.round_id != f"replay-{identifier}" or not existing.complete:
                raise ValueError("Existing replay destination requires --resume and matching complete evidence")
            skipped += 1
            continue
        trajectory = fetch_replay(arguments.base_url, identifier)
        save_trajectory(trajectory, destination)
        imported += 1
    print(json.dumps({"imported_rounds": imported, "existing_rounds": skipped}))
    return 0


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
    from bouncemarket.distributions import compare_runs
    from bouncemarket.modeling import dataset_rounds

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

    from bouncemarket.model_studies import render_model_study
    from bouncemarket.modeling import combine_datasets, load_model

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

    from bouncemarket.model_studies import render_feature_study
    from bouncemarket.modeling import combine_datasets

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
    )
    print(json.dumps({"rounds": len(rounds), "comparison_written": True}))
    return 0


def _live_test(arguments: argparse.Namespace) -> int:
    """
    Commit fixed-model forecasts during a small live capture and evaluate after settlement.

    Args:
        arguments (argparse.Namespace): Model, observer, count/time limits, cadence, and new output directory.

    Returns:
        int: Zero when the requested complete live examples are captured, otherwise one.

    Raises:
        ValueError: If the selected output or prediction cadence is invalid.
    """
    import torch

    from bouncemarket.cli import player_config
    from bouncemarket.collection import capture_rounds
    from bouncemarket.live_study import LiveRecorder
    from bouncemarket.modeling import load_model

    if (
        arguments.rounds < 1
        or not math.isfinite(arguments.seconds)
        or not 1 <= arguments.seconds <= 3600
        or not 1 <= arguments.prediction_stride <= 3600
        or (arguments.output.exists() and any(arguments.output.iterdir()))
    ):
        raise ValueError("Use a new live-study directory, a positive round target, and finite bounded time/cadence")
    torch.set_num_threads(1)
    config = player_config(arguments)
    model, training_ids = load_model(arguments.model)
    arguments.output.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(arguments.output / "online-predictions.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    count = 0
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        recorder = LiveRecorder(model, training_ids, stream, arguments.prediction_stride)
        try:
            count = capture_rounds(
                config,
                arguments.output / "rounds",
                rounds=arguments.rounds,
                seconds=arguments.seconds,
                on_prefix=recorder.observe,
                on_round=recorder.settle,
            )
        finally:
            recorder.report(arguments.output)
    print(json.dumps({"complete_live_rounds": count, "target_rounds": arguments.rounds, "online_study_written": True}))
    return 0 if count >= arguments.rounds else 1


def configure_research(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """
    Mount research leaves beneath the same parse-once CLI dispatcher.

    Args:
        commands (argparse._SubParsersAction[argparse.ArgumentParser]): Owning root subparser registry.

    Returns:
        None: Adds lazy runtime commands without importing plotting, physics, or PyTorch runtimes.
    """
    from bouncemarket.brier_cli import configure_brier

    configure_brier(commands)
    capture = commands.add_parser("capture", help="retain independent launch-to-settlement rounds")
    capture.add_argument("--base-url", required=True)
    capture.add_argument("--player-key", type=Path)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--rounds", type=int, default=100)
    capture.add_argument("--seconds", type=float, default=3600.0)
    capture.add_argument("--plots", action="store_true", help="render per-round studies after collection")
    capture.add_argument("--resume", action="store_true", help="count validated existing complete examples toward the target")
    capture.set_defaults(handler=_capture)
    historical = commands.add_parser("import-replay", help="import a known public historical replay")
    historical.add_argument("--base-url", required=True)
    historical.add_argument("--share-id", required=True)
    historical.add_argument("--output", type=Path, required=True)
    historical.set_defaults(handler=_import_replay)
    history = commands.add_parser("import-history", help="import a list of known public replay cards into a dataset")
    history.add_argument("--base-url", required=True)
    history.add_argument("--share-id", action="append", help="known public share ID; repeat for multiple rounds")
    history.add_argument("--manifest", type=Path, help="JSON list of known public share IDs")
    history.add_argument("--output", type=Path, required=True)
    history.add_argument("--resume", action="store_true")
    history.set_defaults(handler=_import_history)
    key = commands.add_parser("player-key", help="generate encrypted retraceable inputs for a new username-keyed observer")
    key.add_argument("--base-url", required=True)
    key.add_argument("--username", required=True)
    key.add_argument("--recipient", required=True, help="existing trusted GnuPG public-key fingerprint")
    key.add_argument("--output", type=Path, required=True)
    key.set_defaults(handler=_player_key)
    for name, handler, description in (
        ("analyze", _analyze, "render per-round trajectory, velocity, acceleration, timing, and noise studies"),
        ("fit", _fit, "fit physical coefficients from separate complete examples"),
    ):
        command = commands.add_parser(name, help=description)
        inputs = command.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--input", type=Path)
        inputs.add_argument("--dataset", type=Path, action="append")
        command.add_argument("--output", type=Path, required=True)
        command.set_defaults(handler=handler)
        if name == "analyze":
            command.add_argument("--parameters", type=Path)
            command.add_argument("--quantization", type=float, default=0.1)
        else:
            command.add_argument("--seed", type=int, default=7)
    predict = commands.add_parser("predict", help="forecast from initial or later observed prefix frames")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--frame", type=int, required=True)
    predict.add_argument("--parameters", type=Path, required=True)
    predict.add_argument("--model", type=Path)
    predict.add_argument("--horizon", type=int, default=1800)
    predict.add_argument("--output", type=Path)
    predict.add_argument("--ensemble", type=int, default=0, help="optional 2-128 member uncertainty forecast")
    predict.add_argument("--quantization", type=float, default=0.1)
    predict.add_argument("--process-noise", type=float, default=0.0)
    predict.add_argument("--seed", type=int, default=7)
    predict.set_defaults(handler=_predict)
    replay = commands.add_parser("replay", help="replay stored motion and optional prefix forecasts frame by frame")
    replay.add_argument("--input", type=Path, required=True)
    replay.add_argument("--every", type=int, default=1)
    replay.add_argument("--model", type=Path)
    replay.add_argument("--plots", type=Path)
    replay.set_defaults(handler=_replay)
    train = commands.add_parser("train", help="train a CPU classifier with whole-round holdout")
    train.add_argument("--dataset", type=Path, action="append", required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--epochs", type=int, default=200)
    train.add_argument("--features", choices=("position", "velocity", "acceleration"), default="velocity")
    train.add_argument("--derivative-window", type=int, default=3)
    train.set_defaults(handler=_train)
    evaluate = commands.add_parser("evaluate", help="test stored or newly captured rounds excluded from training")
    evaluate.add_argument("--dataset", type=Path, action="append", required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)
    evaluate.set_defaults(handler=_evaluate)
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
    feature_study.set_defaults(handler=_feature_study)
    live = commands.add_parser("live-test", help="commit NN forecasts before settlement for a small number of live drops")
    live.add_argument("--base-url", required=True)
    live.add_argument("--player-key", type=Path)
    live.add_argument("--model", type=Path, required=True)
    live.add_argument("--output", type=Path, required=True)
    live.add_argument("--rounds", type=int, default=3)
    live.add_argument("--seconds", type=float, default=180)
    live.add_argument("--prediction-stride", type=int, default=15)
    live.set_defaults(handler=_live_test)
    simulate = commands.add_parser("simulate", help="generate CPU rounds with declared force and noise truth")
    simulate.add_argument("--output", type=Path, required=True)
    simulate.add_argument("--board", type=Path)
    simulate.add_argument("--rounds", type=int, default=8)
    simulate.add_argument("--seed", type=int, default=7)
    simulate.add_argument("--measurement-noise", type=float, default=0.0)
    simulate.add_argument("--process-noise", type=float, default=0.0)
    simulate.add_argument("--quantization", type=float, default=0.1)
    simulate.set_defaults(handler=_simulate)
