"""
Verify shared live commitment, explicit abstentions and required historical training membership.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from attrs import evolve
from bouncemarket.learning.datasets import split_rounds
from bouncemarket.studies.live.comparison import ComparisonRecorder
from bouncemarket.studies.live.predictors import ForecastMethod, ForecastValue, constant_method
from bouncemarket.trajectories.records import Arrival, Trajectory

from tests.support import analytic_round


def _abstain(trajectory: Trajectory, frame: int) -> ForecastValue:
    """
    Represent a bounded method that cannot determine a landing from this prefix.

    Args:
        trajectory (Trajectory): Shared current snapshot.
        frame (int): Shared announced cutoff.

    Returns:
        ForecastValue: Explicit unavailable result instead of a fabricated neutral probability.
    """
    return ForecastValue(None, "Horizon exhausted")


def test_comparison_flushes_shared_cutoffs_and_retains_abstentions(tmp_path: Path) -> None:
    """
    Commit methods before settlement and leave missing shared Brier evidence explicit.

    Args:
        tmp_path (Path): Isolated report and figure output.

    Returns:
        None: Online event ordering, common cutoffs, abstention exclusion and incomplete-round rejection are checked.
    """
    methods = (constant_method(), ForecastMethod("unavailable", _abstain, (), (), "not-fitted", "", "Bounded test method"))
    stream = io.StringIO()
    recorder = ComparisonRecorder(methods, stream, stride=1)
    complete = evolve(analytic_round("live-evaluation"), source="live")
    snapshot = evolve(
        complete,
        complete=False,
        outcome=None,
        result_added=False,
        incomplete_reason="In progress",
        arrivals=(Arrival(0.25, 10, 0, len(complete.samples)),),
    )
    recorder.observe(snapshot, 10)
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [item["event"] for item in rows] == ["prediction", "abstention"]
    assert {item["frame"] for item in rows} == {10}
    assert all("outcome" not in item for item in rows)
    assert rows[0]["pick"] == "right" and rows[1]["pick"] is None
    with pytest.raises(ValueError, match="complete"):
        recorder.settle(snapshot)
    recorder.settle(complete)
    assert json.loads(stream.getvalue().splitlines()[-1])["event"] == "settlement"
    report = recorder.report(tmp_path)
    assert report["complete_live_rounds"] == 1
    assert report["common_brier_rounds"] == []
    unavailable = json.loads((tmp_path / "unavailable" / "online-evaluation.json").read_text())
    assert unavailable["scored_predictions"] == 0 and unavailable["accuracy"] is None


def test_required_training_membership_preserves_independent_validation() -> None:
    """
    Retain the selected historical segment without changing the held-out sample size.

    Returns:
        None: Required membership, deterministic partitions and impossible selections are asserted.
    """
    rounds = tuple(analytic_round(f"synthetic-{index}", x=20 + index * 10) for index in range(8))
    _, original_validation = split_rounds(rounds, 7)
    historical_id = original_validation[0].round_id
    training, validation = split_rounds(rounds, 7, required_training_ids=(historical_id,))
    assert historical_id in {item.round_id for item in training}
    assert historical_id not in {item.round_id for item in validation}
    assert len(validation) == len(original_validation) == 2
    assert not {item.round_id for item in training} & {item.round_id for item in validation}
    assert (training, validation) == split_rounds(rounds, 7, required_training_ids=(historical_id,))
    with pytest.raises(ValueError, match="uniquely"):
        split_rounds(rounds, 7, required_training_ids=("missing",))
    with pytest.raises(ValueError, match="too few"):
        split_rounds(rounds, 7, required_training_ids=tuple(item.round_id for item in rounds))
