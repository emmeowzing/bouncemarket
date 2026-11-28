"""
Restore bounded typed boundary reports and verify saved cohort/scoring consistency.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import cattrs

from bouncemarket.studies.boundary.records import BoundaryReport
from bouncemarket.studies.boundary.scoring import conclusion, paired_gains, score_observations
from bouncemarket.trajectories.serialization import record_converter

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["read_report"]


def read_report(path: Path) -> BoundaryReport:
    """
    Validate finite saved evidence without simulation, source refresh, fitting or collection.

    Args:
        path (Path): Existing bounded regular boundary report.

    Returns:
        BoundaryReport: Structured measurements with reproducible scores and whole-drop membership.

    Raises:
        ValueError: If bytes, categorical contracts, cohort coverage, probabilities or saved scores are malformed.
    """
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024**2:
        raise ValueError("Boundary reports require a regular file within 64 MiB")
    with path.open("rb") as stream:
        data = stream.read(64 * 1024**2 + 1)
    try:
        report = record_converter().structure(json.loads(data), BoundaryReport)
    except (ValueError, TypeError, cattrs.ClassValidationError) as error:
        raise ValueError("Malformed boundary study report") from error
    test_ids = {item.round_id for item in report.sources if item.partition == "test"}
    validation_ids = {item.round_id for item in report.sources if item.partition == "validation"}
    expected = {
        (round_id, seconds, budget, policy)
        for round_id in test_ids
        for seconds in report.settings.times
        for budget in report.settings.budgets
        for policy in ("uniform", "boundary")
    }
    actual = {(item.round_id, item.seconds, item.budget, item.policy) for item in report.observations}
    if (
        len(data) > 64 * 1024**2
        or not test_ids
        or test_ids & validation_ids
        or len({item.motion_sha256 for item in report.sources}) != len(report.sources)
        or actual != expected
        or len(actual) != len(report.observations)
        or any(item.round_id not in validation_ids for item in report.maps)
        or any(item.round_id not in validation_ids for item in report.sensitivity)
        or any(
            item.elapsed < 0
            or item.on_time
            and not item.eligible
            or item.eligible != (item.forecast is not None and item.readout is not None)
            for item in report.observations
        )
        or any(
            value is not None and not 0 <= value <= 1
            for item in report.observations
            if item.readout is not None
            for value in (
                item.readout.mass_right,
                item.readout.single_right,
                item.readout.unresolved_mass,
                item.readout.compatible_prior_mass,
            )
        )
        or score_observations(report.observations, report.settings) != report.metrics
        or paired_gains(report.observations, report.settings) != report.gains
        or conclusion(report.gains, report.settings) != report.conclusion
    ):
        raise ValueError("Saved boundary cohort, readout or scoring evidence violates its declared contract")
    return report
