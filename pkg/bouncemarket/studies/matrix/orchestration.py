"""
Own the collect-first, full-fit, later-live-test and replayable-render lifecycle.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

from bouncemarket.studies.matrix.acquisition import collect_cohort, utc_now
from bouncemarket.studies.matrix.evaluation import collect_test, score_matrix
from bouncemarket.studies.matrix.fitting import fit_matrix, verify_frozen
from bouncemarket.studies.matrix.records import MatrixManifest, MatrixReport, MatrixSettings
from bouncemarket.studies.matrix.storage import progress, read_record, save_record, study_lock, study_path

if TYPE_CHECKING:
    from bouncemarket.game.models import PlayerConfig

__all__ = ["source_digest", "run_matrix"]

_LOGGER = logging.getLogger(__name__)


def source_digest() -> str:
    """
    Bind the installed package's Python and JSON source without publishing local paths.

    Returns:
        str: SHA-256 over stable relative names and exact runtime/resource bytes.
    """
    package = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".json"}:
            digest.update(path.relative_to(package).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def run_matrix(config: PlayerConfig, output: Path, settings: MatrixSettings, *, source_revision: str) -> MatrixReport:
    """
    Acquire the full real training corpus before fitting every frozen method and collecting later test drops.

    Args:
        config (PlayerConfig): Existing observer resolved once at the command boundary.
        output (Path): New campaign or unchanged owned campaign to resume explicitly.
        settings (MatrixSettings): Predeclared matrix, acquisition and computation budgets.
        source_revision (str): Exact source commit selected before starting this run.

    Returns:
        MatrixReport: Complete later live evidence and every model variation's independent-drop scores.

    Raises:
        ValueError: If source/settings changed, output ownership differs, or a required phase is incomplete.
    """
    from bouncemarket.studies.matrix.rendering import render_matrix

    deadline = time.monotonic() + settings.total_seconds
    if len(source_revision) != 40 or any(value not in "0123456789abcdef" for value in source_revision):
        raise ValueError("Matrix studies require the exact committed source revision")
    with study_lock(output):
        manifest_path = output / "data/specification.json"
        actual_source = source_digest()
        if manifest_path.exists():
            manifest = read_record(manifest_path, MatrixManifest)
            if (
                manifest.version != 1
                or manifest.settings != settings
                or manifest.base_url != config.base_url
                or manifest.source_revision != source_revision
                or manifest.source_sha256 != actual_source
            ):
                raise ValueError("Resume only the unchanged matrix specification and source; preserve earlier study generations")
        else:
            existing = tuple(path for path in output.rglob("*") if path.is_file() and path.name != ".matrix-study.lock")
            if existing:
                raise ValueError("A new matrix study needs an empty output directory")
            now = utc_now()
            manifest = MatrixManifest(1, now, source_revision, actual_source, config.base_url, f"data/{now[:10]}/training", settings)
            save_record(manifest, manifest_path)

        # The complete training target is a gate. The later cohort is never available to fitting or parameter selection.
        training = collect_cohort(
            config,
            study_path(output, manifest.training_directory),
            output,
            target=settings.training_rounds,
            settings=settings,
            deadline=deadline,
            phase="training",
        )
        if source_digest() != actual_source:
            raise ValueError("Runtime source changed during collection; retained data need an explicit provenance review before fitting")
        frozen = fit_matrix(output, manifest, training, deadline=deadline)
        verify_frozen(output, frozen, training)
        if source_digest() != actual_source:
            raise ValueError("Runtime source changed while fitting; do not open the live test stream")
        testing = collect_test(config, output, manifest, frozen, training, deadline=deadline)
        verify_frozen(output, frozen, training)
        if source_digest() != actual_source:
            raise ValueError("Runtime source changed during the live test; preserve the audit for an explicit provenance review")
        report_path = output / "data/matrix-report.json"
        if report_path.exists():
            from bouncemarket.learning.fingerprints import dataset_fingerprint

            report = read_record(report_path, MatrixReport)
            if report.manifest != manifest or report.frozen != frozen or report.test_sha256 != dataset_fingerprint(testing):
                raise ValueError("Saved matrix report differs from the admitted campaign evidence")
        else:
            report = score_matrix(output, manifest, frozen, testing)
        render_matrix(report, output)
        progress(output, "complete", completed=1, target=1, at=utc_now())
        _LOGGER.info("Completed full-data architecture comparison; results are exploratory and no packaged default was replaced")
        return report
