"""
Maintain reviewed plain-language study names and a progressive learning path without relocating retained evidence.
"""

from __future__ import annotations

import hashlib
import json
import logging
from importlib.resources import files
from itertools import groupby
from pathlib import Path

from attrs import frozen

__all__ = ["StudyEntry", "study_catalog", "study_entry", "update_catalog_index", "refresh_default_context"]


@frozen
class StudyEntry:
    """
    Bind an existing evidence directory to an approachable reviewed name and learning-path position.

    Attributes:
        directory (str): Stable existing artifact directory, preserved for links and source receipts.
        title (str): Plain-language display name.
        question (str): Concrete question the study can address.
        category (str): Progressive group heading, from observation through advanced inference.
        order (int): Explicit learning-path order, independent of alphabetical filenames.
    """

    directory: str
    title: str
    question: str
    category: str
    order: int


_ENTRIES = (
    StudyEntry(
        "local-receptive-fields",
        "Compare local receptive fields",
        "Do overlapping learned Gaussian fields improve matched held-out forecasts?",
        "3. Learn to predict outcomes",
        194,
    ),
    StudyEntry(
        "default-model",
        "Inspect the exact current default",
        "Which weights and retained scores belong to the active checkpoint?",
        "3. Learn to predict outcomes",
        196,
    ),
    StudyEntry(
        "pipeline-latency-velocity",
        "Retain the earlier velocity-model timing",
        "How did the frozen four-input control process the same frames?",
        "4. Evaluate forecasts before decisions",
        229,
    ),
    StudyEntry("historical", "Follow one real ball drop", "What does one complete measured path look like?", "1. Start with motion", 10),
    StudyEntry(
        "development",
        "Explore a collection of real drops",
        "What changes from one independent drop to the next?",
        "1. Start with motion",
        20,
    ),
    StudyEntry(
        "distributions",
        "Bounce, speed and landing patterns",
        "Which motion and landing patterns recur across drops?",
        "1. Start with motion",
        30,
    ),
    StudyEntry(
        "synthetic", "Follow a simulated drop", "What can we check when the generating physics is known?", "1. Start with motion", 40
    ),
    StudyEntry(
        "synthetic-1000hz",
        "Look between recorded frames",
        "How does finer sampling expose motion hidden by a 60 Hz feed?",
        "1. Start with motion",
        50,
    ),
    StudyEntry(
        "physics",
        "Fit gravity and contact physics",
        "How well do simple physical assumptions reproduce measured motion?",
        "2. Understand the physics",
        60,
    ),
    StudyEntry(
        "launch-constrained",
        "Check for drift before the first bounce",
        "Is sideways launch drift observed or introduced by fitting?",
        "2. Understand the physics",
        70,
    ),
    StudyEntry("first-contact", "Study the first bounce", "What can a short collision window tell us?", "2. Understand the physics", 80),
    StudyEntry(
        "first-contact-restarted",
        "Replay one collision",
        "Does restarting just before contact improve a local fit?",
        "2. Understand the physics",
        90,
    ),
    StudyEntry(
        "corner-cases",
        "Inspect lower-corner visits",
        "What was observed when a ball entered a lower corner?",
        "2. Understand the physics",
        100,
    ),
    StudyEntry(
        "corner-thresholds",
        "Define a corner carefully",
        "How do location thresholds change reversal counts and decisions?",
        "2. Understand the physics",
        110,
    ),
    StudyEntry(
        "endpoint-likelihood",
        "Map position to landing likelihood",
        "How often does a simulated visit to a board region precede each landing?",
        "3. Learn to predict outcomes",
        120,
    ),
    StudyEntry(
        "features",
        "Compare motion inputs fairly",
        "Which causal inputs help when whole-drop partitions are held fixed?",
        "3. Learn to predict outcomes",
        180,
    ),
    StudyEntry(
        "minimal-nn",
        "Try the smallest neural models",
        "What can a few parameters do in classification and contact correction?",
        "3. Learn to predict outcomes",
        190,
    ),
    StudyEntry(
        "stochastic-replay",
        "Separate model error from future randomness",
        "How do full-state fresh-future limits compare with causal observed-input models?",
        "3. Learn to predict outcomes",
        195,
    ),
    StudyEntry(
        "pipeline-latency",
        "Trace receive-to-decision latency with preloaded weights",
        "Where do CPU, GPU, transfer and waiting time accumulate across the same processed frames?",
        "4. Evaluate forecasts before decisions",
        228,
    ),
    StudyEntry(
        "brier-replay",
        "Separate calibration from useful signal",
        "Where does probability forecast error come from?",
        "4. Evaluate forecasts before decisions",
        200,
    ),
    StudyEntry(
        "live-comparison",
        "Compare frozen models on fresh drops",
        "How do fixed methods perform on the same later live observations?",
        "4. Evaluate forecasts before decisions",
        210,
    ),
    StudyEntry(
        "staged-live-50",
        "Score first, then learn between batches",
        "Does updating between independent live batches improve the frozen incumbent?",
        "4. Evaluate forecasts before decisions",
        220,
    ),
    StudyEntry(
        "boundary-sensitivity",
        "Explore tiny launch differences",
        "How much can nearby initial states change outcomes and finite-time forecasts?",
        "5. Refine physical hypotheses",
        230,
    ),
    StudyEntry(
        "neural-runtime",
        "Measure neural inference on CPU and GPU",
        "How long does completed neural inference take separately from physical branch search?",
        "4. Evaluate forecasts before decisions",
        225,
    ),
    StudyEntry(
        "opportunity-edge",
        "Map prices, uncertainty and betting opportunity",
        "Where is the basic NN's quoted edge supported by independent calibration evidence?",
        "4. Evaluate forecasts before decisions",
        226,
    ),
    StudyEntry(
        "runtime-tuner",
        "Tune purchase controls from runtime starting points",
        "Does a secondary NN improve whole-bankroll growth after drawdown and downside penalties?",
        "4. Evaluate forecasts before decisions",
        227,
    ),
    StudyEntry(
        "nn-necessity",
        "Test whether learned contacts help",
        "Does a shared contact correction improve decisions over simple physics?",
        "5. Refine physical hypotheses",
        240,
    ),
    StudyEntry(
        "hybrid-contact",
        "Combine physics, history and learned contacts",
        "Do native contact reconstruction and deeper networks improve pre-close forecasts?",
        "5. Refine physical hypotheses",
        250,
    ),
    StudyEntry(
        "cascade-accuracy",
        "Compare decreasing classifier widths",
        "Does a 32-16-8-2 classifier change accuracy on the same held-out drops?",
        "3. Learn to predict outcomes",
        183,
    ),
    StudyEntry(
        "cascade-confirmation",
        "Confirm the cascade on fresh drops",
        "Does the frozen cascade improve probability error without reducing accuracy?",
        "4. Evaluate forecasts before decisions",
        215,
    ),
    StudyEntry(
        "cascade-weights",
        "Watch the cascade learn recorded drops",
        "How do connection weights and neuron biases change during training?",
        "3. Learn to predict outcomes",
        185,
    ),
    StudyEntry(
        "pin-row-accuracy",
        "Compare a pin-row-shaped classifier",
        "Does scaling hidden widths with the public pin rows change held-out accuracy?",
        "3. Learn to predict outcomes",
        184,
    ),
)
_START = "<!-- study-catalog start -->"
_END = "<!-- study-catalog end -->"


def refresh_default_context(root: Path, *, include_manual: bool = False) -> int:
    """
    Keep every study guide's current-default reference distinct from its original frozen measurements.

    Args:
        root (Path): Existing study root containing immediate-child README files.
        include_manual (bool): Explicitly admit a new managed notice in manual guides; False refreshes opted-in/generated guides only.

    Returns:
        int: Number of changed guides; plot bytes, scores and raw historical model identities remain untouched.

    Raises:
        ValueError: If a guide's managed context markers are malformed or its path is linked.
    """
    data = files("bouncemarket").joinpath("assets/default-model.json").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    payload = json.loads(data)
    start, end = "<!-- default-model-context start -->", "<!-- default-model-context end -->"
    count = 0
    for guide in sorted(root.glob("*/README.md")):
        if guide.is_symlink() or guide.parent.is_symlink():
            raise ValueError("Default context requires owned regular study guides")
        content = guide.read_text(encoding="utf-8")
        if start not in content and not include_manual and "<!-- Generated study index. -->" not in content:
            continue
        block = (
            f"{start}\n\nCurrent default: position MLP, seed {payload['seed']}, "
            f"SHA-256 `{digest}`.\n"
            "See the [current checkpoint and plots](../default-model/README.md) and [operational model contract](../../docs/auto-bet.md).\n"
            "Earlier figures retain their original frozen models, cohorts and measurement dates.\n\n"
            f"{end}"
        )
        if start in content or end in content:
            if content.count(start) != 1 or content.count(end) != 1 or content.index(start) >= content.index(end):
                raise ValueError("Default context requires one ordered pair of ownership markers")
            updated = content[: content.index(start)] + block + content[content.index(end) + len(end) :]
        else:
            title_end = content.index("\n")
            updated = content[:title_end] + "\n\n" + block + content[title_end:]
        if updated != content:
            guide.write_text(updated, encoding="utf-8")
            count += 1
    logging.info("Refreshed current-default context in %d study guides without relabeling historical measurements", count)
    return count


def study_entry(directory: str) -> StudyEntry:
    """
    Resolve an explicit reviewed name while keeping unclassified evidence visible without guessing its purpose.

    Args:
        directory (str): Existing immediate-child study directory name.

    Returns:
        StudyEntry: Reviewed entry or a clearly unclassified fallback, sorted after the learning path.
    """
    return next(
        (entry for entry in _ENTRIES if entry.directory == directory),
        StudyEntry(
            directory,
            directory.replace("-", " ").capitalize(),
            "Retained evidence awaiting a reviewed learning-path description.",
            "Other retained studies",
            1000,
        ),
    )


def study_catalog(root: Path) -> tuple[StudyEntry, ...]:
    """
    List every owned immediate-child study in progressive conceptual order without changing its files.

    Args:
        root (Path): Existing study root.

    Returns:
        tuple[StudyEntry, ...]: Complete reviewed-first catalog with unknown directories retained at the end.
    """
    return tuple(
        sorted(
            (study_entry(path.name) for path in root.iterdir() if path.is_dir() and not path.is_symlink()),
            key=lambda entry: (entry.order, entry.directory),
        )
    )


def update_catalog_index(root: Path) -> bool:
    """
    Refresh only the explicitly owned learning-path block in a manually maintained root guide.

    Args:
        root (Path): Study root with an existing README and both catalog markers.

    Returns:
        bool: True if the catalog changed; False when the manual guide has not opted in or is already current.

    Raises:
        ValueError: If markers are duplicated, incomplete or out of order, or the index is symlinked.
    """
    path = root / "README.md"
    if path.is_symlink():
        raise ValueError("The study catalog must be a regular owned README")
    if not path.is_file():
        return False
    content = path.read_text(encoding="utf-8")
    if _START not in content and _END not in content:
        return False
    if content.count(_START) != 1 or content.count(_END) != 1 or content.index(_START) >= content.index(_END):
        raise ValueError("The study guide requires one ordered pair of catalog ownership markers")
    lines: list[str] = []
    for category, entries in groupby(study_catalog(root), key=lambda entry: entry.category):
        if lines:
            lines.append("")
        rows = [("Study", "Question"), *((f"[{entry.title}]({entry.directory}/README.md)", entry.question) for entry in entries)]
        widths = tuple(max(len(row[index]) for row in rows) for index in (0, 1))
        lines.extend((f"### {category}", ""))
        for index, row in enumerate(rows):
            lines.append("| " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)) + " |")
            if index == 0:
                lines.append("| " + " | ".join("-" * width for width in widths) + " |")
    replacement = _START + "\n\n" + "\n".join(lines).rstrip() + "\n\n" + _END
    start, end = content.index(_START), content.index(_END) + len(_END)
    updated = content[:start] + replacement + content[end:]
    if updated == content:
        return False
    path.write_text(updated, encoding="utf-8")
    logging.info("Refreshed the progressive study catalog without moving retained evidence")
    return True
