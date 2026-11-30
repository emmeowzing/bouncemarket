"""
Verify exact mechanical continuation and one-contact uniform coupling on independent toy source.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from attrs import evolve
from bouncemarket_collector.exceptions import ReplayError
from bouncemarket_collector.generation import GenerationSettings, launch_inputs
from bouncemarket_collector.replay import (
    PerturbedDraws,
    PhysicsState,
    continuation_draws,
    simulate_state,
    state_at_frame,
    verify_launch,
)

from tests.replay_support import replay_source


def test_complete_parent_replay_and_cache_preserve_source_and_draw_ownership(tmp_path: Path) -> None:
    """
    Complete every stochastic/control component and retain it without rerunning cached physics.

    Args:
        tmp_path (Path): Exclusive toy source and mechanical-cache roots.

    Returns:
        None: Repeated worker results match exactly, cache paging is read-only, and conflicting evidence is rejected.
    """
    from bouncemarket.learning.fingerprints import motion_fingerprint
    from bouncemarket.studies.stochastic.cache import ReplayCache, cache_inventory
    from bouncemarket.studies.stochastic.records import ReplaySettings
    from bouncemarket.studies.stochastic.simulation import ReplayTask, simulate_parent
    from bouncemarket_collector.generation import generate_drop

    source = tmp_path / "source"
    definition = replay_source(source)
    generation = GenerationSettings()
    original = generate_drop(source, generation, 1, definition)
    assert original.complete
    task = ReplayTask(original.round_id, motion_fingerprint(original), original.outcome == "right", len(original.samples))
    settings = ReplaySettings(
        checkpoints=(0.1, 0.5, 0.9), snapshot_drops=1, replays=4, contact_pairs=2, seeds=(7,), epochs=1, bootstrap_samples=100
    )
    result = simulate_parent(source, definition, generation, settings, task)
    assert result == simulate_parent(source, definition, generation, evolve(settings, workers=2), task)
    assert len(result.snapshots) == len(settings.checkpoints)
    assert all(item.future_noise_off_equal for item in result.snapshots)
    assert all(item.exact_equal for item in result.noise_off)
    assert all(len(item.future_outcomes) == 4 and len(item.contact_pairs) == 6 for item in result.snapshots)
    root = tmp_path / "cache"
    with ReplayCache(root, {"source": definition.revision}, settings) as stored:
        assert stored.load(task) is None
        stored.save(task, result)
        stored.save(task, result)
        assert stored.load(task) == result
        with pytest.raises(ValueError, match="already owned"):
            with ReplayCache(root, {"source": definition.revision}, settings):
                pytest.fail("Conflicting ownership must not be admitted")
        scope = stored.scope
    inventory = cache_inventory(root, scope, prefix="generated-", limit=1)
    assert inventory["matching_parents"] == 1
    with ReplayCache(root, {"source": definition.revision}, settings) as stored:
        with pytest.raises(ValueError, match="differs"):
            stored.load(evolve(task, motion_sha256="0" * 64))


@pytest.mark.parametrize("seed", [7, 19, 43])
@pytest.mark.parametrize("nudge", [0.0, 0.003])
def test_exact_original_and_resumed_full_state_suffixes(tmp_path: Path, seed: int, nudge: float) -> None:
    """
    Preserve every arithmetic state, observation phase and future draw across a snapshot boundary.

    Args:
        tmp_path (Path): Exclusive toy source cache.
        seed (int): Explicit independent original launch seed.
        nudge (float): Noise-on or deterministic control setting.

    Returns:
        None: Original frames, resumed suffixes, landing, contacts and terminal state agree exactly.
    """
    definition = replay_source(tmp_path)
    settings = GenerationSettings(seed=seed, nudge=nudge)
    launch = launch_inputs(settings, 0, 400.0)
    trace = verify_launch(tmp_path, definition, settings, launch)
    for frame in (1, len(trace.frames) // 2, len(trace.frames) - 2):
        state = state_at_frame(trace, frame, definition)
        resumed = simulate_state(tmp_path, definition, settings, state, continuation_draws(trace, state, launch.nudge_seed))
        assert resumed.frames == trace.frames[frame:]
        assert resumed.outcome == trace.outcome
        assert resumed.terminal == trace.terminal
        assert resumed.contacts == tuple(contact for contact in trace.contacts if contact.step > state.step)
        omitted = simulate_state(
            tmp_path, definition, settings, state, continuation_draws(trace, state, launch.nudge_seed), retain_frames=False
        )
        assert omitted.frames == () and omitted.terminal == trace.terminal and omitted.contacts == resumed.contacts


def test_exactly_one_draw_changes_and_all_later_indices_remain_matched() -> None:
    """
    Hold every common-random-number input fixed except the explicitly selected intervention.

    Returns:
        None: Every unselected uniform equals the base stream and private generators do not change global state.
    """
    before = random.getstate()
    for contact in (1, 2, 3):
        baseline = random.Random(71)
        changed = PerturbedDraws(71, contact, 0.125)
        for index in range(1, 21):
            expected = baseline.random()
            assert changed.random() == (0.125 if index == contact else expected)
    assert random.getstate() == before
    with pytest.raises(ReplayError, match="positive contact"):
        PerturbedDraws(1, 0, 0.5)
    with pytest.raises(ReplayError, match="uniform"):
        PerturbedDraws(1, 1, float("nan"))


def test_source_phase_draw_and_step_budgets_fail_explicitly(tmp_path: Path) -> None:
    """
    Refuse unsupported states and retain failures instead of converting them to landing outcomes.

    Args:
        tmp_path (Path): Exclusive toy solver cache.

    Returns:
        None: Invalid state, phase, source and integration budgets produce bounded domain diagnostics.
    """
    definition = replay_source(tmp_path)
    settings = GenerationSettings()
    state = PhysicsState(200, 0, 0, 0, 0)
    with pytest.raises(ReplayError, match="finite mechanical"):
        PhysicsState(float("nan"), 0, 0, 0, 0)
    with pytest.raises(ReplayError, match="served-frame phase"):
        simulate_state(tmp_path, definition, settings, evolve(state, step=1), random.Random(7))
    with pytest.raises(ReplayError, match="step budget"):
        simulate_state(tmp_path, definition, settings, state, random.Random(7), step_limit=1)
    with pytest.raises(ReplayError, match="positive integral"):
        simulate_state(tmp_path, evolve(definition, served_hz=0), settings, state, random.Random(7))
    (tmp_path / "physics.py").write_text("unreviewed source")
    with pytest.raises(ValueError, match="digest"):
        verify_launch(tmp_path, definition, settings, launch_inputs(settings, 1, 400))
