"""Unit tests for evals/isaac/video_program.py (no simulator needed)."""

import math

import pytest

from evals.isaac import video_program as VP


def test_full_program_phase_order_and_exact_directions():
    segs = VP.build_program(legs=True, arms=True, limits=(0.5, 0.5, 1.0), random_cmds=4, still_arm_goals=5, seed=42)

    phases = []
    for s in segs:
        if not phases or phases[-1] != s.phase:
            phases.append(s.phase)
    assert phases == ["gantry", "walk", "arms_still", "walk_and_arms"]

    # Gantry phase lowers then releases with arms inactive
    gantry = [s for s in segs if s.phase == "gantry"]
    assert [s.name for s in gantry] == [
        "gantry: hang", "gantry: lowering", "gantry: settle", "gantry: release", "gantry: free standing",
    ]
    assert all(not s.arms_active and s.cmd == (0.0, 0.0, 0.0) for s in gantry)

    # Phase 2: exact 8 directions + turn left + turn right + 4 random commands, arms at rest
    walk_moves = [s for s in segs if s.phase == "walk" and not s.name.endswith(": stop")]
    expected_prefix = [
        "walk: forward", "walk: back", "walk: left", "walk: right",
        "walk: forward-left", "walk: forward-right", "walk: back-left", "walk: back-right",
        "walk: turn left", "walk: turn right",
    ]
    assert [s.name for s in walk_moves[:10]] == expected_prefix
    assert len(walk_moves) == 14
    assert all(not s.arms_active for s in segs if s.phase == "walk")

    # Verify sign of every direction and turn
    cmds = {s.name: s.cmd for s in walk_moves[:10]}
    assert cmds["walk: forward"][0] > 0 and cmds["walk: forward"][1] == 0
    assert cmds["walk: back"][0] < 0 and cmds["walk: back"][1] == 0
    assert cmds["walk: left"][1] > 0 and cmds["walk: left"][0] == 0
    assert cmds["walk: right"][1] < 0 and cmds["walk: right"][0] == 0
    assert cmds["walk: forward-left"][0] > 0 and cmds["walk: forward-left"][1] > 0
    assert cmds["walk: forward-right"][0] > 0 and cmds["walk: forward-right"][1] < 0
    assert cmds["walk: back-left"][0] < 0 and cmds["walk: back-left"][1] > 0
    assert cmds["walk: back-right"][0] < 0 and cmds["walk: back-right"][1] < 0
    assert cmds["walk: turn left"][2] > 0 and cmds["walk: turn right"][2] < 0

    # Random commands inside training box and non-trivial
    for s in walk_moves[10:]:
        vx, vy, wz = s.cmd
        assert -0.5 <= vx <= 0.5 and -0.5 <= vy <= 0.5 and -1.0 <= wz <= 1.0
        assert math.sqrt(vx * vx + vy * vy + (0.5 * wz) ** 2) >= 0.15

    # Phase 3: still while arms move
    still = [s for s in segs if s.phase == "arms_still"]
    assert len(still) == 5
    assert all(s.arms_active and s.cmd == (0.0, 0.0, 0.0) for s in still)

    # Phase 4: exact replay of phase 2 commands while arms move
    walk_all = [s for s in segs if s.phase == "walk"]
    replay_all = [s for s in segs if s.phase == "walk_and_arms"]
    assert len(walk_all) == len(replay_all)
    assert [s.cmd for s in walk_all] == [s.cmd for s in replay_all]
    assert [s.duration for s in walk_all] == [s.duration for s in replay_all]
    assert all(s.arms_active for s in replay_all)


def test_goal_steps_only_fire_during_arm_phases():
    segs = VP.build_program(legs=True, arms=True, random_cmds=2, still_arm_goals=3, arm_goal_s=4.0)
    dt = 0.01
    steps = VP.arm_goal_steps(segs, dt, arm_goal_s=4.0)
    assert len(steps) > 3
    for k in steps:
        seg = VP.segment_at(segs, k * dt)
        assert seg.arms_active and seg.phase in ("arms_still", "walk_and_arms")
    # Every arms_still goal start is included
    for s in segs:
        if s.phase == "arms_still":
            assert int(round(s.start / dt)) in steps


def test_single_agent_modes_and_timeline_continuity():
    legs_only = VP.build_program(legs=True, arms=False)
    assert {s.phase for s in legs_only} == {"gantry", "walk"}
    assert all(not s.arms_active for s in legs_only)

    arms_only = VP.build_program(legs=False, arms=True, still_arm_goals=4)
    assert {s.phase for s in arms_only} == {"arms_still"}
    assert len(arms_only) == 4 and all(s.arms_active for s in arms_only)

    # Contiguous timeline with no gaps
    full = VP.build_program(legs=True, arms=True)
    assert full[0].start == 0.0
    for a, b in zip(full, full[1:]):
        assert pytest.approx(a.end) == b.start
