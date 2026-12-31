"""Unit tests for evals/isaac/metrics.py and evals/isaac/gantry_stress.py (CPU only)."""

import math

import numpy as np
import pytest

from evals.isaac import gantry_stress as GS
from evals.isaac import metrics as M


def test_lower_body_tracker_metrics_and_fall_reset():
    dt = 0.01
    tr = M.LowerBodyTracker(num_envs=4, dt=dt, stride_s=0.1, settle_s=0.1)
    # Env 0: perfect forward walk (+0.4, 0, 0)
    # Env 1: +0.1 m/s linear bias forward
    # Env 2: standing still with 0.02 m/s drift
    # Env 3: turning left (+0.6 rad/s) cleanly, then falls on last step
    cmd = np.array([
        [0.4, 0.0, 0.0],
        [0.4, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.6],
    ])
    vel = np.array([
        [0.4, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.02, 0.0, 0.0],
        [0.0, 0.0, 0.5],
    ])
    for k in range(30):
        fell = np.array([False, False, False, k == 29])
        estop = np.array([False, k == 15, False, False])
        tr.step(cmd, vel, fell=fell, estop=estop, estop_legs=estop, estop_arms=np.zeros(4, bool))

    s = tr.summary()
    assert s["samples"] > 0
    assert s["direction_cos"] == pytest.approx(1.0, abs=1e-6)
    assert s["turn_sense"] == pytest.approx(1.0, abs=1e-6)
    assert s["lin_vel_err_walk_mean_mps"] == pytest.approx(0.05, abs=1e-6)
    assert s["stand_speed_mps"] == pytest.approx(0.02, abs=1e-6)
    assert s["falls"] == 1 and s["fall_rate"] == pytest.approx(0.25)
    assert s["estop_rate"] == pytest.approx(0.25) and s["estop_legs_rate"] == pytest.approx(0.25)

    # new_segment() must clear stale command/velocity buffers so opposite commands never mix or trigger stand_speed
    tr2 = M.LowerBodyTracker(num_envs=1, dt=0.01, stride_s=0.1, settle_s=0.1)
    for _ in range(20):
        tr2.step(np.array([[0.5, 0.0, 0.0]]), np.array([[0.5, 0.0, 0.0]]), fell=np.array([False]), estop=np.array([False]))
    tr2.new_segment()
    for _ in range(20):
        tr2.step(np.array([[-0.5, 0.0, 0.0]]), np.array([[-0.5, 0.0, 0.0]]), fell=np.array([False]), estop=np.array([False]))
    s2 = tr2.summary()
    assert s2["lin_vel_err_mean_mps"] == pytest.approx(0.0, abs=1e-6)
    assert math.isnan(s2["stand_speed_mps"])


def test_arm_goal_tracker_reach_crouch_and_fall_exclusion():
    dt = 0.02
    tr = M.ArmGoalTracker(num_envs=3, dt=dt, hold_s=0.2, end_window_s=0.2, stance_height=0.98)
    # Env 0: in-reach goal, settles cleanly to 4 mm / 2 deg -> reaches 50mm, 15mm, 5mm
    # Env 1: crouch goal (z_offset=-0.20 -> target_z=0.78), settles to 12 mm / 4 deg with pelvis at 0.80 (2 cm err)
    # Env 2: in-reach goal, falls halfway -> must count as NOT reached and excluded from error mean
    tr.start_goals(
        active=np.array([True, True, True]),
        needs_legs=np.array([False, True, False]),
        z_offset_m=np.array([0.0, -0.20, 0.0]),
    )
    for k in range(30):
        pos = np.array([
            [0.004, 0.004],
            [0.012, 0.012],
            [0.001, 0.001],  # tiny error before falling
        ])
        rot = np.radians([[2.0, 2.0], [4.0, 4.0], [1.0, 1.0]])
        pz = np.array([0.98, 0.80, 0.98])
        fell = np.array([False, False, k == 15])
        estop_a = np.array([False, k == 10, False])
        estop_l = np.array([k == 5, False, False])
        tr.step(pos, rot, pz, fell=fell, estop=estop_a | estop_l, estop_arms=estop_a, estop_legs=estop_l)
    tr.finish_goals()

    s = tr.summary()
    assert s["goals"] == 3 and s["falls"] == 1
    assert s["fall_rate"] == pytest.approx(1.0 / 3.0)
    assert s["estop_rate"] == pytest.approx(2.0 / 3.0)
    assert s["estop_arms_rate"] == pytest.approx(1.0 / 3.0)
    assert s["estop_legs_rate"] == pytest.approx(1.0 / 3.0)
    # Env 2 fell so cannot count toward any reach rate
    assert s["reached_50mm_20deg"] == pytest.approx(2.0 / 3.0)
    assert s["reached_15mm_01rad"] == pytest.approx(2.0 / 3.0)
    assert s["reached_5mm_5deg"] == pytest.approx(1.0 / 3.0)
    # Mean error only averages non-fallen envs 0 (4 mm) and 1 (12 mm) -> 8 mm
    assert s["end_pos_err_mean_mm"] == pytest.approx(8.0, abs=1e-6)
    assert s["in_reach"]["goals"] == 2 and s["crouch"]["goals"] == 1
    assert s["crouch"]["crouch_height_err_mean_cm"] == pytest.approx(2.0, abs=1e-6)


def test_gantry_stress_tracker_pass_and_fail_conditions():
    dt = 0.1
    # Passing scenario: airborne e-stop before foot contact is ignored; post-release stays level
    tr_ok = M.GantryStressTracker(num_envs=2, dt=dt, stance_height=0.98, settle_after_release_s=1.0)
    for k in range(30):
        share = np.array([1.0, 1.0]) if k < 5 else np.array([0.0, 0.0])
        foot_fz = np.zeros((2, 2)) if k < 5 else np.full((2, 2), 350.0)
        estop = np.array([k == 2, False])  # airborne before contact -> not gated
        pos = np.array([[0.0, 0.0, 0.98], [0.01, 0.0, 0.97]])
        tr_ok.step(share, pos, np.radians([1.0, -1.0]), np.radians([1.5, -1.5]), foot_fz,
                   fell=np.zeros(2, bool), estop=estop)
    s_ok = tr_ok.summary()
    assert s_ok["passed"] is True
    assert s_ok["estop_rate"] == 0.0
    assert s_ok["pitch_p95_deg"] == pytest.approx(1.5, abs=1e-6)

    # Failing scenario: e-stop after foot contact + excessive pitch
    tr_bad = M.GantryStressTracker(num_envs=2, dt=dt, stance_height=0.98, settle_after_release_s=1.0)
    for k in range(30):
        share = np.array([0.0, 0.0])
        foot_fz = np.full((2, 2), 350.0)
        estop = np.array([k == 10, False])
        pos = np.array([[0.0, 0.0, 0.98], [0.0, 0.0, 0.98]])
        tr_bad.step(share, pos, np.zeros(2), np.radians([8.0, 8.0]), foot_fz,
                    fell=np.zeros(2, bool), estop=estop)
    s_bad = tr_bad.summary()
    assert s_bad["passed"] is False
    assert s_bad["estop_rate"] == pytest.approx(0.5)
    assert s_bad["pitch_p95_deg"] == pytest.approx(8.0, abs=1e-6)


def test_gantry_scenario_specs_and_markdown_formatting():
    base_params = {
        "prob": 1 / 3, "hung_prob": 0.25, "partial_prob": 0.35,
        "joint_ranges": {".*_knee_joint": (-0.1, 0.2)},
    }
    specs = GS.scenario_specs(base_params)
    assert [s[0] for s in specs] == [
        "nominal_lower_release", "perturbed_lower_release", "partial_engage",
    ]
    assert all(dur > 0 and p["prob"] == 1.0 for _, dur, p in specs)

    # Format full report to Markdown without errors
    report = {
        "meta": {"task": "LocoManip-Marl-Paper-v0", "engine": "physx", "seed": 42, "legs_checkpoint": "a.pt", "arms_checkpoint": "a.pt"},
        "gantry_stress": {"passed": True, "scenarios": {
            "nominal_lower_release": {
                "num_envs": 16, "passed": True, "falls": 0, "fall_rate": 0.0, "estop_rate": 0.0,
                "pitch_p95_deg": 1.2, "roll_p95_deg": 0.9, "height_err_mean_cm": 0.5,
                "drift_p95_cm": 2.1, "peak_foot_force_p95_n": 420.0,
            }
        }},
        "legs_arms_home": {
            "lin_vel_err_mean_mps": 0.06, "lin_vel_err_walk_mean_mps": 0.07, "ang_vel_err_mean_rads": 0.08,
            "direction_cos": 0.94, "turn_sense": 0.98, "stand_speed_mps": 0.01, "fall_rate": 0.0, "estop_rate": 0.0,
        },
        "arms_legs_still": {
            "goals": 100, "end_pos_err_mean_mm": 6.5, "end_pos_err_median_mm": 4.2, "end_rot_err_mean_deg": 2.1,
            "end_rot_err_median_deg": 1.6, "reached_50mm_20deg": 0.98, "reached_15mm_01rad": 0.91,
            "reached_5mm_5deg": 0.65, "time_to_15mm_mean_s": 0.85, "jitter_mean_mm": 0.4,
            "crouch_height_err_mean_cm": 1.8, "fall_rate": 0.0, "estop_rate": 0.0,
            "in_reach": {"goals": 60, "end_pos_err_mean_mm": 5.0, "reached_15mm_01rad": 0.95},
            "crouch": {"goals": 40, "end_pos_err_mean_mm": 8.8, "reached_15mm_01rad": 0.85, "crouch_height_err_mean_cm": 1.8},
        },
        "walk_and_arms": {
            "legs": {
                "lin_vel_err_mean_mps": 0.08, "lin_vel_err_walk_mean_mps": 0.09, "ang_vel_err_mean_rads": 0.10,
                "direction_cos": 0.91, "turn_sense": 0.96, "stand_speed_mps": math.nan, "fall_rate": 0.01,
                "estop_rate": 0.50, "estop_legs_rate": 0.02, "estop_arms_rate": 0.48,
            },
            "arms": {
                "goals": 100, "end_pos_err_mean_mm": 14.0, "end_pos_err_median_mm": 10.5, "end_rot_err_mean_deg": 4.2,
                "end_rot_err_median_deg": 3.5, "reached_50mm_20deg": 0.92, "reached_15mm_01rad": 0.72,
                "reached_5mm_5deg": 0.30, "time_to_15mm_mean_s": 1.35, "jitter_mean_mm": 1.2,
                "crouch_height_err_mean_cm": 3.4, "fall_rate": 0.01,
                "estop_rate": 0.20, "estop_arms_rate": 0.03, "estop_legs_rate": 0.17,
                "in_reach": {"goals": 60, "end_pos_err_mean_mm": 11.0, "reached_15mm_01rad": 0.80},
                "crouch": {"goals": 40, "end_pos_err_mean_mm": 18.5, "reached_15mm_01rad": 0.60, "crouch_height_err_mean_cm": 3.4},
            },
        },
    }
    md = M.format_markdown(report)
    assert "Gantry Release Stress Test — **PASS**" in md
    assert "Arms at Home" in md and "Arms Moving" in md
    assert "Legs Still" in md and "Legs Walking" in md
    assert "GOLEM e-stop rate (legs, per env) | 0.0% | 2.0%" in md
    assert "GOLEM e-stop rate (arms, per goal) | 0.0% | 3.0%" in md
    assert "+0.020" in md and "+7.5" in md


def test_push_level_tracker_and_sweep_95_threshold():
    # 4098 envs distributed evenly across all directions
    n = 4098
    angles = np.linspace(-math.pi, math.pi, n, endpoint=False)
    start_xy = np.zeros((n, 2))

    # Level 1: 10 N -> 100% survival
    t10 = M.PushLevelTracker(n, 10.0, angles, start_xy)
    t10.step(np.full((n, 2), 0.05), np.radians(np.full(n, 1.0)), np.radians(np.full(n, 2.0)),
             fell=np.zeros(n, bool), estop=np.zeros(n, bool))
    s10 = t10.summary(min_survival=0.95)
    assert s10["passed"] is True and s10["survival_rate"] == pytest.approx(1.0)

    # Level 2: 20 N -> 96% survival (160 falls, all backward) -> still passes >= 95%
    t20 = M.PushLevelTracker(n, 20.0, angles, start_xy)
    back_idx = np.flatnonzero(np.abs(angles) >= 3.0 * math.pi / 4.0)
    fell20 = np.zeros(n, bool)
    fell20[back_idx[:160]] = True
    t20.step(np.full((n, 2), 0.12), np.radians(np.full(n, 2.0)), np.radians(np.full(n, 4.0)),
             fell=fell20, estop=np.zeros(n, bool))
    s20 = t20.summary(min_survival=0.95)
    assert s20["passed"] is True and s20["weakest_dir"] == "back"

    # Level 3: 30 N -> 90% survival (410 falls) -> fails < 95%
    t30 = M.PushLevelTracker(n, 30.0, angles, start_xy)
    fell30 = np.zeros(n, bool)
    fell30[:410] = True
    t30.step(np.full((n, 2), 0.20), np.radians(np.full(n, 3.0)), np.radians(np.full(n, 6.0)),
             fell=fell30, estop=np.zeros(n, bool))
    s30 = t30.summary(min_survival=0.95)
    assert s30["passed"] is False

    # Pre-push valid_mask exclusion: 10 pre-settled falls excluded from denominator
    valid = np.ones(n, dtype=bool)
    valid[:10] = False
    t_pre = M.PushLevelTracker(n, 10.0, angles, start_xy, valid_mask=valid)
    fell_pre = np.zeros(n, bool)
    fell_pre[:10] = True  # only invalid envs fell -> 100% survival among valid envs
    t_pre.step(np.zeros((n, 2)), np.zeros(n), np.zeros(n), fell=fell_pre, estop=np.zeros(n, bool))
    s_pre = t_pre.summary(min_survival=0.95)
    assert s_pre["num_envs"] == n - 10 and s_pre["pre_push_falls"] == 10
    assert s_pre["falls"] == 0 and s_pre["survival_rate"] == pytest.approx(1.0)

    sweep = M.summarize_push_sweep([s10, s20, s30], min_survival=0.95, force_step_n=10.0, push_s=0.25)
    assert sweep["max_survivable_force_n"] == 20.0
    md = M.format_markdown({"meta": {"task": "LocoManip-Marl-Paper-v0"}, "push_test": sweep})
    assert "Max force with ≥ 95% survival:** **20 N**" in md
    assert "| 30 | **FAIL**" in md
