"""The world model's copy of the robot model and the recipe's schedule come from the task's own code and a run's cfg,
not copied tables (wm/schedule.py, wm/dls_hint.py, wm/exact_buffers.py). No Isaac, CPU only:
    python -m pytest scripts/wm/test_wm_limits.py -q
  - the arm command's solve bounds derived from a run cfg (schedule.arm_ik_cfg) equal the ones the run's goal pool
    recorded when it was built: PaperV2f (measured joint stops) and PaperV2d (the URDF's limits, the legacy defaults)
  - the arm action's posture clamp and target bounds follow the run cfg (measured stops inside the target envelope)
  - the schedule reproduces a curriculum state's goal set / widening / hip-roll drive share
  - joint order: the schema's own, else the legacy table
Skipped where the run dirs are not on this machine.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import _nosim  # noqa: F401,E402
import pytest  # noqa: E402
import torch  # noqa: E402

from locomanipulation_game.wm import schedule as S  # noqa: E402
from locomanipulation_game.wm.dls_hint import ArmIKCfg  # noqa: E402

V2F = "/home/max/wm_data/ckpts/paperv2f_57600"
V2D = "/home/max/wm_data/ckpts/paperv2d_57600"


def _need(*paths):
    for p in paths:
        if not os.path.exists(p):
            pytest.skip(f"needs {p}")


def test_solve_bounds_measured_match_pool():
    """PaperV2f trains on the measured stops: arm_ik_cfg's solve bounds == its goal pool's recorded ones (1e-5)."""
    _need(os.path.join(V2F, "params", "env.yaml"), os.path.join(V2F, "arm_goal_pool.pt"))
    cfg = S.load_env_yaml(os.path.join(V2F, "params", "env.yaml"))
    assert cfg.get("measured_joint_limits")
    pool = torch.load(os.path.join(V2F, "arm_goal_pool.pt"), map_location="cpu", weights_only=False)["settings"]
    ik = S.arm_ik_cfg(cfg)
    assert max(abs(a - b) for a, b in zip(ik["low"], pool["low"])) < 1e-5
    assert max(abs(a - b) for a, b in zip(ik["high"], pool["high"])) < 1e-5
    c = ArmIKCfg.from_env_cfg(cfg)
    assert len(c.posture_low) == 15 and all(lo < hi for lo, hi in zip(c.posture_low, c.posture_high))


def test_solve_bounds_legacy_match_defaults():
    """PaperV2d (before the measured stops): arm_ik_cfg reproduces ArmIKCfg's legacy defaults, the solve bounds
    (rounding of the pool cache's 6 digits) and the posture clamp (from the run's recorded target envelope)."""
    _need(os.path.join(V2D, "params", "env.yaml"))
    cfg = S.load_env_yaml(os.path.join(V2D, "params", "env.yaml"))
    assert not cfg.get("measured_joint_limits")
    ik, d = S.arm_ik_cfg(cfg), ArmIKCfg()
    for key in ("low", "high", "posture_low", "posture_high"):
        assert max(abs(a - b) for a, b in zip(ik[key], getattr(d, key))) < 1e-4, key
    assert abs(ik["torso_q"] - d.torso_q) < 1e-9 and ik["iters"] == d.iters and ik["damping"] == d.damping


def test_arm_bounds_inside_measured_envelope():
    """The arm action's target bounds on the measured stops sit at the run's recorded target envelope (joint_limits,
    golem_safety's measured rule), never outside the stops; the torque bound's gains come from the actuators."""
    _need(os.path.join(V2F, "params", "env.yaml"))
    cfg = S.load_env_yaml(os.path.join(V2F, "params", "env.yaml"))
    at = S.arm_target_cfg(cfg)
    stops = S._limits_module().load_stops()
    lim = cfg["actions"]["arm_pos"]["joint_limits"]
    for n, lo, hi in zip(at["names"], at["low"], at["high"]):
        assert stops[n][0] < lo < hi < stops[n][1], n
        if n in lim:
            assert abs(lo - max(lim[n][0], stops[n][0] - cfg["actions"]["arm_pos"]["target_margin"])) < 1e-6
    assert all(k > 0 for k in at["kp"]) and len(at["effort"]) == 15
    # the URDF's limits differ: the hard limits do come from the measured table here
    urdf = S.hard_joint_limits({}, at["names"])
    assert any(abs(u[0] - stops[n][0]) > 1e-3 for u, n in zip(urdf, at["names"]))


def test_schedule_reproduces_state():
    """Schedule from PaperV2f's run cfg and state_57600: before the gate (ramp 0), widening on at scale 0, goal set 0,
    the drive's rigid share fixed at rigid_prob (warm_start_rigid off), kernels 5/6; PaperV2d's: no widening."""
    _need(os.path.join(V2F, "params", "env.yaml"), os.path.join(V2F, "state_57600.pt"))
    sc = S.Schedule.from_run(V2F, os.path.join(V2F, "state_57600.pt"))
    st = sc.state(0)
    assert st["goal_ramp"] == 0.0 and st["torso_range_scale"] == 0.0 and st["goal_select_scale"] == 0.0
    assert st["goal_widen_scale"] == 0.0 and sc.widening is not None
    assert (st["lin_kernel_stage"], st["ang_kernel_stage"], st["arm_level"]) == (5, 6, 1)
    assert not sc.drive_warm_rigid and st["hip_roll_rigid_prob"] == sc.drive_rigid_prob
    # through the gate the goal set follows min(torso scale, widening's), the widening still at 0
    sc.goals_enabled, sc.enabled_at = True, 0
    assert sc.goal_select_scale(10 ** 9) == 0.0
    sc.widening.scale = 0.3
    assert abs(sc.goal_select_scale(10 ** 9) - 0.3) < 1e-9
    if os.path.exists(os.path.join(V2D, "params", "env.yaml")):
        sd = S.Schedule.from_run(V2D, os.path.join(V2D, "state_57600.pt") if os.path.exists(
            os.path.join(V2D, "state_57600.pt")) else None)
        assert sd.widening is None and sd.state(0)["goal_widen_scale"] is None


def test_joint_order_from_schema():
    from locomanipulation_game.wm.exact_buffers import ISAAC_JOINTS, joint_names, leg_cols
    from locomanipulation_game.wm.schema import Schema

    sch = Schema([], [], [], {}, [], {}, {}, [], {}, 0.01, 0.0, 0.0, meta={})
    assert joint_names(sch) == ISAAC_JOINTS
    rev = list(reversed(ISAAC_JOINTS))
    sch.meta["joint_names"] = rev
    assert leg_cols(sch)["left"][0] == rev.index("left_hip_yaw_joint")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
