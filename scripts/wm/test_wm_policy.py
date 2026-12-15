"""Tests of phase 2's CPU-side pieces (no Isaac): the schedule adapter against PaperV2d's run cfg and curriculum state,
the termination parameters from the cfg, the schema remap, the obs noise. Skipped where the run / data are absent.

    python -m pytest scripts/wm/test_wm_policy.py -q
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import _nosim  # noqa: F401,E402

import pytest  # noqa: E402
import torch  # noqa: E402

RUN = "/home/max/wm_data/ckpts/paperv2d_57600"
V3, PV2 = "/home/max/wm_data/phase1_noiseoff_v3", "/home/max/wm_data/phase1_policy_v2"


def _need(*paths):
    for p in paths:
        if not os.path.exists(p):
            pytest.skip(f"needs {p}")


def test_schedule_from_paperv2d_state():
    _need(os.path.join(RUN, "params", "env.yaml"), os.path.join(RUN, "state_57600.pt"))
    from locomanipulation_game.wm.schedule import Schedule, termination_cfg
    s = Schedule.from_run(RUN, os.path.join(RUN, "state_57600.pt"))
    st = s.state(0)
    assert (st["lin_kernel_stage"], st["ang_kernel_stage"]) == (5, 6)
    assert st["arm_goals_enabled"] is False and st["arm_level"] == 1
    assert st["action_accel_scale"] == 0.0 and st["goal_ramp"] == 0.0 and st["frozen"] == ["arms"]
    assert st["lin_vel_std"] == 0.15 and st["ang_vel_std"] == 0.2
    assert termination_cfg(s.cfg) == {"max_roll": 0.8, "max_pitch": 1.0}
    good = dict(turn_sense=0.95, cos=0.9, ang_err=0.1, lin_err=0.1)
    assert not s.sport_check(good, 100) and not s.sport_check(good, 200)
    assert s.sport_check(good, 300) and s.frozen() == []  # 3 checks in a row: the gate opens
    assert s.goal_ramp(300 + s.ramp_steps // 2) == 0.5 and s.action_accel_scale(300 + s.accel_steps) == 1.0
    s.add_kernel_segments("lin", hits=15000, judged=20000)  # 0.75 >= promote: stage 6
    assert s.lin_stage == 6


def test_remap_raises_on_mismatch():
    _need(os.path.join(V3, "schema.json"), os.path.join(PV2, "schema.json"))
    from locomanipulation_game.wm.remap import remap_index
    from locomanipulation_game.wm.schema import Schema
    a = Schema.from_json(open(os.path.join(V3, "schema.json")).read())
    b = Schema.from_json(open(os.path.join(PV2, "schema.json")).read())
    idx = remap_index(a, b)
    assert len(idx["s"]) == a.state_dim and sorted(idx["s"].tolist()) == list(range(b.state_dim))
    b.state_groups = b.state_groups[:-1]
    with pytest.raises(KeyError):
        remap_index(a, b)


def test_obs_noise_terms():
    _need(os.path.join(V3, "schema.json"))
    from locomanipulation_game.wm.imagine import ObsNoise
    meta = json.load(open(os.path.join(V3, "schema.json")))["meta"]["obs_noise"]
    n = ObsNoise(meta)
    assert len(n.terms) == 4
    o = torch.zeros(64, 353, requires_grad=True)
    y = n(o)
    assert (y - o).abs()[:, 23:50].max() <= 0.003 + 1e-6 and (y - o)[:, :23].abs().max() == 0
    y.sum().backward()
    assert torch.all(o.grad == 1)


def test_sensor_noise():
    _need(os.path.join(V3, "schema.json"), os.path.join(RUN, "params", "env.yaml"))
    from locomanipulation_game.wm.imagine import SensorNoise
    from locomanipulation_game.wm.schedule import load_env_yaml
    meta = json.load(open(os.path.join(V3, "schema.json")))["meta"]["obs_noise"]
    env = load_env_yaml(os.path.join(RUN, "params", "env.yaml"))
    sn = SensorNoise(meta, env["sim"]["dt"], env["decimation"], 0.01, None)
    assert sn.gyro == [0, 94] and sn.grav == [3, 97] and sn.jpos == [23, 117]
    assert abs(sn.enc_amp[4] - 0.04) < 1e-6 and abs(sn.enc_amp[0] - 0.02) < 1e-6  # left ankle pitch, left hip yaw
    sn.start(256)
    o = torch.zeros(256, 353)
    o[:, 5] = o[:, 99] = -1.0  # gravity straight down in both actors' projected_gravity
    for _ in range(50):
        y = sn(o, torch.zeros(256, 10))
    g = y[:, 0:3]
    assert torch.equal(y[:, 0:3], y[:, 94:97]) and g.abs().mean() > 1e-3 and g.abs().max() < 0.1  # same IMU, small
    tilt = torch.acos((-y[:, 5]).clamp(-1, 1)) * 180 / 3.14159
    assert tilt.max() < 2.0 and tilt.mean() > 0.05  # ~1 deg bias plus 0.05 deg noise
    enc = y[:, 23:35]
    assert enc.abs().max() <= 0.04 + 1e-6 and enc[:, 4].abs().max() > 0.02 and torch.all(y[:, 213:] == 0)
