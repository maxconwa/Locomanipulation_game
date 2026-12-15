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


def _imaginer(H, trunc, keep=False):
    from locomanipulation_game.wm.actors import build_agents
    from locomanipulation_game.wm.imagine import ImagineCfg, Imaginer
    from locomanipulation_game.wm.model import WorldModel
    from locomanipulation_game.wm.schedule import load_env_yaml, termination_cfg
    wm = WorldModel.load(WM, "cpu").eval()
    torch.manual_seed(0)
    agents = build_agents(wm.schema, 4, "cpu")
    env = load_env_yaml(os.path.join(RUN, "params", "env.yaml"))
    cfg = ImagineCfg(horizon=H, trunc=trunc, sample_actions=False, obs_noise=False, sensor_noise=False,
                     ckpt_steps=False)
    im = Imaginer(wm, agents, cfg, None, termination_cfg(env), env)
    if keep:
        im.keep_actions = []
    return im


WM = "/home/max/Locomanipulation_game_wm/logs/wm/v3_exact_long/model_best.pt"


def test_truncated_bptt_windows():
    """The BPTT windows: without the bootstrap, the windows' sum is the plain discounted, survival-weighted return
    (c_w x the in-window survival = the survival from the start); the gradient at step 0 comes from the first window
    only (the state and LSTM states are detached at each cut)."""
    _need(WM, os.path.join(V3, "chunk_0001.pt"), os.path.join(RUN, "params", "env.yaml"))
    c = torch.load(os.path.join(V3, "chunk_0001.pt"), mmap=True, map_location="cpu")
    s, o, xi = c["s"][5, :4].float(), c["o"][4, :4].float(), c["xi"][5, :4].float()
    out_full = _imaginer(6, 0).rollout(s, o, xi, boot_weight=0.0)
    out_win = _imaginer(6, 2).rollout(s, o, xi, boot_weight=0.0)
    for u in out_full["J"]:
        assert torch.allclose(out_full["J"][u], out_win["J"][u], atol=1e-5)
        assert torch.allclose(out_win["J"][u], out_win["J_noboot"][u], atol=1e-5)
    im = _imaginer(6, 2, keep=True)
    out = im.rollout(s, o, xi, boot_weight=0.0)
    sum(out["J"][u].sum() for u in out["J"]).backward()
    g_win = im.keep_actions[0].grad.clone()
    assert im.keep_actions[2].grad is not None  # the second window's first action gets its own window's gradient
    im2 = _imaginer(2, 0, keep=True)  # the first window alone
    out2 = im2.rollout(s, o, xi, boot_weight=0.0)
    sum(out2["J"][u].sum() for u in out2["J"]).backward()
    assert torch.allclose(g_win, im2.keep_actions[0].grad, atol=1e-5)


def test_flag_feedback_detached_by_default():
    """Imagination feeds the bool flags back as values only by default (Max: as the fit does): the next state's bool
    columns carry no gradient to the action, the continuous ones do; "state_reward" also detaches the heads' inputs."""
    _need(WM, os.path.join(V3, "chunk_0001.pt"), os.path.join(RUN, "params", "env.yaml"))
    from locomanipulation_game.wm.imagine import ImagineCfg
    assert ImagineCfg().detach_flags == "state"
    im = _imaginer(1, 0)
    c = torch.load(os.path.join(V3, "chunk_0001.pt"), mmap=True, map_location="cpu")
    s, xi = c["s"][5, :4].float(), c["xi"][5, :4].float()
    a = torch.zeros(4, im.wm.schema.action_dim, requires_grad=True)
    s1 = im.wm(s, a, xi, torch.zeros(4, im.wm.schema.exo_dim))["s_next"]
    cols = im.bool_cols
    s1d = s1.index_copy(-1, cols, s1[..., cols].detach())  # the rollout's feedback (Imaginer.rollout)
    g_b, = torch.autograd.grad(s1d[:, cols].sum(), a, allow_unused=True, retain_graph=True)
    assert g_b is None or g_b.abs().sum() == 0
    g_c, = torch.autograd.grad(s1d[:, 7:10].sum(), a)  # root linear velocity
    assert g_c.abs().sum() > 0
