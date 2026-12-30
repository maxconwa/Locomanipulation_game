"""steady.py: off, the task is the same; on, each option draws what it says, and a long stand keeps its first hand goals to the end."""
import copy
import os
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest
import torch

from locomanipulation_mjx import config, model, randomize, resets, sensors, steady
from locomanipulation_mjx.env import Env
from locomanipulation_mjx.shared import REPO

CFG = config.load(100)


def test_off_is_the_task():
    assert not config.differences(CFG, steady.apply(copy.deepcopy(CFG)))


def test_ranges_only_widen_and_wrong_ones_are_refused():
    c = steady.apply(copy.deepcopy(CFG), pitch_bias=1.5, imu_lag=0.03, delay=(1, 5), sway_cost=4.0)
    assert c["lowstate_imu"]["quat_bias_deg"]["pitch"] == [-1.5, 1.5] and c["lowstate_imu"]["quat_bias_deg"]["roll"] == [-1.0, 1.0]
    assert c["lowstate_imu"]["quat_lag_s"] == [0.0, 0.03] and c["action_delay_range"] == [1, 5]
    assert c["rewards"]["legs"]["ang_vel_xy_standing"]["weight"] == 4.0 * CFG["rewards"]["legs"]["ang_vel_xy_standing"]["weight"]
    assert config.differences(CFG, steady.apply(copy.deepcopy(CFG), tremble_cost=4.0)) and steady.apply(copy.deepcopy(CFG), tremble_cost=4.0)["rewards"]["legs"]["standing_action_rate"]["weight"] == 4.0 * CFG["rewards"]["legs"]["standing_action_rate"]["weight"]
    assert steady.apply(copy.deepcopy(CFG), pitch_bias=0.5)["lowstate_imu"]["quat_bias_deg"]["pitch"] == [-1.0, 1.0]
    for wrong in (dict(ankle_friction=(3, 1)), dict(long_stands=1.5)):
        with pytest.raises(ValueError):
            steady.apply(copy.deepcopy(CFG), **wrong)


def test_startup_draws():
    m = model.training_spec(CFG, soles="block").compile()
    before, old = randomize.startup(CFG, m, 200, seed=0)
    c = steady.apply(copy.deepcopy(CFG), ankle_friction=(1.0, 6.0), contact_tc=(0.02, 0.08))
    after, new = randomize.startup(c, m, 200, seed=0)
    dof = [m.joint(f"{s}_ankle_pitch_joint").dofadr[0] for s in ("left", "right")]
    ratio = after["dof_frictionloss"][:, dof] / before["dof_frictionloss"][:, dof]
    assert np.allclose(ratio[:, 0], ratio[:, 1]) and 1.0 <= ratio.min() < 1.2 and 5.8 < ratio.max() <= 6.0
    rest = np.setdiff1d(np.arange(m.nv), dof)
    assert (after["dof_frictionloss"][:, rest] == before["dof_frictionloss"][:, rest]).all() and (after["body_mass"] == before["body_mass"]).all() and (old["friction"] == new["friction"]).all()
    feet = np.array([m.body(b).name.endswith("ankle_roll_link") for b in m.geom_bodyid])
    tc = after["geom_solref"][:, feet, 0]
    assert (tc == tc[:, :1]).all() and 0.02 <= tc.min() < 0.022 and 0.078 < tc.max() <= 0.08 and (after["geom_solref"][:, ~feet] == m.geom_solref[~feet]).all()
    assert "geom_solref" not in before


def test_a_long_stand_keeps_its_first_goals():
    pools = [Path(os.environ["LMG_GOAL_POOL"])] if "LMG_GOAL_POOL" in os.environ else sorted(REPO.glob("logs/skrl/locomanip_marl/PPO-*/arm_goal_pool.pt"))
    if not pools:
        pytest.skip("no arm goal pool")
    c = steady.apply(copy.deepcopy(CFG), long_stands=1.0, contact_tc=(0.02, 0.08))
    c["commands"]["base_velocity"]["rel_standing_envs"], c["events"]["prepose"]["params"]["prob"] = 1.0, 0.0
    env = Env(torch.load(pools[-1], map_location="cpu", weights_only=False), 4, seed=0, slots=4, cfg=c, soles="block")
    S, _ = env.init(jax.random.PRNGKey(0), over=True)
    assert np.asarray(S["velocity"]["env"]["long"]).all() and (np.asarray(S["velocity"]["env"]["left"]) >= 15.0).all()
    first = np.asarray(S["goals"]["env"]["left"])
    assert (first <= 8.0).all(), "the goals of the start are replaced once"
    S["goals"]["env"]["left"] = jp.full(4, 0.005)
    S, out = env.step(S, jp.zeros((4, 27)), jp.zeros((4, 27)))
    stay = ~np.asarray(out["terminated"] | out["timeout"])
    assert stay.any() and np.allclose(np.asarray(S["goals"]["env"]["left"])[stay], np.asarray(S["velocity"]["env"]["left"])[stay])


def test_shoves_come_as_often_and_as_hard_as_asked():
    c = steady.apply(copy.deepcopy(CFG), shove=(60, 120), shoves_per_min=30.0)
    s, dt, n = resets.Shoves(c["steady"]["shove"], 0.01), 0.01, 2000
    x, free, seen, starts = s.init(n), jp.arange(n) >= 100, [], 0
    step = jax.jit(s.step)
    for i in range(1000):
        before, x = x["left"], step(x, jax.random.PRNGKey(i), free)
        starts += int((x["left"] > before).sum())
        seen.append(np.asarray(s.on_pelvis(x)))
    f = np.stack(seen); size = np.linalg.norm(f, axis=-1)
    assert (size[:, :100] == 0).all(), "none on the rope"
    on = size[size > 0]
    assert 59.9 < on.min() < 62 and 118 < on.max() < 120.1
    assert np.abs(f[size > 0].mean(0)).max() < 3, "from every side"
    assert starts / (1900 * 10 / 60) == pytest.approx(30 * (1 - 30 / 60 * 0.25), rel=0.06)
    assert (size > 0).sum() * dt / starts == pytest.approx(0.25, abs=0.02)


def test_a_shove_moves_the_robot_and_max_lr_caps_both_agents():
    pools = [Path(os.environ["LMG_GOAL_POOL"])] if "LMG_GOAL_POOL" in os.environ else sorted(REPO.glob("logs/skrl/locomanip_marl/PPO-*/arm_goal_pool.pt"))
    if not pools:
        pytest.skip("no arm goal pool")
    c = steady.apply(copy.deepcopy(CFG), shove=(60, 120), max_lr=3e-4)
    assert {k: v["max_lr"] for k, v in c["agent"]["agent"]["learning_rate_scheduler_kwargs"].items()} == {"legs": 3e-4, "arms": 3e-4}
    with pytest.raises(ValueError):
        steady.apply(copy.deepcopy(CFG), max_lr=1e-5)
    c["events"]["prepose"]["params"]["prob"] = 0.0
    env = Env(torch.load(pools[-1], map_location="cpu", weights_only=False), 4, seed=0, slots=4, cfg=c, soles="block")
    S, _ = env.init(jax.random.PRNGKey(0), over=True)
    pelvis = env.m.body("pelvis").id
    S["env"]["shoves"] = {"left": jp.array([0.2, 0.2, 0.0, 0.0]), "force": jp.tile(jp.array([[100.0, 0.0]]), (4, 1))}
    S, _ = env.step(S, jp.zeros((4, 27)), jp.zeros((4, 27)))
    assert np.allclose(np.asarray(S["data"].xfrc_applied)[:, pelvis, :3], [[100, 0, 0], [100, 0, 0], [0, 0, 0], [0, 0, 0]])
    assert np.allclose(np.asarray(S["env"]["shoves"]["left"])[:2], 0.19)


def test_the_lead_undoes_a_late_orientation():
    """A torso pitching at a constant rate, its orientation 30 ms late: with the lead gravity is read where it is now, without it 30 ms back."""
    c = copy.deepcopy(CFG)["lowstate_imu"]
    c.update(quat_lag_s=[0.03, 0.03], quat_noise_deg=0.0, gyro_noise=0.0, vibration_per_target_rate=0.0, gyro_bias=[0.0] * 3, gyro_bias_center=[0.0] * 3)
    c["quat_bias_deg"] = {a: [0.0, 0.0] for a in ("roll", "pitch", "yaw")}
    rate, dt, read = 0.5, 0.01, {}
    for lead in (0.0, 0.03):
        imu = sensors.Imu(c, 20.0, dt, lead)
        s = imu.draw(jax.random.PRNGKey(0), 1)
        for i in range(50):
            half = rate * i * dt / 2
            s = imu.sample(s, jp.array([[np.cos(half), 0.0, np.sin(half), 0.0]]), jp.array([[0.0, rate, 0.0]]), jp.zeros(1), jp.zeros((1, 3)))
        g = np.asarray(imu.gravity(s, jp.zeros((1, 2))))[0]
        read[lead] = np.arctan2(g[0], -g[2])
    now = rate * 49 * dt
    assert abs(read[0.03]) == pytest.approx(now, abs=2e-4) and abs(read[0.0]) == pytest.approx(now - 0.015, abs=2e-4)
    assert steady.apply(copy.deepcopy(CFG), imu_lead=0.03)["steady"]["imu_lead"] == 0.03


def test_a_share_of_the_shoves_pushes_backwards():
    c = steady.apply(copy.deepcopy(CFG), shove=(100, 100), shoves_per_min=60.0, shove_back=0.5)
    s, n = resets.Shoves(c["steady"]["shove"], 0.01), 4000
    yaw, x = jp.linspace(-3.0, 3.0, n), s.init(n)
    got = []
    for i in range(60):
        was, x = x["left"], s.step(x, jax.random.PRNGKey(i), jp.ones(n, bool), yaw)
        new = np.asarray(x["left"] > was)
        f = np.asarray(x["force"])
        got.append(np.stack([np.cos(yaw) * f[:, 0] + np.sin(yaw) * f[:, 1], -np.sin(yaw) * f[:, 0] + np.cos(yaw) * f[:, 1]], 1)[new])
    f = np.concatenate(got)
    back = f[:, 0] < -100 * np.cos(np.pi / 6) + 1e-3
    assert len(f) > 1500 and abs(back.mean() - (0.5 + 0.5 / 6)) < 0.04, "half of them on purpose, and a sixth of the others by chance"
    assert "back" not in steady.apply(copy.deepcopy(CFG), shove=(60, 120))["steady"]["shove"]


def test_every_robot_has_its_own_soles():
    m = model.training_spec(CFG, soles="block").compile()
    out, _ = randomize.startup(steady.apply(copy.deepcopy(CFG), foot_shape=(0.012, 0.004)), m, 50, seed=0)
    side = {s: [g for g in range(m.ngeom) if m.geom(g).name.startswith(f"sole_{s}_")] for s in ("left", "right")}
    move = out["geom_pos"] - m.geom_pos
    rest = np.setdiff1d(np.arange(m.ngeom), side["left"] + side["right"])
    assert (move[:, rest] == 0).all()
    for s in side.values():
        assert 0.0115 < np.abs(move[:, s, :2]).max() <= 0.012 and move[:, s, 2].min() >= 0 and 0.003 < move[:, s, 2].max() <= 0.004
    a, b = (np.sort((out["geom_pos"][:, side[s]] * [1, k, 1]).reshape(50, -1), 1) for s, k in (("left", 1), ("right", -1)))
    assert np.allclose(a, b, atol=1e-6), "both feet are mirror images"
    with pytest.raises(ValueError):
        randomize.startup(steady.apply(copy.deepcopy(CFG), foot_shape=(0.012, 0.004)), model.training_spec(CFG, soles="mesh").compile(), 2, seed=0)
    with pytest.raises(ValueError):
        steady.apply(copy.deepcopy(CFG), foot_shape=(0.1, 0.0))
