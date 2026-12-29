"""steady.py: off, the task is the same; on, each option draws what it says, and a long stand keeps its first hand goals to the end."""
import copy
import os
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import pytest
import torch

from locomanipulation_mjx import config, model, randomize, steady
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
