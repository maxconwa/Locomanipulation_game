"""main's foot and joint speed as options of the port: --soles block, --joint_speed movement. Off, nothing changes (test_plant.py, test_model.py)."""
import os
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pytest
import torch

from locomanipulation_mjx import config, model
from locomanipulation_mjx.env import Env
from locomanipulation_mjx.shared import REPO

CFG = config.load(100)


def test_the_block_is_mains_and_stands_on_its_corners():
    m = model.training_spec(CFG, soles="block").compile()
    outline, z = model.sole_block()
    for side in ("left", "right"):
        body = m.body(f"{side}_ankle_roll_link").id
        shapes = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body and m.geom_contype[g]]
        points = [g for g in shapes if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
        block, = (g for g in shapes if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)
        assert np.allclose(sorted((x, y) for x, y, _ in m.geom_pos[points]), sorted(outline)) and np.allclose(m.geom_pos[points, 2] - m.geom_size[points, 0], z)
        k = m.geom_dataid[block]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ np.array(_matrix(m.geom_quat[block])).T + m.geom_pos[block]
        assert np.allclose(v.min(0), [min(x for x, _ in outline), min(y for _, y in outline), z], atol=1e-6)
        assert np.allclose(v[:, 2].max(), z + 0.03, atol=1e-6)
        floor = next(g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE)
        assert not (m.geom_contype[block] & m.geom_conaffinity[floor] or m.geom_contype[floor] & m.geom_conaffinity[block]), "only the points meet the floor"
    assert abs(m.body_mass.sum() - model.training_spec(CFG).compile().body_mass.sum()) < 1e-9


def _matrix(q):
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, q)
    return r.reshape(3, 3)


def test_a_tilted_block_rests_as_far_down_as_its_lowest_corner():
    m = model.training_spec(CFG, soles="block").compile()
    d, foot = mujoco.MjData(m), m.body("left_ankle_roll_link").id
    d.qpos[3], d.qpos[2] = 1.0, 1.0
    mujoco.mj_forward(m, d)
    outline, z = model.sole_block()
    low = min((d.xpos[foot] + d.xmat[foot].reshape(3, 3) @ [x, y, z])[2] for x, y in outline)
    points = [g for g in range(m.ngeom) if m.geom(g).name.startswith("sole_left")]
    assert abs(min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in points) - low) < 1e-3


@pytest.fixture(scope="module")
def run():
    pools = [Path(os.environ["LMG_GOAL_POOL"])] if "LMG_GOAL_POOL" in os.environ else sorted(REPO.glob("logs/skrl/locomanip_marl/PPO-*/arm_goal_pool.pt"))
    if not pools:
        pytest.skip("no arm goal pool")
    env = Env(torch.load(pools[-1], map_location="cpu", weights_only=False), 4, seed=0, slots=4, inner=2, soles="block", joint_speed="movement", speed_cap=True)
    S, _ = env.init(jax.random.PRNGKey(0), over=True)
    seen = []
    for i in range(6):
        before = np.asarray(S["data"].qpos[:, 7:])
        S, out = env.step(S, 0.1 * jax.random.normal(jax.random.PRNGKey(i), (4, 27)), jp.zeros((4, 27)))
        seen.append((before, np.asarray(S["data"].qpos[:, 7:]), np.asarray(S["env"]["moved"]), np.asarray(S["env"]["prev_dq"]), np.asarray(out["terminated"] | out["timeout"])))
    return env, S, seen


def test_the_joints_speed_is_how_far_they_moved(run):
    env, S, seen = run
    for before, after, moved, prev, done in seen:
        assert np.allclose(moved[~done], ((after - before) / env.dt)[~done], atol=2e-3) and (moved == prev).all()
    assert np.isfinite(np.asarray(S["data"].qpos)).all()


def test_the_critic_reads_the_same_speed(run):
    env, S, _ = run
    state = env._state(S["data"], S["env"], S["velocity"], S["goals"], *(jp.zeros((4, 27)),) * 2, jp.zeros((4, 1, 2, 3)), jp.zeros((4, len(env.L.pairs))), S["env"]["t"], 0.0,
                       *(jp.zeros((4, 27)),) * 2, *(jp.zeros((4, 12)),) * 2, S["warm"])
    assert (np.asarray(state.dq) == np.asarray(S["env"]["moved"])).all() and not np.allclose(state.dq, S["data"].qvel[:, 6:])
