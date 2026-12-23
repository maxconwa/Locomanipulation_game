"""PhysX's joint speed limits after a MuJoCo Warp step: a driven joint reaches its limit and not more, all else keeps its bits."""
import os
import re

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pytest
import warp
from mujoco import mjx

from locomanipulation_mjx import actuation, config, model

CFG = config.load(100)
# get_dof_max_velocities() of the paper task's robot, as Isaac Lab logs it once every actuator is written ("Simulation Joint
# Information", /tmp/isaaclab/logs/isaaclab_2026-12-22_16-45-07.log; the same in all 9 logs of that day), rad/s
PHYSX = {".*_hip_.*": 23.0, ".*_knee_joint": 14.0, ".*_ankle_.*": 9.0, "torso_joint": 23.0, ".*_shoulder_(pitch|roll)_joint": 9.0,
         ".*_shoulder_yaw_joint": 20.0, ".*_elbow_joint": 20.0, ".*_wrist_.*": 31.4}


@pytest.fixture(scope="module", autouse=True)
def single_precision():
    """As in training: Warp takes no float64, which other test files switch on for the whole process."""
    was = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", was)


@pytest.fixture(scope="module")
def plant():
    """In the air without gravity, stops, joint friction or damping: a constant torque speeds a joint up without end."""
    s = model.training_spec(CFG)
    s.option.gravity = [0, 0, 0]
    for j in s.joints:
        j.limited = 0
    for g in s.geoms:
        g.contype = g.conaffinity = 0
    m = s.compile()
    m.dof_damping[:] = m.dof_frictionloss[:] = 0.0
    names = [m.joint(j).name for j in range(1, m.njnt)]
    cap = actuation.nominal(CFG, names)["speed"]
    mx, h = mjx.put_model(m, impl="warp", graph_mode=warp.JaxCallableGraphMode.NONE), m.opt.timestep
    step = jax.jit(jax.vmap(lambda d: mjx.step(mx, d)))

    def run(torque, steps, capped, speed=0.0, brake=None):
        d = mjx.make_data(m, impl="warp", naconmax=16, naccdmax=16, njmax=64)
        qpos = np.r_[0, 0, 1.0, 1, 0, 0, 0, np.zeros(27)]
        qvel = np.r_[np.zeros(6), np.broadcast_to(speed, 27)]
        d = jax.vmap(lambda q, v, u: d.replace(qpos=q, qvel=v, ctrl=u))(*(jp.asarray(x, jp.float32)[None] for x in (qpos, qvel, torque)))
        out = [(np.asarray(d.qpos[0]), np.asarray(d.qvel[0]))]
        run.cut = []  # (steps, 27)
        for k in range(steps):
            if k == brake:
                d = d.replace(ctrl=-d.ctrl)
            before = d.qpos
            d = step(d)
            if capped:
                q, v, cut = actuation.cap_speed(before, d.qpos, d.qvel, jp.asarray(cap, jp.float32), h)
                d = d.replace(qpos=q, qvel=v)
                run.cut.append(np.asarray(cut[0]))
            out.append((np.asarray(d.qpos[0]), np.asarray(d.qvel[0])))
        return [np.stack(x) for x in zip(*out)]
    return m, names, cap, h, run


def test_limits_are_physxs(plant):
    _, names, cap, _, _ = plant
    want = [next(v for p, v in PHYSX.items() if re.fullmatch(p, n)) for n in names]
    assert len(names) == 27 and cap.tolist() == want


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("joint", ["left_ankle_pitch_joint", "right_knee_joint"])
def test_driven_joint_reaches_its_limit_and_no_more(plant, joint, sign):
    m, names, cap, h, run = plant
    i = names.index(joint)
    torque = np.zeros(27)
    torque[i] = sign * 40.0
    _, free = run(torque, 40, False)
    q, v = run(torque, 40, True)
    limit = np.float32(cap[i])
    assert np.abs(free[:, 6 + i]).max() > 1.5 * limit  # the torque would take it well past
    assert np.abs(v[:, 6 + i]).max() == limit and (sign * v[-20:, 6 + i] == limit).all()
    moved = np.diff(q[:, 7 + i])
    assert np.allclose(moved, h * v[1:, 6 + i], atol=2e-6)  # the angle never moves faster either
    # the first cut leaves the other joints and the pelvis as that step had them
    k = int(np.argmax(np.abs(free[:, 6 + i]) > limit))
    q_free, v_free = run(torque, k, False)
    others = [j for j in range(33) if j != 6 + i]
    assert (v[k, others] == v_free[k, others]).all() and (q[k, [j + 1 if j > 5 else j for j in others]] == q_free[k, [j + 1 if j > 5 else j for j in others]]).all()


def test_below_the_limits_bit_for_bit(plant):
    m, names, cap, _, run = plant
    rng = np.random.default_rng(0)
    speed, torque = rng.uniform(-0.3, 0.3, 27) * cap, rng.uniform(-0.05, 0.05, 27)
    a, b = run(torque, 10, False, speed), run(torque, 10, True, speed)
    assert (np.abs(a[1][:, 6:]) < cap).all() and np.abs(a[1][:, 6:]).max() > 1.0
    assert all((x == y).all() for x, y in zip(a, b))


@pytest.mark.parametrize("k", [1, 7])
def test_held_at_the_limit_k_steps_is_a_run_of_k(plant, k):
    m, names, cap, h, run = plant
    i = names.index("left_ankle_pitch_joint")
    speed, push = np.zeros(27), np.zeros(27)
    speed[i], push[i] = cap[i], 40.0  # at the limit and pushed on for k steps, then braked: two steps, not yet at the limit the other way
    _, v = run(push, k + 2, True, speed, brake=k)
    assert (v[1:k + 1, 6 + i] == np.float32(cap[i])).all() and (v[k + 1:, 6 + i] < cap[i]).all()
    cut = np.stack(run.cut)
    assert cut[:, i].sum() == k and cut.sum() == k
    assert int(actuation.longest_run(jp.asarray(cut[:, None]), jp.zeros((k + 2, 1), bool))) == k


def test_longest_run_ends_with_a_gap_or_an_episode():
    cut, over = np.zeros((12, 2, 3), bool), np.zeros((12, 2), bool)
    run = lambda: int(actuation.longest_run(jp.asarray(cut), jp.asarray(over)))  # noqa: E731
    assert run() == 0
    cut[:4, 0, 0] = cut[5:11, 0, 0] = cut[4, 0, 1] = True  # 4, a gap (another joint's), 6
    assert run() == 6
    over[7, 0] = True  # the env's episode ends after its third step: 3 and 3, so the 4 is the longest
    assert run() == 4


def test_non_finite_stays_visible_and_the_pelvis_is_free():
    before, after = np.zeros((1, 9), np.float32), np.ones((1, 9), np.float32)
    v = np.array([[50.0, 0, 0, 0, 0, 99.0, np.nan, np.inf]], np.float32)
    q, out, cut = map(np.asarray, actuation.cap_speed(jp.asarray(before), jp.asarray(after), jp.asarray(v), jp.full(2, 9.0), 0.01))
    assert np.array_equal(out, v, equal_nan=True) and (q == after).all() and not cut.any()


@pytest.mark.skipif("LMG_GOAL_POOL" not in os.environ, reason="needs a goal pool (LMG_GOAL_POOL)")
def test_env_steps_within_the_limits():
    """The whole step, 4 MuJoCo steps in each: ankles and knees set far too fast leave it at their limits."""
    import torch

    from locomanipulation_mjx.env import Env
    env = Env(torch.load(os.environ["LMG_GOAL_POOL"], map_location="cpu", weights_only=False), 2, slots=2, inner=4, speed_cap=True)
    s, _ = env.init(jax.random.PRNGKey(0), over=True)
    cap, fast = np.asarray(env.speed_cap), [6 + env.L.joints.index(j) for j in ("left_ankle_pitch_joint", "right_knee_joint")]
    s["data"] = s["data"].replace(qvel=s["data"].qvel.at[:, jp.array(fast)].set(60.0))
    q0 = np.asarray(s["data"].qpos)[:, 7:]
    s, out = env.step(s, jp.zeros((2, 27)), jp.zeros((2, 27)))
    share = {k: float(v) for k, v in out["log"]["speed_cap"].items()}
    cut = np.asarray(out["log"]["cut"])
    assert cut.shape == (2, 27) and cut[:, [i - 6 for i in fast]].all() and 0 < share["share_all"] < share["share_ankles"] <= 1
    assert not np.asarray(out["terminated"] | out["timeout"]).any() and np.isfinite(np.asarray(s["data"].qvel)).all()
    assert (np.abs(np.asarray(s["data"].qvel)[:, 6:]) <= cap).all()
    assert (np.abs(np.asarray(s["data"].qpos)[:, 7:] - q0) <= cap * env.step_dt + 1e-5).all()
