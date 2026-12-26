"""friction="stickslip": a block with the env's contact settings against Coulomb's two coefficients, then the env itself."""
import os
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pytest
import warp
from mujoco import mjx

from locomanipulation_mjx import config, contacts, env, model, randomize

G, MASS = 9.81, 34.0  # half the robot on one foot
PAIRS, SPEEDS = np.array([[0.9, 0.5], [0.6, 0.2], [1.2, 0.9], [0.5, 0.5]]), np.linspace(0.5, 1.0, 9)  # the last pair has no gap
STATIC, DYNAMIC = np.repeat(PAIRS, len(SPEEDS), 0).T
N, GAP = len(STATIC), STATIC > DYNAMIC
by_pair = lambda x: np.asarray(x).reshape(len(PAIRS), len(SPEEDS))  # noqa: E731


@pytest.fixture(autouse=True)
def float32():
    """Warp's arrays; other test files switch the whole process to float64."""
    was = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    yield
    jax.config.update("jax_enable_x64", was)


class Block:
    """N flat blocks of a foot's size and load, each with its own coefficients."""

    def __init__(self, inner):
        s = mujoco.MjSpec()
        s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
        for name, z in (("left", 0.02), ("right", 5.0)):  # the right one stays in the air
            b = s.worldbody.add_body(name=name, pos=[0, 0, z], gravcomp=float(name == "right"))
            b.add_freejoint()
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.12, 0.04, 0.02], mass=MASS, priority=1)
        s.option.integrator, s.option.timestep = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, 0.01 / inner
        s.option.cone, s.option.impratio, s.option.iterations, s.option.ls_iterations = mujoco.mjtCone.mjCONE_ELLIPTIC, 20.0, 20, 30
        self.m = m = s.compile()
        self.dt, self.read = m.opt.timestep, contacts.Contacts(m, ["left", "right"], [("left", "right")], ["left", "right"], pelvis="right")
        base = mjx.put_model(m, impl="warp", graph_mode=warp.JaxCallableGraphMode.NONE)
        friction = np.repeat(m.geom_friction[None], N, 0)
        friction[:, 1:, 0] = STATIC[:, None]
        mx = base.tree_replace({"geom_friction": jp.asarray(friction, jp.float32)})
        sliding = jp.asarray(np.repeat(DYNAMIC[:, None], m.ngeom, 1), jp.float32)
        step = jax.vmap(mjx.step, in_axes=(jax.tree.map(lambda _: None, base).tree_replace({"geom_friction": 0}), 0))

        def one(d, slip, push):
            d = step(self.read.with_slip(mx, sliding, slip), d.replace(xfrc_applied=jp.zeros_like(d.xfrc_applied).at[:, 1, 0].set(push)))
            return d, self.read.slipping(d, slip)
        self.one = jax.jit(one)
        blank = mjx.make_data(m, impl="warp", naconmax=8 * N, naccdmax=8 * N, njmax=40)
        self.d, self.slip = jax.vmap(lambda _: blank)(jp.arange(N)), jp.zeros((N, 2), jp.int32)
        self.go(0.0, 1.0)

    def go(self, push, seconds):
        """-> speed (T, N) and slipping (T, N) under a push of `push` (N,) times the weight."""
        v, slips = [], []
        for _ in range(round(seconds / self.dt)):
            self.d, self.slip = self.one(self.d, self.slip, jp.asarray(np.broadcast_to(push, N) * MASS * G, jp.float32))
            v.append(self.d.qvel[:, 0])
            slips.append(self.slip)
        slips = np.array(slips) > 0
        assert not slips[:, :, 1].any()  # in the air
        return np.array(v), slips[:, :, 0]


@pytest.mark.parametrize("inner", [1, 4])
def test_block_holds_slides_and_holds_again(inner):
    b = Block(inner)
    # below the static limit, above the dynamic one: it holds, but for MuJoCo's creep
    v, slips = b.go(0.95 * STATIC, 1.0)
    creep = np.abs(v[-1])
    print("creep at 95 % of the static limit, m/s", creep.max())
    assert not slips.any() and creep.max() < 0.01
    # above the static limit it lets go, and under a push that the static one held before it keeps sliding. A sliding block
    # hops (MuJoCo's cone lifts it), so its friction shows over many steps, not in each. In steps of 10 ms it hops for up to
    # 0.2 s, whatever the coefficient, and lands on the static one again: there it only has to keep moving
    b.go(1.1 * STATIC, 0.3)
    v, slips = b.go(0.95 * STATIC, 0.6)
    pull = (v[-1] - v[0]) / (len(v) - 1) / b.dt / G
    print("pull / g", by_pair(pull)[:, 0], "expected", (0.95 * STATIC - DYNAMIC)[::len(SPEEDS)])
    if inner == 4:
        assert slips[:, GAP].all() and np.allclose(pull[GAP], (0.95 * STATIC - DYNAMIC)[GAP], atol=0.04)
    assert v[10 * inner:, GAP].min() > 0.05
    # left alone it stops and stays
    v, slips = b.go(0.0, 2.0)
    assert not slips[-1].any() and np.abs(v[-1]).max() < 1e-3
    # already sliding, the dynamic coefficient stops it: v^2 / (2 mu g). Shoved while it holds, it has one step of the static first:
    # in steps of 2.5 ms 9-16 % more; one of 10 ms undoes most of the gain (1.5-1.9 times the dynamic), so nothing is asked of it
    for sliding, most in ((True, {1: 1.12, 4: 1.05}[inner]), (False, {1: 9.9, 4: 1.2}[inner])):
        start, b.d = b.d.qpos[:, 0], b.d.replace(qvel=b.d.qvel.at[:, 0].set(jp.tile(SPEEDS, len(PAIRS))))
        b.slip = b.slip.at[:, 0].set(b.read.memory * sliding)
        v, slips = b.go(0.0, 2.5)
        mu = by_pair(np.tile(SPEEDS, len(PAIRS))**2 / (2 * G * np.asarray(b.d.qpos[:, 0] - start)))
        print("sliding" if sliding else "holding", "at first: coefficient from the stopping distance, mean", mu.mean(1), "least", mu.min(1), "most", mu.max(1), "dynamic", PAIRS[:, 1])
        assert (mu.mean(1) > 0.95 * PAIRS[:, 1]).all() and (mu.mean(1) < most * PAIRS[:, 1]).all()
    assert not slips[-1].any() and np.abs(v[-1]).max() < 1e-3
    # and the static coefficient holds it again
    v, slips = b.go(0.95 * STATIC, 1.0)
    assert not slips.any() and np.abs(v[-1]).max() < 0.01
    # off the floor it slips on through a hop, not through a step
    b.d, b.slip = b.d.replace(qpos=b.d.qpos.at[:, 2].add(1.0)), b.slip.at[:, 0].set(b.read.memory)
    _, slips = b.go(0.0, 0.15)
    assert slips[:round(0.09 / b.dt)].all() and not slips[round(0.1 / b.dt):].any()


def test_draws():
    """Isaac's buckets: 64 pairs, dynamic <= static, a pair per collider; only the friction depends on the choice."""
    cfg = config.load(100)
    for soles in ("mesh", "points"):
        m = model.training_spec(cfg, soles=soles).compile()
        static, drawn = randomize.startup(cfg, m, 50, seed=0)
        dynamic, _ = randomize.startup(cfg, m, 50, seed=0, coefficient="dynamic")
        assert np.array_equal(dynamic["geom_friction"][:, :, 0], drawn["sliding"])
        assert all(np.array_equal(static[f], dynamic[f]) for f in static if f != "geom_friction")
        robot = np.flatnonzero((m.geom_bodyid > 0) & (m.geom_contype > 0))
        s, d = static["geom_friction"][:, robot, 0], drawn["sliding"][:, robot]
        assert (d <= s).all() and (d < s).any() and len(np.unique(np.stack([s.ravel(), d.ravel()], 1), axis=0)) <= 64
        points = [g for g in robot if m.geom(g).name.startswith("sole_left")]
        assert (drawn["sliding"][:, points] == drawn["sliding"][:, [m.geom("col_left_ankle_roll_link").id]]).all()


POOL = Path(os.environ.get("LMG_GOAL_POOL", "none"))


@pytest.mark.skipif("LMG_GOAL_POOL" not in os.environ, reason="needs a goal pool (LMG_GOAL_POOL)")
def test_env():
    """Without a gap between the coefficients the option changes nothing, bit for bit; with one, only the feet that slip get the
    dynamic one, from the next step on; the default carries nothing new."""
    import torch
    n, pool = 16, torch.load(POOL, map_location="cpu", weights_only=False)
    plain, slip = (env.Env(pool, n, slots=n, friction=f) for f in ("static", "stickslip"))
    assert "sliding" not in plain.tables()
    key = jax.random.PRNGKey(0)
    first = [e.init(key, over=True)[0] for e in (plain, slip)]
    assert "slipping" not in first[0]["env"]
    # shoved: feet slip
    first = [{**s, "data": s["data"].replace(qvel=s["data"].qvel.at[:, 0].add(1.0))} for s in first]
    dynamic, action = slip.sliding, 0.3 * jax.random.normal(key, (n, 27))
    slip.sliding = slip.mx.geom_friction[:, :, 0]
    (a, b), slid = (jax.tree.map(jp.copy, s) for s in first), 0
    for _ in range(12):
        a, x = plain.step(a, action, action)
        b, y = slip.step(b, action, action)
        slid += int((b["env"]["slipping"] > 0).sum())
        one, two = (jax.tree.leaves((s["data"].qpos, s["data"].qvel, o["obs"], o["reward"])) for s, o in ((a, x), (b, y)))
        assert all(np.array_equal(p, q, equal_nan=True) for p, q in zip(one, two))
    assert slid > 0
    slip.sliding, b, seen, foot = dynamic, first[1], set(), slip.contacts.foot
    for _ in range(12):
        was = np.asarray(b["env"]["slipping"]) > 0
        b, _ = slip.step(b, action, action)
        c = b["data"]._impl
        for k in range(int(c.nacon.reshape(-1)[0])):
            geom, w = np.asarray(c.contact__geom[k]), int(c.contact__worldid[k])
            if slip.contacts.floor[geom].any() and (foot[geom] >= 0).any():
                g = geom[foot[geom] >= 0][0]
                want = (dynamic if was[w, foot[g]] else slip.mx.geom_friction[:, :, 0])[w, g]
                assert np.isclose(c.contact__friction[k, 0], want)
                seen.add(bool(was[w, foot[g]]))
    assert seen == {False, True}
