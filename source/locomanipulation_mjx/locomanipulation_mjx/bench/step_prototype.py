"""Speed prototype for the MJWarp + JAX port: one policy step (PD targets with delay, physics, contact sensors, terms,
masked resets, a fixed budget of arm-goal IK draws, a per-step arm solve) as one compiled function over all envs.
The terms stand in for the task's; this measures cost, it is not the task.

    python step_prototype.py [--envs 4096] [--hz 100] [--draws 64] [--steps 300]
"""
import argparse
import re
import time

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import warp
from mujoco import mjx

from locomanipulation_mjx import model

GAINS = [("hip", 200, 7, 200), ("knee", 300, 8.5, 300), ("ankle_pitch", 60, 2.6, 60), ("ankle_roll", 40, 1.5, 40),
         ("torso", 300, 10, 200), ("shoulder_(pitch|roll)", 160, 4.5, 40), ("shoulder_yaw|elbow", 80, 2, 18),
         ("wrist", 20, 1, 19)]
STANCE = {"hip_pitch": -0.375, "knee": 0.697, "ankle_pitch": -0.322}


def build(hz, iters, ls, colliders):
    s = model.spec(colliders)
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in s.geoms):
        s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    for seq in (s.actuators, s.sensors, s.equalities):
        for x in list(seq):
            s.delete(x)
    for j in list(s.joints):
        if "hinge" in j.name:
            s.delete(j)
    names = [j.name for j in s.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
    for n in names:
        kp, kd, lim = next((k, d, e) for p, k, d, e in GAINS if re.search(p, n))
        a = s.add_actuator(name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT, forcelimited=1, forcerange=[-lim, lim])
        a.gainprm[0], a.biastype, a.biasprm[1], a.biasprm[2] = kp, mujoco.mjtBias.mjBIAS_AFFINE, -kp, -kd
    for side in ("left", "right"):  # each foot's net contact force
        s.add_sensor(name=f"{side}_foot", type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=mujoco.mjtObj.mjOBJ_BODY,
                     objname=f"{side}_ankle_roll_link", intprm=[(1 << 0) | (1 << 1), 3, 1])
    m = s.compile()
    m.opt.timestep, m.opt.iterations, m.opt.ls_iterations = 1.0 / hz, iters, ls
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return m, names


def qmul(a, b):
    w, x, y, z = jp.moveaxis(a, -1, 0)
    p, q, r, s = jp.moveaxis(b, -1, 0)
    return jp.stack([w*p-x*q-y*r-z*s, w*q+x*p+y*s-z*r, w*r-x*s+y*p+z*q, w*s+x*r-y*q+z*p], -1)


def qrot(q, v):
    t = 2 * jp.cross(q[..., 1:], v)
    return v + q[..., :1] * t + jp.cross(q[..., 1:], t)


def arm_chain(m, side):
    b, chain = m.body(f"{side}_wrist_yaw_link").id, []
    while m.body(b).name != "pelvis":
        j = m.body_jntadr[b]
        chain.append((m.body_pos[b], m.body_quat[b], m.jnt_axis[j] if j >= 0 else None, int(m.jnt_qposadr[j]) - 7))
        b = m.body_parentid[b]
    return chain[::-1]


def solve(chains, cols, q, goal_p, goal_q, iters):
    """Damped least squares on both wrists' poses, 15 joints: q (N, 15)."""
    def fk(q):
        out = []
        for ch in chains:
            p, r = jp.zeros((q.shape[0], 3)), jp.broadcast_to(jp.array([1., 0, 0, 0]), (q.shape[0], 4))
            ax, at = {}, {}
            for pos, quat, axis, col in ch:
                p, r = p + qrot(r, jp.asarray(pos, jp.float32)), qmul(r, jp.asarray(quat, jp.float32))
                if axis is not None:
                    c = cols.index(col)
                    a = jp.asarray(axis, jp.float32)
                    ax[c], at[c] = qrot(r, jp.broadcast_to(a, p.shape)), p
                    h = q[:, c:c+1] / 2
                    r = qmul(r, jp.concatenate([jp.cos(h), jp.sin(h) * a], -1))
            z = jp.zeros_like(p)
            jac = jp.stack([jp.concatenate([jp.cross(ax[c], p - at[c]), ax[c]], -1) if c in ax
                            else jp.concatenate([z, z], -1) for c in range(len(cols))], -1)
            out.append((p, r, jac))
        return out

    def it(q, _):
        errs, jacs = [], []
        for k, (p, r, jac) in enumerate(fk(q)):
            dq = qmul(goal_q[:, k], r * jp.array([1., -1, -1, -1]))
            errs.append(jp.concatenate([goal_p[:, k] - p, 2 * dq[:, 1:] * jp.sign(dq[:, :1])], -1))
            jacs.append(jac)
        e, j = jp.concatenate(errs, -1), jp.concatenate(jacs, 1)
        a = j @ j.swapaxes(1, 2) + 1e-3 * jp.eye(12)
        return q + (j.swapaxes(1, 2) @ jp.linalg.solve(a, e[..., None]))[..., 0], None
    return jax.lax.scan(it, q, None, length=iters)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--hz", type=int, default=100)
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--graph", default="WARP_STAGED", choices=["WARP", "WARP_STAGED", "WARP_STAGED_EX"])
    ap.add_argument("--colliders", default="isaac", choices=model.COLLIDERS)
    ap.add_argument("--noise", type=float, default=0.3, help="std of the random actions")
    ap.add_argument("--ncon", type=int, default=32, help="contact slots per env")
    ap.add_argument("--nccd", type=int, default=32, help="convex-collision slots per env")
    ap.add_argument("--njmax", type=int, default=400, help="constraint rows per env; peaks of 281 were measured")
    ap.add_argument("--physics-only", action="store_true")
    a = ap.parse_args()
    N, sub = a.envs, a.hz // 100
    m, names = build(a.hz, a.iters, 30, a.colliders)
    nj = len(names)
    # WARP (MJX's default) captures and keeps one CUDA graph per set of buffer addresses JAX passes, each with its own
    # collision buffers: 4096 envs ran out of 16 GB within a few steps. The staged modes capture once.
    mx = mjx.put_model(m, impl="warp", graph_mode=getattr(warp.JaxCallableGraphMode, a.graph))
    stance = jp.array([next((v for k, v in STANCE.items() if k in n), 0.0) for n in names])
    q0 = jp.concatenate([jp.array([0, 0, 0.98, 1, 0, 0, 0]), stance])
    cols = [i for i, n in enumerate(names) if re.search("torso|shoulder|elbow|wrist", n)]
    chains = [arm_chain(m, s) for s in ("left", "right")]
    cols_a = jp.array(cols)
    one = mjx.make_data(m, impl="warp", naconmax=a.ncon * N, naccdmax=a.nccd * N, njmax=a.njmax)

    def init(key):
        q = jp.tile(q0, (N, 1)).at[:, 7:].add(0.03 * jax.random.normal(key, (N, nj)))
        d = jax.vmap(lambda q: one.replace(qpos=q))(q)
        d = jax.vmap(mjx.forward, in_axes=(None, 0))(mx, d)
        return dict(d=d, hist=jp.tile(stance, (N, 4, 1)), delay=jax.random.randint(key, (N,), 1, 3),
                    goal_p=jp.tile(jp.array([[.35, .2, .2], [.35, -.2, .2]]), (N, 1, 1)),
                    goal_q=jp.tile(jp.array([1., 0, 0, 0]), (N, 2, 1)), seed=jp.zeros((N, 15)),
                    timer=jax.random.randint(key, (N,), 0, 600), air=jp.zeros((N, 2)), cmd=jp.zeros((N, 3)),
                    prev=jp.zeros((N, nj)), sums=jp.zeros((N, 84)), key=key)

    def physics(d, ctrl):
        d = d.replace(ctrl=ctrl)
        def body(d, _):
            return jax.vmap(mjx.step, in_axes=(None, 0))(mx, d), None
        return jax.lax.scan(body, d, None, length=sub)[0]

    def step(s, act):
        key, k1, k2, k3 = jax.random.split(s["key"], 4)
        seed = solve(chains, cols, s["seed"], s["goal_p"], s["goal_q"], 1)           # every env, every step
        target = (stance + 0.25 * act).at[:, cols_a].set(0.1 * act[:, cols_a])
        hist = jp.roll(s["hist"], 1, 1).at[:, 0].set(target)
        d = physics(s["d"], hist[jp.arange(N), s["delay"]])
        if a.physics_only:
            return {**s, "d": d, "hist": hist, "key": key}, (d.qpos[:, 7:], d.qpos[:, 2], d.qpos[:, 2] < 0)
        q, v, quat = d.qpos[:, 7:], d.qvel, d.qpos[:, 3:7]
        grav = qrot(quat * jp.array([1., -1, -1, -1]), jp.tile(jp.array([0., 0, -1]), (N, 1)))
        force = jp.linalg.norm(d.sensordata.reshape(N, 2, -1)[..., 1:4], axis=-1)
        air = jp.where(force > 1.0, 0.0, s["air"] + 0.01)
        # 84 stand-in terms: kernels on tracking errors, rates, torques, limits, forces
        feats = jp.concatenate([v[:, :6], grav, force / 900, air, act - s["prev"], q - stance, v[:, 6:] * 0.1,
                                d.actuator_force / 100], -1)
        w = jp.linspace(0.1, 1.0, 84)
        terms = jp.stack([w[i] * jp.exp(-jp.square(feats[:, (i * 5) % feats.shape[1]::7]).sum(-1) / (0.1 + 0.02 * i))
                          for i in range(84)], -1)
        done = (d.qpos[:, 2] < 0.6) | (grav[:, 2] > -0.5) | ~jp.isfinite(d.qpos).all(-1)
        # arm goals: at most `draws` envs a step, multi-start solves on a fixed row count; the rest wait a step
        timer = jp.where(done, 0, s["timer"] - 1)
        _, rows = jax.lax.top_k(-timer, a.draws)
        due = timer[rows] <= 0
        gp = jax.random.uniform(k1, (a.draws, 2, 3), minval=jp.array([.05, -.2, -.28]), maxval=jp.array([.65, .65, .85]))
        gp = gp.at[:, 1, 1].multiply(-1)
        gq = jp.tile(jp.array([1., 0, 0, 0]), (a.draws, 2, 1))
        starts = 3
        sol = solve(chains, cols, 0.5 * jax.random.normal(k2, (a.draws * starts, 15)), jp.repeat(gp, starts, 0),
                    jp.repeat(gq, starts, 0), 20).reshape(a.draws, starts, 15)[:, 0]
        put = lambda x, new: x.at[rows].set(jp.where(due.reshape((-1,) + (1,) * (x.ndim - 1)), new, x[rows]))
        goal_p, goal_q, seed = put(s["goal_p"], gp), put(s["goal_q"], gq), put(seed, sol)
        timer = put(timer, jax.random.randint(k3, (a.draws,), 400, 800))
        # masked reset
        rq = jp.tile(q0, (N, 1)).at[:, 7:].add(0.05 * jax.random.normal(k3, (N, nj)))
        mk = lambda new, old: jp.where(done.reshape((-1,) + (1,) * (old.ndim - 1)), new, old)
        d = d.replace(qpos=mk(rq, d.qpos), qvel=mk(0.0, d.qvel), qacc_warmstart=mk(0.0, d.qacc_warmstart))
        noise = jax.random.normal(k2, (N, 2 * nj + 6))
        obs = jp.concatenate([jp.concatenate([v[:, :6], q, v[:, 6:]], -1) + 0.01 * noise, grav, act, goal_p.reshape(N, -1),
                              goal_q.reshape(N, -1), seed, s["cmd"]], -1)
        s = dict(d=d, hist=hist, delay=s["delay"], goal_p=goal_p, goal_q=goal_q, seed=seed, timer=timer, air=air,
                 cmd=s["cmd"], prev=act, sums=mk(0.0, s["sums"] + terms), key=key)
        return s, (obs, terms.sum(-1) * 0.01, done)

    step = jax.jit(step, donate_argnums=0)
    s = jax.jit(init)(jax.random.PRNGKey(0))
    acts = a.noise * jax.random.normal(jax.random.PRNGKey(1), (16, N, nj))
    t = time.perf_counter()
    s, out = step(s, acts[0])
    jax.block_until_ready(out)
    print(f"compile + first step {time.perf_counter() - t:.1f} s", flush=True)
    for i in range(50):
        s, out = step(s, acts[i % 16])
    jax.block_until_ready(out)
    ts, dn = [], 0.0
    for i in range(a.steps):
        t = time.perf_counter()
        s, out = step(s, acts[i % 16])
        jax.block_until_ready(out)
        ts.append(time.perf_counter() - t)
        if i % 50 == 0:
            dn += float(out[2].mean())
    ts = np.array(ts) * 1e3
    d = s["d"]
    bad = int((~jp.isfinite(d.qpos).all(-1)).sum())
    print(f"colliders={a.colliders} noise={a.noise}: non-finite envs {bad}, max |qvel| {float(jp.abs(d.qvel).max()):.0f}")
    print(f"N={N} {a.hz} Hz draws={a.draws} iters={a.iters} graph={a.graph} physics_only={a.physics_only}: median {np.median(ts):.1f} ms, "
          f"mean {ts.mean():.1f}, p95 {np.percentile(ts, 95):.1f} ms per policy step; done/step {dn / (a.steps / 50):.4f}, "
          f"obs {out[0].shape}, finite {bool(jp.isfinite(out[0]).all())}, pelvis z {float(jp.median(s['d'].qpos[:, 2])):.2f}")


if __name__ == "__main__":
    main()
