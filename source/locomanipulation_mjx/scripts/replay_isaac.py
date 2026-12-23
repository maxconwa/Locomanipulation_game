"""Replay record_isaac.py's motor targets in MuJoCo Warp from the recorded states, and compare what the robot does.

    python source/locomanipulation_mjx/scripts/replay_isaac.py replay.npz [--substeps 1] [--solref 0.02 1]

The PD runs on this simulator's own state, as on the robot, so an error feeds back as it would in training. `nudged` is the
same simulator from a start off by encoder-sized noise (0.003 rad, 0.03 rad/s): how fast two near-identical robots part."""
import argparse

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import warp
from mujoco import mjx

from locomanipulation_mjx import actuation, bodies, config, contacts, model
from locomanipulation_mjx.env import FEET
from locomanipulation_mjx.maths import quat_apply_inverse

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--substeps", type=int, default=1, help="physics steps per 10 ms, the PD at each")
ap.add_argument("--solref", type=float, nargs=2, default=None, help="contact time constant (s) and damping ratio")
ap.add_argument("--iterations", type=int, default=20)
ap.add_argument("--window", type=int, default=50)
ap.add_argument("--colliders", default="isaac")
ap.add_argument("--robots", type=int, default=None, help="only this many of the recorded robots, spread evenly")
ap.add_argument("--inner", type=int, default=1, help="MuJoCo steps per physics step, the torques held")
ap.add_argument("--soles", default="mesh", choices=["mesh", "points"])
a = ap.parse_args()
r, cfg = dict(np.load(a.npz)), config.load(100)
if a.robots:
    some = np.linspace(0, r["q"].shape[1] - 1, a.robots).astype(int)
    r.update({k: r[k][:, some] for k in ("root", "vel", "q", "dq", "target", "torque", "feet", "done", "command")}, **({"still": r["still"][some]} if "still" in r else {}))
cfg["sim"]["dt"] = 0.01 / a.substeps
m = model.training_spec(cfg, a.colliders, a.soles).compile()
m.opt.iterations, m.opt.ls_iterations, m.opt.timestep = a.iterations, 30, cfg["sim"]["dt"] / a.inner
m.opt.cone, m.opt.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 20.0  # as Env
m.dof_damping[:6] = 0.0  # the MJCF's default sits on the free joint too; randomize.startup clears it in training
joints = [m.joint(j).name for j in range(1, m.njnt)]
order = [list(r["joints"]).index(j) for j in joints]
motors, friction = actuation.nominal(cfg, joints), cfg["events"]["joint_friction"]["params"]
for k, x in (("kp", "kp"), ("kd", "kd"), ("armature", "armature")):
    assert np.allclose(motors[x], r[k][order], rtol=1e-5), k
for i, j in enumerate(joints):
    m.dof_frictionloss[6 + i], m.dof_damping[6 + i] = friction["coulomb_nm"][j], friction["viscous_nms"].get(j, 0.0)
robot = m.geom_bodyid > 0
m.geom_friction[robot, 0] = float(r["friction"])
if a.solref:
    m.geom_solref[:] = a.solref
fk = bodies.Bodies(m, ["pelvis", "torso_link"])
links = [model.mjcf_name(x) for x in cfg["rewards"]["legs"]["self_collision"]["params"]["filter_link_names"]]
read = contacts.Contacts(m, links, [(links[0], links[1])], FEET)

T, E = r["q"].shape[:2]
starts = np.arange(0, T - a.window, a.window)
cut = lambda k: np.concatenate([r[k][t:t + a.window + 1] for t in starts], 1)  # noqa: E731  (window + 1, starts x envs, ...)
rec = {k: cut(k) for k in ("root", "vel", "q", "dq", "target", "torque", "feet", "done", "command")}
rec.update({k: rec[k][..., order] for k in ("q", "dq", "target", "torque")})
ok = ~rec["done"][:-1].any(0)
N = len(ok)


def start(noise):
    rng = np.random.default_rng(0)
    root, v, w = rec["root"][0], rec["vel"][0, :, :3], rec["vel"][0, :, 3:]
    quat = jp.asarray(root[:, 3:7])
    com = np.asarray(quat_apply_inverse(quat * jp.array([1.0, -1, -1, -1]), jp.tile(jp.asarray(fk.com[0], jp.float32), (N, 1))))
    qpos = np.concatenate([root, rec["q"][0] + noise * rng.normal(0, 0.003, (N, 27))], 1)
    qvel = np.concatenate([v - np.cross(w, com), np.asarray(quat_apply_inverse(quat, jp.asarray(w))), rec["dq"][0] + noise * rng.normal(0, 0.03, (N, 27))], 1)
    return jp.asarray(qpos, jp.float32), jp.asarray(qvel, jp.float32)


# on the CPU Warp has no graphs to record
mjx_graph = None if jax.default_backend() == "gpu" else warp.JaxCallableGraphMode.NONE
mx = mjx.put_model(m, impl="warp", graph_mode=mjx_graph)
blank = mjx.make_data(m, impl="warp", naconmax=32 * N, naccdmax=32 * N, njmax=400)
vstep, hard = jax.vmap(mjx.step, in_axes=(None, 0)), jp.asarray(motors["implicit"])


def one(d, target):
    feet = 0.0
    for _ in range(a.substeps):
        q, dq = d.qpos[:, 7:], d.qvel[:, 6:]
        tau = actuation.pd(target, q, dq, motors["kp"], motors["kd"], motors["effort"]).astype(q.dtype)
        d = d.replace(ctrl=jp.where(hard, target, tau))
        for _ in range(a.inner):
            d = vstep(mx, d)
            feet = feet + read(d, N)[0] / (a.substeps * a.inner)
    v = fk(d.qpos, d.qvel)
    return d, (d.qpos, d.qvel[:, 6:], v.vel[:, 0], v.omega[:, 0], tau, feet)


@jax.jit
def run(qpos, qvel, targets):
    return jax.lax.scan(one, jax.vmap(lambda q, v: blank.replace(qpos=q, qvel=v))(qpos, qvel), targets)[1]


targets = jp.asarray(rec["target"][:-1], jp.float32)
ours, nudged = ([np.asarray(x) for x in run(*start(k), targets)] for k in (0.0, 1.0))
isaac = [np.concatenate([rec["root"][1:], rec["q"][1:]], 2), rec["dq"][1:], rec["vel"][1:, :, :3], rec["vel"][1:, :, 3:], rec["torque"][:-1], rec["feet"][:-1]]
legs = np.array([any(k in j for k in ("hip", "knee", "ankle")) for j in joints])


def tilt(x):
    q = x[0][..., 3:7]
    g = np.stack([2 * (q[..., 1] * q[..., 3] - q[..., 0] * q[..., 2]), 2 * (q[..., 2] * q[..., 3] + q[..., 0] * q[..., 1])], -1)
    return np.degrees(np.arcsin(np.clip(g, -1, 1)))


def gaps(x, y):
    rms = lambda d: np.sqrt((d ** 2).mean(-1))  # noqa: E731
    return {"leg joints, deg": np.degrees(rms((x[0] - y[0])[..., 7:][..., legs])), "arm joints, deg": np.degrees(rms((x[0] - y[0])[..., 7:][..., ~legs])),
            "pelvis position, cm": 100 * np.linalg.norm((x[0] - y[0])[..., :3], axis=-1), "pelvis height, cm": 100 * np.abs((x[0] - y[0])[..., 2]),
            "pelvis tilt, deg": np.linalg.norm(tilt(x) - tilt(y), axis=-1), "pelvis speed, m/s": np.linalg.norm(x[2] - y[2], axis=-1),
            "leg joint speed, rad/s": rms((x[1] - y[1])[..., legs]), "leg torque, N m": rms((x[4] - y[4])[..., legs])}


print(f"{N} windows of {a.window * 10} ms, {ok.sum()} without a reset; walking {(np.linalg.norm(rec['command'][0], axis=1) > 0.05).mean():.0%};"
      f" substeps {a.substeps}, solref {m.geom_solref[1]}, colliders {a.colliders}")
at = [0, 4, 9, 24, a.window - 1]
print(f"{'median gap after':26s}" + "".join(f"{10 * (t + 1):>16d} ms" for t in at) + "\n" + " " * 26 + "".join(f"{'Isaac / nudged':>19s}" for _ in at))
g, h = gaps(ours, isaac), gaps(ours, nudged)
for k in g:
    print(f"{k:26s}" + "".join(f"{np.median(g[k][t, ok]):>11.3g} /{np.median(h[k][t, ok]):>6.2g}" for t in at))
groups = {"still": r["still"], "noise": ~r["still"]} if "still" in r else {"all": np.ones(E, bool)}  # record_noise.py's halves
for name, half in groups.items():
    pick = ok & np.tile(half, len(starts))
    print(f"joint speed rms over the windows, rad/s, Isaac / here ({name}, {pick.sum()} windows): " + ", ".join(
        f"{j.replace('_joint', '')} {np.sqrt((isaac[1][:, pick, i] ** 2).mean()):.2f} / {np.sqrt((ours[1][:, pick, i] ** 2).mean()):.2f}"
        for i, j in enumerate(joints)))
low = lambda x: (x[0][-1, ok, 2] < 0.7).mean()  # noqa: E731
print(f"pelvis under 0.7 m at the end: Isaac {low(isaac):.2%}, here {low(ours):.2%}, nudged {low(nudged):.2%}")
fz = {n: x[5][:, ok][..., 2] for n, x in (("Isaac", isaac), ("here", ours))}
size = {n: np.linalg.norm(x[5][:, ok], axis=-1) for n, x in (("Isaac", isaac), ("here", ours))}
for n in fz:
    on = fz[n] > 10.0
    land = on[1:] & ~on[:-1]
    print(f"{n:6s} foot force: total / weight {fz[n].sum(-1).mean() / (r['masses'].sum() * 9.81):.3f}, on the ground {on.mean():.1%}, median while on {np.median(fz[n][on]):.0f} N,"
          f" 95 / 99 / 99.9 % {np.percentile(size[n][on], 95):.0f} / {np.percentile(size[n][on], 99):.0f} / {np.percentile(size[n][on], 99.9):.0f} N, over 900 N {(size[n] > 900).mean():.2%},"
          f" excess over 900 N per step {np.maximum(size[n] - 900, 0).sum(-1).mean():.2f} N, first contact step median {np.median(size[n][1:][land]):.0f} N")
same = (fz["Isaac"] > 10) == (fz["here"] > 10)
print("feet's contact state the same:", ", ".join(f"{10 * (t + 1)} ms {same[t].mean():.1%}" for t in at),
      f"| first-step force correlation {np.corrcoef(fz['Isaac'][0].ravel(), fz['here'][0].ravel())[0, 1]:.3f}")
