"""MuJoCo Warp's contact forces, as contacts.py reads them, against C MuJoCo's on the same states. Not part of the
default tests: python source/locomanipulation_mjx/tests/gpu_contacts.py [elliptic]"""
import sys

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import warp
from mujoco import mjx

from locomanipulation_mjx import config, contacts, model
from locomanipulation_mjx.env import FEET

cfg, N = config.load(100), 64
m = model.training_spec(cfg).compile()
m.opt.iterations, m.opt.ls_iterations = 50, 50
m.opt.cone, m.opt.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC if "elliptic" in sys.argv else mujoco.mjtCone.mjCONE_PYRAMIDAL, 20.0 if "elliptic" in sys.argv else 1.0
links = [model.mjcf_name(x) for x in cfg["rewards"]["legs"]["self_collision"]["params"]["filter_link_names"]]
pairs = [(a, b) for i, a in enumerate(links) for b in links[i + 1:]]
read, rng, d = contacts.Contacts(m, links, pairs, FEET), np.random.default_rng(0), mujoco.MjData(m)
stance = {"hip_pitch": -0.375, "knee": 0.697, "ankle_pitch": -0.322}
q0 = np.array([next((v for k, v in stance.items() if k in m.joint(j).name), 0.0) for j in range(1, m.njnt)])
qpos = np.tile(np.r_[0, 0, 0.975, 1, 0, 0, 0, q0], (N, 1))
qpos[:, 7:] += rng.normal(0, 0.15, (N, 27)) * (np.arange(N)[:, None] % 2)        # half stand, half are bent
qpos[N // 2:, 7:] = rng.uniform(m.jnt_range[1:, 0], m.jnt_range[1:, 1], (N // 2, 27))  # and half in any pose at all
qpos[N // 2:, 2] = rng.uniform(0.3, 0.9, N // 2)
qvel = rng.normal(0, 0.2, (N, m.nv))
want = [np.zeros((N, 2, 3)), np.zeros((N, 3)), np.zeros((N, len(pairs), 3))]
for e in range(N):
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = qpos[e], qvel[e]
    mujoco.mj_step(m, d)
    f = np.zeros(6)
    for k in range(d.ncon):
        c = d.contact[k]
        mujoco.mj_contactForce(m, d, k, f)
        world = c.frame.reshape(3, 3).T @ f[:3]
        names = [m.body(m.geom_bodyid[g]).name for g in c.geom]
        for name, sign in zip(names, (-1, 1)):
            if name in FEET:
                want[0][e, FEET.index(name)] += sign * world
        if set(names) == {"world", "pelvis"}:
            want[1][e] += world * (1 if names[1] == "pelvis" else -1)
        if "world" not in names:
            i, j = (links.index(x) for x in names)
            want[2][e, pairs.index((links[min(i, j)], links[max(i, j)]))] += world * (1 if i <= j else -1)
want[2] = np.linalg.norm(want[2], axis=-1)
mx = mjx.put_model(m, impl="warp", graph_mode=None if jax.default_backend() == "gpu" else warp.JaxCallableGraphMode.NONE)
blank = mjx.make_data(m, impl="warp", naconmax=40 * N, naccdmax=40 * N, njmax=400)
data = jax.vmap(lambda q, v: blank.replace(qpos=q, qvel=v))(jp.asarray(qpos, jp.float32), jp.asarray(qvel, jp.float32))
data = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))(mx, data)
for name, a, b in zip(("feet", "pelvis", "pairs"), read(data, N), want):
    a = np.asarray(a)
    size, off = np.linalg.norm(b.reshape(N, -1), axis=1), np.linalg.norm((a - b).reshape(N, -1), axis=1)
    on = size > 1
    print(f"{name}: envs with force {on.sum()}, size median {np.median(size[on]) if on.any() else 0:.0f} N; relative difference median "
          f"{np.median(off[on] / size[on]) if on.any() else 0:.1%}, 90 % {np.percentile(off[on] / size[on], 90) if on.any() else 0:.1%}; "
          f"force where C MuJoCo has none: {off[~on].max() if (~on).any() else 0:.1f} N")
