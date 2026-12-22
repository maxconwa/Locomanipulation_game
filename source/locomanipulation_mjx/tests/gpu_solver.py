"""The arms' kinematics and solver in float32 on the GPU, at the row counts training uses: 4096 envs a step, 288 and 768 for new
goals (3 starts and 8 segment tries x 96 slots). The truth is the CPU in double precision, which tests/ checks against main's
code; the GPU may be off by what float32 costs on the CPU too (near-singular arms), no more. Not part of the default tests,
which force the CPU: python source/locomanipulation_mjx/tests/gpu_solver.py [rows ...]"""
import os
import sys
import time

os.environ["JAX_PLATFORMS"] = "cuda,cpu"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)  # for the truth; the runs compared are given float32
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402

from locomanipulation_mjx import config, shared  # noqa: E402
from locomanipulation_mjx.kinematics import Arms, main_kinematics  # noqa: E402

cfg = config.load(100)
c, names = cfg["commands"]["arm_targets"], cfg["actions"]["arm_pos"]["joint_names"]
stops = shared.asset("h1_2_limits").load_stops()
low, high = (np.array([0.9 * stops[n][i] for n in names], np.float32) for i in (0, 1))
arms, rng, bad = Arms(main_kinematics()), np.random.default_rng(0), 0
cpu, gpu = jax.devices("cpu")[0], jax.devices("gpu")[0]


def solve(goal, q):
    return arms.solve(goal, q, jp.asarray(low), jp.asarray(high), c["step_solve_iters"], c["solve_damping"], c["solve_rot_weight"],
                      torso_weight=c["solve_torso_weight"], center=c["solve_torso_center_gain"])


def on(device, f, *x):
    with jax.default_device(device):
        t, g = time.perf_counter(), jax.jit(f)
        x = [jax.device_put(a, device) for a in x]
        out = jax.block_until_ready(g(*x))
        t, start = time.perf_counter() - t, time.perf_counter()
        for _ in range(20):
            jax.block_until_ready(g(*x))
        return np.asarray(out), t, (time.perf_counter() - start) / 20


for n in [int(x) for x in sys.argv[1:]] or [288, 768, 4096]:
    # bent elbows, a joint in four on its limit (two thirds of Isaac's solutions have one there), a goal a few mm away
    q = np.clip(rng.uniform(0.7 * low, 0.7 * high, (n, 15)), low, high)
    q[:, 0] *= 0.2
    q = np.where(rng.random((n, 15)) < 0.25 * (np.arange(15) > 0), np.where(rng.random((n, 15)) < 0.5, low, high), q).astype(np.float32)
    goal = on(cpu, arms.wrists, np.clip(q + rng.normal(0, 0.005, q.shape), low, high).astype(np.float32))[0]
    for name, f, x, far in (("wrists", arms.wrists, (q,), 1e-3), ("solve", solve, (goal, q), 0.1)):
        (host, _, _), (got, compiled, each) = on(cpu, f, *x), on(gpu, f, *x)
        want = on(cpu, f, *(a.astype(np.float64) for a in x))[0]
        assert want.dtype == np.float64 and got.dtype == host.dtype == np.float32
        gap, floor = (np.abs(v - want).reshape(n, -1).max(1) for v in (got, host))
        ok = np.median(gap) < 2 * np.median(floor) and (gap > far).mean() <= (floor > far).mean() + 0.005
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:7s} {n:5d} rows, off the truth, GPU / CPU in float32: median {np.median(gap):.1e} / {np.median(floor):.1e},"
              f" over {far:g} {(gap > far).mean():.1%} / {(floor > far).mean():.1%}; {1e3 * each:.2f} ms a call, compiled in {compiled:.0f} s", flush=True)
sys.exit(bool(bad))
