"""Time the real env step: python env_speed.py --pool <run>/arm_goal_pool.pt [--envs 4096] [--steps 200]"""
import argparse
import time

import jax
import jax.numpy as jp
import numpy as np
import torch

from locomanipulation_mjx.env import Env

ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--slots", type=int, default=96)
ap.add_argument("--noise", type=float, default=0.3)
ap.add_argument("--colliders", default="isaac")
a = ap.parse_args()
t = time.perf_counter()
env = Env(torch.load(a.pool, map_location="cpu", weights_only=False), a.envs, slots=a.slots, colliders=a.colliders)
print(f"built {time.perf_counter() - t:.1f} s", flush=True)
s, out = env.init(jax.random.PRNGKey(0))
print({k: v.shape for k, v in out["obs"].items()}, f"init {time.perf_counter() - t:.1f} s", flush=True)
acts = a.noise * jax.random.normal(jax.random.PRNGKey(1), (16, a.envs, 27))
times, logs = [], []
for i in range(a.steps + 20):
    t = time.perf_counter()
    s, out = env.step(s, acts[i % 16], jp.zeros((a.envs, 27)))
    jax.block_until_ready(out)
    times.append(time.perf_counter() - t)
    logs.append(jax.device_get({k: v for k, v in out["log"].items() if k not in ("terms", "sport", "stage", "trip")}))
print(f"first step {times[0]:.1f} s")
ms = 1e3 * np.array(times[20:])
print(f"N={a.envs}: median {np.median(ms):.2f} ms, mean {ms.mean():.2f}, p95 {np.percentile(ms, 95):.2f} ms per env step")
for k in ("fell", "ended", "broken", "episode_s", "waiting", "waiting_new", "waiting_max_s", "contacts", "rows_max", "foot_force_max", "pos_error"):
    v = np.array([x[k] for x in logs], float)
    print(f"  {k}: mean {np.nanmean(v):.4g}, max {np.nanmax(v):.4g}")
print("  reward", {k: float(np.mean([x["reward"][k] for x in logs])) for k in ("legs", "arms")}, "finite obs", {k: bool(jp.isfinite(v).all()) for k, v in out["obs"].items()})
print("  terms", {b: {n: round(float(v), 3) for n, v in zip(env.rewards[b].names, out["log"]["terms"][b])} for b in ("legs", "arms")})
print("  GPU peak (JAX only) GB", round((jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**30, 2))
