"""Run a policy trained in Isaac Lab in this environment, sampling its actions as in training, and compare the tracking
metrics and every reward term with what the run logged in Isaac at that step. The strongest check of the env as a whole.

    python source/locomanipulation_mjx/scripts/isaac_policy_here.py --checkpoint <run>/checkpoints/agent_124800.pt

Isaac Lab logs a term's sum over an episode over 300 s, at episode ends; here its mean rate: the logged value is divided
by the mean episode length over 300 s. Episodes that end in falls weigh differently in the two, so expect a few percent."""
import argparse
import glob
import time
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import torch

from locomanipulation_mjx import config, ppo
from locomanipulation_mjx.env import AGENTS, Env

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True, type=Path)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--warmup", type=int, default=1200, help="steps before measuring: the starts and the metrics' ring")
ap.add_argument("--steps", type=int, default=1500)
a = ap.parse_args()
run, at = a.checkpoint.parents[1], int(a.checkpoint.stem.split("_")[1])
cfg = config.load(100)
env = Env(torch.load(run / "arm_goal_pool.pt", map_location="cpu", weights_only=False), a.envs, seed=1, cfg=cfg)
S, out = env.init(jax.random.PRNGKey(0))
obs = out["obs"]
learner = ppo.Learner(cfg, {k: v.shape[1] for k, v in obs.items()}, {"legs": 12, "arms": 15}, a.envs)
s = jax.tree.map(lambda x: x.astype(jp.float32), ppo.from_torch(learner.init(jax.random.PRNGKey(0)), torch.load(a.checkpoint, map_location="cpu", weights_only=False)))
# the curriculum as the run had it at that step, the ramps complete
state = torch.load(run / f"curriculum/state_{at}.pt", map_location="cpu", weights_only=False)["env_state"]
fixed = {k: int(state["base_velocity"][f"{k}_kernel_stage"]) for k in ("lin", "ang")}
held = lambda: ({k: jp.full((), v, jp.int32) for k, v in fixed.items()}, jp.full((), level, jp.int32))  # noqa: E731  (new arrays: a step takes its input state over)
level = int(state["arm_targets"]["curriculum_level"])
S["warm"].update(enabled=jp.asarray(bool(state["arm_goals_enabled"])), enabled_at=jp.asarray(-10**6, jp.int32))
S["velocity"]["all"]["stage"], S["goals"]["all"]["level"] = held()
S["env"]["delay"] = jax.random.randint(jax.random.PRNGKey(5), (a.envs,), cfg["action_delay_range"][0], cfg["action_delay_range"][1] + 1)
memory = learner.memory()


def step(S, s, memory, obs, key):
    act, new = learner.act(s, obs, memory, key)
    S, out = env._step(S, act["action"], act["mean"])
    # hold the curriculum where Isaac had it
    S["velocity"]["all"]["stage"], S["goals"]["all"]["level"] = held()
    return S, jax.tree.map(lambda x: x * ~(out["terminated"] | out["timeout"])[:, None], new), out["obs"], out["log"]


step, logs, t = env.jit(step, donate=(0,)), [], time.time()
for i in range(a.warmup + a.steps):
    S, memory, obs, log = step(S, s, memory, obs, jax.random.PRNGKey(1000 + i))
    if i >= a.warmup:
        logs.append(log)
logs = jax.device_get(logs)
mean = lambda f: float(np.mean([f(x) for x in logs]))  # noqa: E731
print(f"[HERE] {a.checkpoint.name}: {a.envs} envs, {a.steps} steps after {a.warmup}, {time.time() - t:.0f} s; stages {list(fixed.values())}, goal level {level}")

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

ev = EventAccumulator(sorted(glob.glob(str(run / "events*")))[0], size_guidance={"scalars": 0})
ev.Reload()


def isaac(tag, width=3000):
    v = [e.value for e in ev.Scalars(tag) if abs(e.step - at) <= width]
    return float(np.nanmean(v))


length = isaac("Episode / Total timesteps (mean)") * env.step_dt
print(f"{'':32s}{'Isaac':>10s}{'here':>10s}")
for k in ("cos", "lin_err", "ang_err", "turn_sense", "speed_ratio", "turn_ratio"):
    print(f"{k:32s}{isaac(f'Metrics/sport/{k}'):10.3f}{logs[-1]['sport'][k]:10.3f}")
falls = isaac("Episode_Termination/fell") if "Episode_Termination/fell" in ev.Tags()["scalars"] else float("nan")
print(f"{'falls, % of steps':32s}{'':>10s}{100 * mean(lambda x: x['fell']):10.4f}   (Isaac: mean episode {length:.0f} s, {falls:.2f} of episodes end in one)")
for i, b in enumerate(AGENTS):
    print(f"{b}: reward rate per s, weighted")
    for j, name in enumerate(env.rewards[b].names):
        here, tag = mean(lambda x: x["terms"][b][j]), f"Episode_Reward/{b}/{name}"
        there = isaac(tag) * 300.0 / length
        mark = "  <--" if abs(here - there) > 0.15 * max(abs(there), 0.1) and abs(here - there) > 0.02 else ""
        print(f"  {name:30s}{there:10.4f}{here:10.4f}{mark}")
