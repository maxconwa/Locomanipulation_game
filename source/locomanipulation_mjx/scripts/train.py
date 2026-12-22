"""Train LocoManip-Marl-Paper-v0 on MuJoCo Warp and JAX: main's recipe, from the config snapshot.

    python source/locomanipulation_mjx/scripts/train.py --name <name> --pool <a run>/arm_goal_pool.pt [--seed 42]

A run folder is main's: checkpoints/agent_<env steps>.pt, params/env.yaml, task.txt, arm_goal_pool.pt, curriculum/, so the
MuJoCo evals and export_marl.py read it as any other. params/backend.txt names the simulator."""
import argparse
import json
import shutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from locomanipulation_mjx import config, ppo
from locomanipulation_mjx.env import AGENTS, FORCE_BINS, Env
from locomanipulation_mjx.shared import REPO

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--pool", required=True, type=Path, help="arm_goal_pool.pt of a run of the paper task")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--steps", type=int, default=None, help="env steps; default: the recipe's 200,016")
ap.add_argument("--checkpoint_every", type=int, default=None)
ap.add_argument("--minutes", type=float, default=None, help="stop after this long, with a checkpoint")
ap.add_argument("--family", default="PPO")
ap.add_argument("--logs", type=Path, default=REPO / "logs/skrl/locomanip_marl")
a = ap.parse_args()

cfg = config.load(100)
agent, rollout = cfg["agent"]["agent"], cfg["agent"]["agent"]["rollouts"]
steps = a.steps or cfg["agent"]["trainer"]["timesteps"]
every = a.checkpoint_every or agent["experiment"]["checkpoint_interval"]
run = a.logs / f"{a.family}-{datetime.now():%Y-%m-%d_%H%M}_{a.name}"
if run.exists():
    raise SystemExit(f"{run} exists: a run of this name started this minute")
for d in ("params", "checkpoints", "curriculum"):
    (run / d).mkdir(parents=True)
shutil.copy(a.pool, run / "arm_goal_pool.pt")
full = json.loads(json.dumps(cfg).replace("<repo>", str(REPO)))
(run / "params/env.yaml").write_text(yaml.safe_dump({k: v for k, v in {**full, "seed": a.seed, "log_dir": str(run)}.items() if k not in ("agent", "sources")}, sort_keys=False))
(run / "params/agent.yaml").write_text(yaml.safe_dump({**full["agent"], "seed": a.seed}, sort_keys=False))
(run / "params/task.txt").write_text("LocoManip-Marl-Paper-v0\n")
(run / "params/hydra_overrides.txt").write_text(f"env.sim.dt={cfg['sim']['dt']}\nenv.decimation={cfg['decimation']}\n")
git = lambda *c: subprocess.run(["git", "-C", str(REPO), *c], capture_output=True, text=True).stdout.strip()  # noqa: E731
(run / "params/backend.txt").write_text(f"locomanipulation_mjx (MuJoCo Warp + JAX)\ncommit {git('rev-parse', 'HEAD')}{' with local changes' if git('status', '--porcelain') else ''}\n")

env = Env(torch.load(a.pool, map_location="cpu", weights_only=False), a.envs, seed=a.seed, cfg=cfg)
key = jax.random.PRNGKey(a.seed)
S, out = env.init(jax.random.fold_in(key, 1))
obs, lam = out["obs"], out["lambda_next"]
sizes = {k: v.shape[1] for k, v in obs.items()}
learner = ppo.Learner(cfg, sizes, {"legs": 12, "arms": 15}, a.envs)
s, memory = learner.init(jax.random.fold_in(key, 2)), learner.memory()
cut = {"legs": slice(0, 12), "arms": slice(12, 27)}


def act_and_step(S, s, memory, obs, lam, key, roll, t):
    """One env step, its record written into row t of the rollout."""
    act, new = learner.act(s, obs, memory, key)
    S, out = env._step(S, act["action"], act["mean"])
    over = out["terminated"] | out["timeout"]
    row = {"obs": obs, "action": {a: act["action"][:, cut[a]] for a in AGENTS}, "log_prob": act["log_prob"], "value": act["value"],
           "streams": learner.streams(s, out, out["obs"]["critic"]), "lambda": out["lambda"],
           "terminated": out["terminated"].astype(jp.float32), "truncated": out["timeout"].astype(jp.float32), "log": out["log"]}
    if roll is None:  # only the shapes are asked for
        return row
    roll = jax.tree.map(lambda whole, x: whole.at[t].set(x), roll, row)
    return S, jax.tree.map(lambda x: x * ~over[:, None], new), out["obs"], out["lambda_next"], roll


def learn(s, roll, first, obs, lam, warm):
    """The update, and the rollout's log in means and peaks."""
    log = dict(roll["log"])
    s, learned = learner.update(s, {**{k: v for k, v in roll.items() if k != "log"}, "memory": first}, obs["critic"], lam, warm)
    counts, sums = log.pop("foot_force_counts").sum(0), {k: log.pop(k) for k in ("ended", "episode_s", "episode_return")}
    ended = jp.maximum(sums["ended"].sum(), 1)
    peaks = {k: log[k].max() for k in ("waiting", "waiting_max_s", "rows_max", "foot_force_max")}
    mean = jax.tree.map(lambda x: x.astype(jp.float32).mean(0), log)
    last = jax.tree.map(lambda x: x[-1], {k: log[k] for k in ("sport", "stage", "level", "enabled", "ramp")})
    return s, {**mean, **last, "peaks": peaks, "counts": counts, "ended": sums["ended"].sum(), "episode_s": (sums["episode_s"] * sums["ended"]).sum() / ended,
               "episode_return": (sums["episode_return"] * sums["ended"][:, None]).sum(0) / ended, "learned": learned,
               "finite": jp.isfinite(obs["critic"]).all() & jp.isfinite(s["legs"]["params"]["policy"]["log_std"]).all()}


# One compiled step called 48 times, not one compiled loop: the env inside a lax.scan of 48 had not finished compiling after
# 9 minutes (2 CPU cores; the step alone takes about one). The loop costs a dispatch a step.
shape = jax.eval_shape(lambda *x: act_and_step(*x, None, 0), S, s, memory, obs, lam, key)
roll = jax.tree.map(lambda x: jp.zeros((rollout, *x.shape), x.dtype), shape)
act_and_step, learn = env.jit(act_and_step, donate=(0, 6)), jax.jit(learn, donate_argnums=0)


def iteration(S, s, memory, obs, lam, key, roll):
    """One rollout and the update from it."""
    first = memory
    for t, k in enumerate(jax.random.split(key, rollout)):
        S, memory, obs, lam, roll = act_and_step(S, s, memory, obs, lam, k, roll, t)
    s, log = learn(s, roll, first, obs, lam, ~S["warm"]["enabled"])
    return S, s, memory, obs, lam, log, roll


def percentile(counts, q):
    """Of the forces of feet on the ground (over 1 N), to a bin of 25 N."""
    c = np.cumsum(counts[1:])
    return float(FORCE_BINS[1:][min(np.searchsorted(c, q * c[-1]), len(c) - 1)]) if c[-1] else 0.0


def save(at, S):
    torch.save(ppo.to_torch(jax.device_get(s), learner.cap), run / f"checkpoints/agent_{at}.pt")
    w, stage = S["warm"], S["velocity"]["all"]["stage"]
    state = {"base_velocity": {f"{k}_kernel_stage": torch.tensor(int(stage[k])) for k in ("lin", "ang")}, "arm_goals_enabled": bool(w["enabled"]),
             "action_accel_started": bool(w["enabled"]), "arm_targets": {"curriculum_level": torch.tensor(int(S["goals"]["all"]["level"])), "goal_widen": None}}
    for name in (f"state_{at}.pt", "state_latest.pt"):
        torch.save({"env_state": state}, run / "curriculum" / name)


writer, stop = SummaryWriter(str(run)), []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
signal.signal(signal.SIGINT, lambda *_: stop.append(1))
print(f"[TRAIN] {run}\n[TRAIN] {steps} steps x {a.envs} envs, observations {sizes}", flush=True)
began, saved, enabled = time.time(), 0, False
for it in range(-(-steps // rollout)):
    t = time.time()
    S, s, memory, obs, lam, log, roll = iteration(S, s, memory, obs, lam, jax.random.fold_in(key, 100 + it), roll)
    log = jax.device_get(log)
    ms, at = 1e3 * (time.time() - t) / rollout, (it + 1) * rollout
    if it == 0:
        print(f"[TRAIN] compiled in {time.time() - t:.0f} s", flush=True)
        began = time.time()
    put = lambda k, v: writer.add_scalar(k, float(v), at)  # noqa: E731
    force = {f"p{q}": percentile(log["counts"], q / 100) for q in (50, 95, 99)}
    for i, b in enumerate(AGENTS):
        terms = dict(zip(env.rewards[b].names, log["terms"][b]))
        for k, v in terms.items():
            put(f"Reward_per_step/{b}/{k}", v)
        put(f"Reward / Per step ({b})", log["reward"][b])
        put(f"Reward / Episode ({b})", log["episode_return"][i])
        put(f"Safety/trip_starts_{b}", log["trip"][b])
        for k, v in log["learned"][b].items():
            put(f"Learning/{b}/{k}", v)
        if b == "legs":
            paid = sum(max(v, 0.0) for v in terms.values())
            put("Foot_force/term_share_of_positive", terms["feet_contact_forces"] / max(paid, 1e-9))
    for k, v in force.items():
        put(f"Foot_force/{k}", v)
    for k in ("fell", "timeout", "broken", "episode_s", "ended", "pos_error", "rot_error", "contacts", "waiting", "waiting_new", "level", "enabled", "ramp", "command_speed"):
        put(f"Env/{k}", log[k])
    for group in ("sport", "stage", "peaks"):
        for k, v in log[group].items():
            put(f"{ {'sport': 'Metrics/sport', 'stage': 'Curriculum/stage', 'peaks': 'Peaks'}[group]}/{k}", v)
    put("Stats/ms_per_env_step", ms)
    if not log["finite"]:
        save(at, S)
        raise SystemExit(f"[TRAIN] non-finite at step {at}")
    if log["enabled"] and not enabled:
        enabled = True
        print(f"[TRAIN] warm start over by step {at}", flush=True)
    if it % 10 == 0 or it < 3:
        m = log["sport"]
        print(f"[TRAIN] {at:7d} {ms:5.1f} ms/step  reward {log['reward']['legs']:+.4f} {log['reward']['arms']:+.4f}  episode {log['episode_s']:6.1f} s  falls {100 * log['fell']:.3f} %/step"
              f"  lin_err {m['lin_err']:.2f} cos {m['cos']:.2f} ang_err {m['ang_err']:.2f} turn {m['turn_sense']:.2f}  wrist {100 * log['pos_error']:.1f} cm  foot p99 {force['p99']:.0f} N"
              f"  kl {log['learned']['legs']['kl']:.4f} lr {log['learned']['legs']['lr']:.1e} std {log['learned']['legs']['std']:.2f}  rows {log['peaks']['rows_max']}  waiting {100 * log['waiting']:.2f} %"
              f"  broken {log['broken']:.2f}", flush=True)
    if at - saved >= every:
        save(at, S)
        saved = at
    if stop or (a.minutes and time.time() - began > 60 * a.minutes):
        break
if saved != at:
    save(at, S)
writer.close()
print(f"[TRAIN] done at step {at}: {(time.time() - began) / 60:.1f} min, {1e3 * (time.time() - began) / max(at - rollout, 1):.1f} ms per env step over all", flush=True)
