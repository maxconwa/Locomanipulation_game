"""Train LocoManip-Marl-Paper-v0 on MuJoCo Warp and JAX: main's recipe, from the config snapshot.

    python source/locomanipulation_mjx/scripts/train.py --name <name> --pool <a run>/arm_goal_pool.pt [--seed 42]

A run folder is main's: checkpoints/agent_<env steps>.pt, params/env.yaml, task.txt, arm_goal_pool.pt, curriculum/, so the
MuJoCo evals and export_marl.py read it as any other. params/backend.txt names the simulator."""
import argparse
import json
import os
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

from locomanipulation_mjx import actuation, config, ppo, short_moves, target, waypoint
from locomanipulation_mjx.env import AGENTS, FORCE_BINS, FRICTIONS, Env
from locomanipulation_mjx.shared import REPO

SPEED_CAP = "joint speed cut to Isaac's limits after each MuJoCo step (no reaction on the other joints)"
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--pool", required=True, type=Path, help="arm_goal_pool.pt of a run of the paper task")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--steps", type=int, default=None, help="env steps; default: the recipe's 200,016")
ap.add_argument("--checkpoint_every", type=int, default=None)
ap.add_argument("--minutes", type=float, default=None, help="stop after this long, with a checkpoint")
ap.add_argument("--until", default=None, help="stop at this local time, 2026-12-22T05:40, with a checkpoint")
ap.add_argument("--note", default="", help="what a reader of the run must know; goes into its README.md")
ap.add_argument("--inner", type=int, default=1, help="MuJoCo steps per physics step, the torques held")
ap.add_argument("--soles", default="mesh", choices=["mesh", "points"], help="what the floor meets under the feet")
ap.add_argument("--speed_cap", action="store_true", help=SPEED_CAP + ": ankles 9, knees 14, hips 23 rad/s; without it no limits")
ap.add_argument("--grippers", default="mjcf", choices=["mjcf", "isaac"], help="whose gripper masses: the MJCF's, 0.51 kg a hand, or the ones Isaac trains with, 0.45")
ap.add_argument("--resume", type=Path, default=None, help="continue from this run's checkpoints/agent_<step>.pt, in a new run folder: --steps stays the total. "
                "Episodes, the tracking windows and the arm goals' counts start afresh")
ap.add_argument("--other_physics", action="store_true", help="with --resume or --start_from: go on although the physics line in that run's params/backend.txt is another one")
ap.add_argument("--resume_lr", type=float, nargs=2, default=None, metavar=("LEGS", "ARMS"), help="the learning rates to go on with where the checkpoint has no optimizer/ file (Adam then starts at zero)")
ap.add_argument("--friction", default="static", choices=FRICTIONS, help="which of Isaac's two coefficients holds a foot; stickslip: the static one until it slips, then the dynamic")
ap.add_argument("--short_moves", type=int, default=0, choices=[0, 1, 2, 3], help="short_moves.py: 1 practice, 2 the distance pays too, 3 the policy sees it too")
ap.add_argument("--target", action="store_true", help="target.py: the legs walk to targets (x, y, heading) instead of following a velocity command")
ap.add_argument("--waypoint", action="store_true", help="waypoint.py: targets for legs that go on from a policy trained on velocity commands; needs --start_from (or --resume)")
ap.add_argument("--start_from", type=Path, default=None, help="with --waypoint: a new run from this run's checkpoints/agent_<step>.pt, whose networks may have fewer inputs. "
                "Its step counter starts at 0; the warm start is over, the ramps, the kernels and the arm goals' level stand where they stood")
ap.add_argument("--critic_only_steps", type=int, default=waypoint.LEARN["critic_only_steps"], help="with --waypoint: at first only the critics learn, for this many steps")
ap.add_argument("--legs_lr", type=float, default=waypoint.LEARN["legs_lr"], help="with --waypoint: the legs' learning rate at the start")
ap.add_argument("--max_lr", type=float, default=waypoint.LEARN["max_lr"], help="with --waypoint: its upper limit")
ap.add_argument("--no_carry", action="store_true", help="with --waypoint: without the hidden force after stops")
ap.add_argument("--wide_kernel", type=float, default=0.0, metavar="SHARE", help="with --waypoint: this share of the pay for the asked walking speed under a kernel of "
                f"{waypoint.WIDE_STD} m/s, so that walking away costs more than standing")
ap.add_argument("--hand_goals", type=float, nargs=2, default=(0.0, 0.0), metavar=("POSTURES", "NEAR"), help="with --waypoint: these shares of the fresh hand goals are the "
                "block skills' postures, and pairs with both hands near or behind the body (waypoint.HAND_GOALS)")
ap.add_argument("--lost_targets", type=float, default=0.0, metavar="SHARE", help="with --waypoint: in this share of the targets it is taken away under way, for 2 to 20 s (waypoint.LOSING)")
ap.add_argument("--plain_speeds", type=float, default=0.0, metavar="SHARE", help="with --waypoint: this share of the time a plain speed command and no target, its 8 inputs 0 (waypoint.PLAIN)")
ap.add_argument("--slow_readings", type=float, default=0.0, metavar="SHARE", help="with --waypoint: this share of the episodes with readings 150 to 250 ms late (waypoint.SLOW)")
ap.add_argument("--step_targets", type=float, default=0.0, metavar="SHARE", help="with --waypoint: this share of the targets are steps of 5 to 35 cm (waypoint.STEPS)")
ap.add_argument("--long_stands", type=float, default=0.0, metavar="SHARE", help="with --waypoint: this share of the targets is held for 6 to 20 s, while the hand goals go on (waypoint.STANDS)")
ap.add_argument("--standing_costs", type=float, nargs=2, default=(0.0, 0.0), metavar=("TURN", "LIFT"), help="with --waypoint: what turning the pelvis and a foot off the ground cost a second, "
                "once nothing is asked (waypoint.STANDING)")
ap.add_argument("--tilt", type=float, default=0.0, metavar="DEG", help="with --waypoint: the reported pitch is off by up to this much, one draw an episode")
ap.add_argument("--arms_off", action="store_true", help="with --waypoint: the arms' learned correction stays 0, as BEST is deployed")
ap.add_argument("--late_cost", type=float, default=None, help=f"with --waypoint: the cost a second of being late, instead of {waypoint.COSTS['late']} (waypoint.COSTS, waypoint.ahead)")
ap.add_argument("--ramps_over", action="store_true", help="with --start_from: the checkpoint has no clock, a run of Isaac's, and its log shows that every ramp after the warm start had ended")
ap.add_argument("--scalers", type=Path, default=None, help="with --start_from: the new inputs' scalers from this params/new_inputs.json of a --measure run")
ap.add_argument("--njmax", type=int, default=400, help="room for constraint rows per robot; the run stops, with a checkpoint, once one needs 95 %% of it. 200: about a tenth faster")
ap.add_argument("--max_falls", type=float, default=None, help="falls per robot-minute: stop, with a checkpoint, if the mean of 1,000 steps is over it once the first 5,000 are past, or that of any 500 steps over 1.0")
ap.add_argument("--fade", action="store_true", help="stop, with a checkpoint, if the policy slowly gets worse (waypoint.fading)")
ap.add_argument("--measure", action="store_true", help="no update and no checkpoint: only what the policy does here, exploration noise included")
ap.add_argument("--short_start", type=int, default=None, help="for a smoke test: the short moves' (or every kind of target's) start in steps after the warm start's end; -1: from step 0")
ap.add_argument("--after_warm", type=int, default=None, help="end this many steps after the warm start's end instead of at --steps, which stays the cap")
ap.add_argument("--family", default="PPO")
ap.add_argument("--logs", type=Path, default=REPO / "logs/skrl/locomanip_marl")
a = ap.parse_args()
started, until = time.time(), datetime.fromisoformat(a.until).timestamp() if a.until else float("inf")

cfg = config.load(100)
if a.short_moves:
    cfg = short_moves.apply(cfg, a.short_moves)
    if a.short_start is not None:
        cfg["short_moves"]["start_steps"] = a.short_start
if a.target:
    cfg = target.apply(cfg)
    if a.short_start is not None:
        cfg["target"]["start_steps"] = a.short_start
only = [k for k in ("step_targets", "long_stands", "tilt", "arms_off", "ramps_over", "scalers") if getattr(a, k)] + ["standing_costs"] * any(a.standing_costs) + ["late_cost"] * (a.late_cost is not None)
if only and not a.waypoint:
    raise SystemExit(f"--{', --'.join(only)}: only with --waypoint")
if (a.ramps_over or a.scalers) and not a.start_from:
    raise SystemExit("--ramps_over and --scalers go with --start_from")
if a.waypoint:
    if a.target or a.short_moves or a.after_warm is not None or bool(a.start_from) == bool(a.resume):
        raise SystemExit("--waypoint goes with either --start_from or --resume, not with --target, --short_moves or --after_warm")
    if a.critic_only_steps % cfg["agent"]["agent"]["rollouts"]:
        raise SystemExit("--critic_only_steps: whole rollouts")
    cfg = waypoint.apply(cfg, not a.no_carry, wide=a.wide_kernel, hand_goals=a.hand_goals, lost=a.lost_targets, slow=a.slow_readings, plain_speeds=a.plain_speeds, steps=a.step_targets, long_stands=a.long_stands,
                         standing_costs=a.standing_costs, tilt=a.tilt, arms_off=a.arms_off, late=a.late_cost, critic_only_steps=a.critic_only_steps, legs_lr=a.legs_lr, max_lr=a.max_lr)
elif a.start_from:
    raise SystemExit("--start_from is for --waypoint")
agent, rollout = cfg["agent"]["agent"], cfg["agent"]["agent"]["rollouts"]
steps = a.steps or cfg["agent"]["trainer"]["timesteps"]
every = a.checkpoint_every or agent["experiment"]["checkpoint_interval"]
start = 0
if a.resume:
    start = int(a.resume.stem.rsplit("_", 1)[1])
    resumed = {"nets": torch.load(a.resume, map_location="cpu", weights_only=False),
               "env": torch.load(a.resume.parents[1] / f"curriculum/state_{start}.pt", map_location="cpu", weights_only=False)["env_state"]}
    adam = a.resume.parents[1] / f"optimizer/adam_{start}.pt"
    if adam.exists() == bool(a.resume_lr):
        raise SystemExit(f"{adam} {'exists: leave --resume_lr out' if adam.exists() else 'is missing: give --resume_lr'}")
    clock = {"step": start, **resumed["env"].get("clock", {})}
    if start % rollout or start >= steps or clock["step"] != start or (resumed["env"]["arm_goals_enabled"] and "enabled_at" not in clock):
        raise SystemExit("--resume takes a checkpoint at the end of a rollout, before --steps; one from after the warm start needs its clock in curriculum/")
if a.start_from:
    old = int(a.start_from.stem.rsplit("_", 1)[1])
    resumed = {"nets": torch.load(a.start_from, map_location="cpu", weights_only=False),
               "env": torch.load(a.start_from.parents[1] / f"curriculum/state_{old}.pt", map_location="cpu", weights_only=False)["env_state"]}
    clock = waypoint.clock_of(resumed["env"].get("clock", {"enabled": resumed["env"]["arm_goals_enabled"]}), a.ramps_over)
    new_inputs = json.loads(a.scalers.read_text()) if a.scalers else None
env = Env(torch.load(a.pool, map_location="cpu", weights_only=False), a.envs, seed=a.seed, cfg=cfg, inner=a.inner, soles=a.soles, speed_cap=a.speed_cap, grippers=a.grippers, friction=a.friction, njmax=a.njmax)
o = env.m.opt
physics = (f"physics {1 / env.dt:.0f} Hz, MuJoCo steps in each {env.inner}, soles {a.soles}, friction {env.friction}, {SPEED_CAP if a.speed_cap else 'no joint speed limits'}, gripper masses {a.grippers}, decimation {env.dec}, solver iterations {o.iterations} / {o.ls_iterations}, cone {'elliptic' if o.cone else 'pyramidal'},"
           f" impratio {o.impratio:g}, arm goal slots {env.goals.slots}, constraint rows {env.njmax}\n")
source = a.resume or a.start_from
if source:
    before = waypoint.physics_of(source.parents[1] / "params/backend.txt")
    if before != waypoint.plant(physics) and not a.other_physics:
        raise SystemExit(f"{source} was trained with other physics (or its run doesn't say which). Give its options, or --other_physics if the change is meant.\n  then: {before}\n  now:  {waypoint.plant(physics)}")
history = waypoint.history(a.resume.parents[1] / "curriculum/past.json", start) if a.resume else []  # per rollout, for the stops
if a.fade and start > 10000 - rollout and not waypoint.reference(history):
    raise SystemExit(f"--fade compares with steps 5,000 to 10,000, and {a.resume.parents[1]} kept no record of them: leave --fade out")
run = a.logs / f"{a.family}-{datetime.now():%Y-%m-%d_%H%M}_{a.name}"
if run.exists():
    raise SystemExit(f"{run} exists: a run of this name started this minute")
for d in ("params", "checkpoints", "curriculum", "optimizer"):
    (run / d).mkdir(parents=True)
shutil.copy(a.pool, run / "arm_goal_pool.pt")
full = json.loads(json.dumps(cfg).replace("<repo>", str(REPO)))
(run / "params/env.yaml").write_text(yaml.safe_dump({k: v for k, v in {**full, "seed": a.seed, "log_dir": str(run)}.items() if k not in ("agent", "sources")}, sort_keys=False))
(run / "params/agent.yaml").write_text(yaml.safe_dump({**full["agent"], "seed": a.seed}, sort_keys=False))
(run / "params/task.txt").write_text("LocoManip-Marl-Paper-v0\n")
(run / "params/hydra_overrides.txt").write_text(f"env.sim.dt={cfg['sim']['dt']}\nenv.decimation={cfg['decimation']}\n")
git = lambda *c: subprocess.run(["git", "-C", str(REPO), *c], capture_output=True, text=True).stdout.strip()  # noqa: E731
(run / "params/backend.txt").write_text(f"locomanipulation_mjx (MuJoCo Warp + JAX)\ncommit {os.environ.get('LMG_COMMIT') or git('rev-parse', 'HEAD') + (' with local changes' if git('status', '--porcelain') else '')}\n")

with open(run / "params/backend.txt", "a") as f:
    f.write(physics)


def readme(result=""):
    (run / "README.md").write_text(f"# {run.name}\n\nTrained on MuJoCo Warp + JAX (`source/locomanipulation_mjx`), not yet tested in PhysX.\n\n{a.note}\n\n{result}")


readme()
key = jax.random.PRNGKey(a.seed)
S, out = env.init(jax.random.fold_in(key, 1 if not a.resume else 10**8 + start), **({"clock": clock, "level": int(resumed["env"]["arm_targets"]["curriculum_level"])} if a.resume or a.start_from else {}))
obs, lam = out["obs"], out["lambda_next"]
sizes = {k: v.shape[1] for k, v in obs.items()}
learner = ppo.Learner(cfg, sizes, {"legs": 12, "arms": 15}, a.envs)
s, memory = learner.init(jax.random.fold_in(key, 2)), learner.memory()
if a.start_from:
    s = waypoint.begin(ppo.widen(ppo.from_torch(s, resumed["nets"]), sizes, waypoint.scalers(cfg, new_inputs)), cfg)
    stage = S["velocity"]["all"]["stage"]
    S["velocity"]["all"]["stage"] = {k: jp.full_like(stage[k], int(resumed["env"]["base_velocity"][f"{k}_kernel_stage"])) for k in stage}
    with open(run / "params/backend.txt", "a") as f:
        f.write(f"starts from {a.start_from.resolve()}: its networks and scalers, additional inputs at weight 0 (their scalers: {new_inputs['measured_with'] if new_inputs else waypoint.MEASURED_WITH}), Adam from zero\n")
if a.resume:
    s = ppo.from_torch(s, resumed["nets"])
    if adam.exists():
        s = ppo.with_adam(s, torch.load(adam, map_location="cpu", weights_only=False))
    else:
        s = {b: {**s[b], "lr": jp.full_like(s[b]["lr"], lr)} for b, lr in zip(AGENTS, a.resume_lr)}
    stage = S["velocity"]["all"]["stage"]
    S["velocity"]["all"]["stage"] = {k: jp.full_like(stage[k], int(resumed["env"]["base_velocity"][f"{k}_kernel_stage"])) for k in stage}
    with open(run / "params/backend.txt", "a") as f:
        f.write(f"continues {a.resume.resolve()} from step {start}, {'its Adam state' if adam.exists() else f'Adam from zero, learning rates {a.resume_lr}'}\n")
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


def learn(s, roll, first, obs, lam, warm, hold=None):
    """The update, and the rollout's log in means and peaks."""
    log = dict(roll["log"])
    down = log.pop("down")  # (T, N, 2): a step is a foot leaving the ground and staying off it for 0.1 s
    away = jp.stack([~down[k:down.shape[0] - 10 + k] for k in range(1, 11)]).all(0)
    lifts = (down[:-10] & away).sum((0, 2)) / (away.shape[0] * cfg["sim"]["dt"] * cfg["decimation"])
    walk = {"steps_per_s": lifts.mean(), "robots_stepping": (lifts > 0).mean(), "air_share": (~down).mean(), "both_down": down.all(-1).mean()}
    if "cut" in log:
        log["speed_cap"] = {**log["speed_cap"], "longest_run": jp.full(rollout, actuation.longest_run(log.pop("cut"), (roll["terminated"] + roll["truncated"]) > 0))}
    if a.measure:
        learned = {b: {"kl": jp.zeros(()), "lr": jp.zeros(()), "std": jp.exp(learner.log_std(s[b]["params"]["policy"])).mean()} for b in AGENTS}
        if a.waypoint:  # the new inputs' statistics, for waypoint.py's scalers
            new = {k: roll["obs"][k][..., -len(v["mean"]):] for k, v in waypoint.scalers(cfg).items()}
            log["inputs"] = {k: jp.stack([v.mean((0, 1)), jp.square(v).mean((0, 1))])[None] for k, v in new.items()}
    else:
        s, learned = learner.update(s, {**{k: v for k, v in roll.items() if k != "log"}, "memory": first}, obs["critic"], lam, warm, hold)
    counts, sums = log.pop("foot_force_counts").sum(0), {k: log.pop(k) for k in ("ended", "episode_s", "episode_return")}
    ended = jp.maximum(sums["ended"].sum(), 1)
    peaks = {k: log[k].max() for k in ("waiting", "waiting_max_s", "rows_max", "foot_force_max")}
    mean = jax.tree.map(lambda x: x.astype(jp.float32).mean(0), log)
    last = jax.tree.map(lambda x: x[-1], {k: log[k] for k in ("sport", "stage", "level", "enabled", "ramp")})
    return s, {**mean, **last, "peaks": peaks, "counts": counts, "feet": walk, "ended": sums["ended"].sum(), "episode_s": (sums["episode_s"] * sums["ended"]).sum() / ended,
               "episode_return": (sums["episode_return"] * sums["ended"][:, None]).sum(0) / ended, "learned": learned,
               "finite": jp.isfinite(obs["critic"]).all() & jp.isfinite(s["legs"]["params"]["policy"]["log_std"]).all()}


# One compiled step called 48 times, not one compiled loop: the env inside a lax.scan of 48 had not finished compiling after
# 9 minutes (2 CPU cores; the step alone takes about one). The loop costs a dispatch a step.
shape = jax.eval_shape(lambda *x: act_and_step(*x, None, 0), S, s, memory, obs, lam, key)
roll = jax.tree.map(lambda x: jp.zeros((rollout, *x.shape), x.dtype), shape)
act_and_step, learn = env.jit(act_and_step, donate=(0, 6)), jax.jit(learn, donate_argnums=0)


def iteration(S, s, memory, obs, lam, key, roll, hold=None):
    """One rollout and the update from it."""
    first = memory
    for t, k in enumerate(jax.random.split(key, rollout)):
        S, memory, obs, lam, roll = act_and_step(S, s, memory, obs, lam, k, roll, t)
    jax.block_until_ready(roll["log"]["fell"])
    simulated = time.time()
    s, log = learn(s, roll, first, obs, lam, ~S["warm"]["enabled"], hold)
    return S, s, memory, obs, lam, log, roll, simulated


def percentile(counts, q):
    """Of the forces of feet on the ground (over 1 N), to a bin of 25 N."""
    c = np.cumsum(counts[1:])
    return float(FORCE_BINS[1:][min(np.searchsorted(c, q * c[-1]), len(c) - 1)]) if c[-1] else 0.0


def save(at, S):
    if a.measure:
        return
    torch.save(ppo.to_torch(jax.device_get(s), learner.cap), run / f"checkpoints/agent_{at}.pt")
    torch.save(ppo.adam_of(jax.device_get(s)), run / f"optimizer/adam_{at}.pt")
    w, stage = S["warm"], S["velocity"]["all"]["stage"]
    state = {"base_velocity": {f"{k}_kernel_stage": torch.tensor(int(stage[k])) for k in ("lin", "ang")}, "arm_goals_enabled": bool(w["enabled"]),
             "action_accel_started": bool(w["enabled"]), "arm_targets": {"curriculum_level": torch.tensor(int(S["goals"]["all"]["level"])), "goal_widen": None},
             "clock": {"step": int(w["step"]), "enabled": bool(w["enabled"]), "enabled_at": int(w["enabled_at"]), "streak": int(w["streak"])}}
    for name in (f"state_{at}.pt", "state_latest.pt"):
        torch.save({"env_state": state}, run / "curriculum" / name)
    (run / "curriculum/past.json").write_text(json.dumps(past))


writer, stop = SummaryWriter(str(run)), []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
signal.signal(signal.SIGINT, lambda *_: stop.append(1))
print(f"[TRAIN] {run}\n[TRAIN] {steps} steps x {a.envs} envs, observations {sizes}", flush=True)
began, saved, enabled, times, memory_mb, compiled, rows_most = time.time(), start, False, [], 0, 0.0, 0
last, kept, past, over = float("inf"), [], history, ""  # kept, past: per rollout, for the targets' summary and the stops
first_it = start // rollout
for it in range(first_it, -(-steps // rollout)):
    t = time.time()
    S, s, memory, obs, lam, log, roll, simulated = iteration(S, s, memory, obs, lam, jax.random.fold_in(key, 100 + it), roll, jp.asarray((it + 1) * rollout <= a.critic_only_steps) if a.waypoint else None)
    log = jax.device_get(log)
    ms, at = 1e3 * (time.time() - t) / rollout, (it + 1) * rollout
    parts = {"simulate": 1e3 * (simulated - t) / rollout, "learn": 1e3 * (time.time() - simulated) / rollout}
    if it == first_it + 1:  # the first two iterations hold all the compilation
        compiled = time.time() - started
        print(f"[TRAIN] at speed after {compiled:.0f} s: start, compilation and two iterations", flush=True)
    times.append((parts["simulate"], parts["learn"]))
    put = lambda k, v: writer.add_scalar(k, float(v), at)  # noqa: E731
    force = {f"p{q}": percentile(log["counts"], q / 100) for q in (50, 95, 99)}
    for i, b in enumerate(AGENTS):
        terms = dict(zip(env.rewards[b].names, log["terms"][b]))
        for k, v in terms.items():
            put(f"Reward_per_step/{b}/{k}", v)
        put(f"Reward / Per step ({b})", log["reward"][b])
        put(f"Reward / Episode ({b})", log["episode_return"][i])
        put(f"Safety/trip_starts_{b}", log["trip"][b])
        put(f"Reward_floor/{b}", log["floor"][b])
        for k, v in log["learned"][b].items():
            put(f"Learning/{b}/{k}", v)
        if b == "legs":
            paid = sum(max(v, 0.0) for v in terms.values())
            put("Foot_force/term_share_of_positive", terms["feet_contact_forces"] / max(paid, 1e-9))
    if "slipping" in log:
        put("Feet/slipping", log["slipping"])
    if "short" in log:
        m, ended = log["short"], max(float(log["short"]["ended"]), 1e-9)
        for k in ("moving", "stopped", "fell", "ended", "change"):
            put(f"Short/{k}", m[k])
        for k in ("moving", "stopped"):
            if m[k] > 0:
                put(f"Reward_floor/legs_short_{k}", m[f"floor_{k}"] / m[k])
        if m["ended"] > 0:
            for k, name in (("miss", "miss_m"), ("miss_yaw", "miss_rad"), ("hit", "share_4cm_008rad")):
                put(f"Short/{name}", m[k] / ended)
    if "target" in log:
        m, ended = log["target"], max(float(log["target"]["ended"]), 1e-9)
        for k in ("share_walking", "share_standing", "share_late", "restart", "arrived", "ended", "missed", "lost", "fell_walking", "fell_standing", "change", "band"):
            put(f"Target/{k}", m[k])
        for k in ("walking", "standing", "late"):  # per second in that state
            if m[f"share_{k}"] > 0:
                put(f"Target/reward_per_s_{k}", m[f"reward_{k}"] / m[f"share_{k}"])
        for k, name in (("lin", "walk"), ("side", "sideways"), ("ang", "turn")):  # a kernel narrows at kernel_promote_share
            if m["hits"][k][1] > 0:
                put(f"Target/hits_{name}", m["hits"][k][0] / m["hits"][k][1])
        for k in ("forward", "sideways", "turn"):  # next to Curriculum/stage: a kernel must not run ahead of the robot
            if m[f"count_{k}"] > 0:
                put(f"Target/followed_{k}", m[f"done_{k}"] / m[f"asked_{k}"])
                put(f"Target/right_way_{k}", m[f"right_{k}"] / m[f"count_{k}"])
        put("Target/missed_share", m["missed"] / max(float(m["missed"] + m["ended"]), 1e-9))
        if m["ended"] > 0:
            for k, name in (("miss", "miss_m"), ("miss_yaw", "miss_rad"), ("hit", "share_4cm_008rad"), ("between", "share_4_to_6cm")):
                put(f"Target/{name}", m[k] / ended)
        kept.append({**{k: float(v) for k, v in m.items() if not isinstance(v, dict)}, "falls": 60.0 / env.step_dt * float(log["fell"]), "inputs": log.get("inputs")})
        put("Target/restarts_per_arrival", m["restart"] / max(float(m["arrived"]), 1e-9))
        put("Target/held_share", m["ended"] / max(float(m["missed"] + m["ended"]), 1e-9))
        put("Target/falls_per_robot_minute", kept[-1]["falls"])
        for k in ("share_carried", "fell_carried", "share_without", "fell_without", "share_plain", "fell_plain"):
            if k in m:
                put(f"Target/{k}", m[k])
    for k, v in log["feet"].items():
        put(f"Feet/{k}", v)
    for k, v in log.get("speed_cap", {}).items():
        put(f"Speed_cap/{k}", v)
    for k, v in force.items():
        put(f"Foot_force/{k}", v)
    for k in ("fell", "timeout", "broken", "episode_s", "ended", "pos_error", "rot_error", "contacts", "waiting", "waiting_new", "level", "enabled", "ramp", "command_speed"):
        put(f"Env/{k}", log[k])
    for group in ("sport", "stage", "peaks"):
        for k, v in log[group].items():
            put(f"{ {'sport': 'Metrics/sport', 'stage': 'Curriculum/stage', 'peaks': 'Peaks'}[group]}/{k}", v)
    put("Stats/ms_per_env_step", ms)
    put("Stats/ms_simulate", parts["simulate"])
    put("Stats/ms_learn", parts["learn"])
    put("Stats/env_steps_per_s", 1e3 * a.envs / ms)
    if it % 100 == 1:
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
        memory_mb = max(memory_mb, int(used[0]) if used else 0)
        put("Stats/gpu_memory_mb", memory_mb)
    if not log["finite"]:
        save(at, S)
        raise SystemExit(f"[TRAIN] non-finite at step {at}")
    # each per rollout; cos and the action's change move first when a policy fades
    past.append({"step": at, "falls": 60.0 / env.step_dt * float(log["fell"]), "reward": float(log["reward"]["legs"]), "lin_err": float(log["sport"]["lin_err"]),
                 "cos": float(log["sport"]["cos"]), "action_change": float(log["terms"]["legs"][env.rewards["legs"].names.index("action_rate")])})
    if a.waypoint:
        put("Fade/cos", past[-1]["cos"])
        put("Fade/action_change", past[-1]["action_change"])
    over = waypoint.too_many_falls(past, start, a.max_falls) if a.max_falls is not None else ""
    over = over or waypoint.too_many_rows(log["peaks"]["rows_max"], env.njmax) or (waypoint.fading(past) if a.fade else "")
    rows_most = max(rows_most, int(log["peaks"]["rows_max"]))
    if over:
        print(f"[TRAIN] stopping at step {at}: {over}", flush=True)
    if log["enabled"] and not enabled:
        enabled = True
        print(f"[TRAIN] warm start over by step {at}", flush=True)
        if a.after_warm is not None:
            last = short_moves.planned_end(int(S["warm"]["enabled_at"]), a.after_warm, rollout, steps)
            print(f"[TRAIN] warm start ended at step {int(S['warm']['enabled_at'])}, planned end {last}", flush=True)
    if it % 10 == 0 or it < first_it + 3:
        m = log["sport"]
        print(f"[TRAIN] {at:7d} {ms:5.1f} ms/step  reward {log['reward']['legs']:+.4f} {log['reward']['arms']:+.4f}  episode {log['episode_s']:6.1f} s  falls {100 * log['fell']:.3f} %/step"
              f"  lin_err {m['lin_err']:.2f} cos {m['cos']:.2f} ang_err {m['ang_err']:.2f} turn {m['turn_sense']:.2f}  wrist {100 * log['pos_error']:.1f} cm  foot p99 {force['p99']:.0f} N"
              f"  speed {m['speed_ratio']:.2f} steps/s {log['feet']['steps_per_s']:.2f} floor {100 * log['floor']['legs']:.0f} %  warm {int(not log['enabled'])}"
              f"  kl {log['learned']['legs']['kl']:.4f} lr {log['learned']['legs']['lr']:.1e} std {log['learned']['legs']['std']:.2f}  rows {log['peaks']['rows_max']}  waiting {100 * log['waiting']:.2f} %"
              f"  broken {log['broken']:.2f}"
              + (f"  short: {100 * log['short']['moving']:.0f}+{100 * log['short']['stopped']:.0f} % miss {100 * log['short']['miss'] / log['short']['ended']:.1f} cm"
                 f" hit {100 * log['short']['hit'] / log['short']['ended']:.0f} %" if "short" in log and log["short"]["ended"] > 0 else "")
              + (f"  target: standing {100 * log['target']['share_standing']:.0f} % miss {100 * log['target']['miss'] / log['target']['ended']:.1f} cm hit {100 * log['target']['hit'] / log['target']['ended']:.0f} %"
                 f" late {100 * log['target']['missed'] / (log['target']['missed'] + log['target']['ended']):.0f} %" if "target" in log and log["target"]["ended"] > 0 else ""), flush=True)
    if at - saved >= every:
        save(at, S)
        saved = at
    if stop or over or at >= last or time.time() > until or (a.minutes and time.time() - began > 60 * a.minutes):
        break
if saved != at:
    save(at, S)
writer.close()
wall, x = time.time() - started, np.array(times[2:] or times)
result = (f"| | |\n|---|---|\n| env steps per env | {at} of {steps} |\n| envs | {a.envs} |\n| wall time, all of it | {wall / 3600:.2f} h |\n"
          f"| of it until the third iteration (start, compilation) | {compiled:.0f} s |\n| ms per env step, simulating and acting, median | {np.median(x[:, 0]):.1f} |\n"
          f"| ms per env step, learning, median | {np.median(x[:, 1]):.1f} |\n| ms per env step over the whole run | {1e3 * wall / (at - start):.1f} |\n"
          f"| env steps per second, all envs, over the whole run | {(at - start) * a.envs / wall:,.0f} |\n| GPU memory in use on the card, peak seen | {memory_mb} MB |\n"
          f"| warm start over | {'yes' if log['enabled'] else 'no'} |\n| goal level at the end | {int(log['level'])} |\n| most constraint rows in one robot, every MuJoCo step counted | {rows_most} of {env.njmax} |\n")
if over:
    result += f"\nStopped early: {over}.\n"
if kept:
    x = {k: np.array([r[k] for r in kept]) for k in kept[0] if k != "inputs"}
    n, share = max(-(-1000 // rollout), 1), lambda a, b: x[a].sum() / max(x[b].sum(), 1e-9)
    blocks = [x["falls"][i:i + n].mean() for i in range(0, len(kept) - n + 1, n)] or [x["falls"].mean()]
    result += (f"\nTargets, the whole run: falls per robot-minute {x['falls'].mean():.3f} (per 1,000 steps: {', '.join(f'{b:.2f}' for b in blocks)}), held share {x['ended'].sum() / max((x['ended'] + x['missed']).sum(), 1e-9):.3f}, "
               f"restarts per arrival {share('restart', 'arrived'):.2f}, miss when held {100 * share('miss', 'ended'):.1f} cm; share of the time walking {x['share_walking'].mean():.2f}, standing {x['share_standing'].mean():.2f}, late {x['share_late'].mean():.2f}; "
               f"the legs' terms per second walking {share('reward_walking', 'share_walking'):.2f}, standing {share('reward_standing', 'share_standing'):.2f}, late {share('reward_late', 'share_late'):.2f}\n")
    rate = {k: share(f"reward_{k}", f"share_{k}") for k in ("walking", "standing", "late")}
    if a.waypoint and x["share_late"].any():
        cost = cfg["target"]["costs"]["late"]
        result += "\nArriving at once against arriving at the deadline, more a second (waypoint.ahead): " + ", ".join(f"{waypoint.ahead(**rate, cost=cost, hold=h, way=w):+.2f} ({w} s away, held {h} s)" for w in (2, 12) for h in (4, 13, 20)) + "\n"
    if kept[0]["inputs"]:
        inputs = {k: np.mean([r["inputs"][k] for r in kept], 0) for k in kept[0]["inputs"]}
        (run / "params/new_inputs.json").write_text(json.dumps(waypoint.measured(inputs, f"{(source or run).resolve()} in {run.name}, commit {git('rev-parse', 'HEAD')}: train.py --measure, seed {a.seed}, {a.envs} robots, {at - start} steps"), indent=1))
    for k in kept[0]["inputs"] or ():
        mean, square = np.mean([r["inputs"][k] for r in kept], 0)
        result += f"\nnew inputs, {k}: mean {np.round(mean, 4).tolist()}, std {np.round(np.sqrt(np.maximum(square - mean**2, 0)), 4).tolist()}\n"
readme(result)
print(f"[TRAIN] done\n{result}", flush=True)
