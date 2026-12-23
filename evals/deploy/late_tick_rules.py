"""What lmg_deploy should do after a late tick: today's rule and GOLEM 5070's candidates (2026-12-22), on stress_ticks' moves.

    python -m evals.deploy.late_tick_rules --export <dir> --out <base> [--loads ...] [--rules ...] [--episodes 12] [--workers 14]

A tick reads the state when it starts and its command is published d ms later; the motors hold the last one until then (the
condition's own 4 ms of motor delay comes on top). Rules, for a tick that takes d >= 10 ms:
  today     the timer's next call returns without a step; the next step starts on the 10 ms grid after the tick's end. The
            gait clock counts steps
  A         10 <= d < 20: the next step starts as soon as the tick ends; d >= 20 as today. The clock counts steps
  B         as today, but the gait clock follows real time
  C         A's steps, B's clock
  main      today as lmg_deploy really did it before GOLEM #157: the grid slot after a late tick is skipped too when it
            comes under 5 ms after the late command
  C3        C as built and on GOLEM main since 2026-12-23 (#157): the clock gains at most 3 periods a step
Loads: steady<d> (every tick takes d ms), spells12 (12 ms ticks for half a second at random times, once a second on average),
single<d> (one d ms tick every 3 s on average); every other tick takes 4 ms.
Times are rounded to the simulator's steps (2 ms). The same seed gives every rule the same moves, goal and load.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evals.deploy import stress_mujoco as M  # noqa: E402
from evals.deploy import stress_ticks as T  # noqa: E402

RULES = ("today", "A", "B", "C")
LOADS = ("steady4", "steady11", "steady12", "steady13", "steady18", "spells12", "single27")
PERIOD, NORMAL = 10.0, 4.0  # ms


def next_start(ts: float, d: float, rule: str) -> float:
    """ms: when the step after one that started at ts and took d starts. The timer's calls are due on the PERIOD grid; an
    overdue call fires as soon as the tick ends."""
    end = ts + d
    due = (math.floor(ts / PERIOD + 1e-9) + 1) * PERIOD
    if d < PERIOD or (rule in ("A", "C", "C3") and d < 2 * PERIOD):
        return max(end, due)
    nxt = (math.floor(end / PERIOD + 1e-9) + 1) * PERIOD
    return nxt + PERIOD if rule == "main" and nxt - end < 5.0 else nxt


def clock_gain(gap: float, rule: str) -> float:
    """Periods the gait clock gains over a step that lasted gap ms."""
    return {"B": gap / PERIOD, "C": gap / PERIOD, "C3": min(gap / PERIOD, 3.0)}.get(rule, 1)


def durations(load: str, rng: np.random.Generator, slots: int):
    """d(ts): how long the tick that starts at ts ms takes. Called once per tick, in time order."""
    if load.startswith("steady"):
        return lambda ts: float(load[6:])
    if load == "spells12":
        slow = T.overruns(rng, slots, 1e-3 * PERIOD, "spells", False)
        return lambda ts: 12.0 if slow[min(int(ts / PERIOD), slots - 1)] else NORMAL
    waiting = list(np.flatnonzero(rng.random(slots) < 1e-3 * PERIOD / 3.0) * PERIOD)

    def single(ts):
        if waiting and ts >= waiting[0]:
            waiting.pop(0)
            return float(load[6:])
        return NORMAL
    return single


def job(spec) -> dict:
    export, load, rule, e, seed = spec
    M.torch.set_num_threads(1)
    from evals.mujoco import runner as R
    deploy = M.load_deploy_cfg(export)
    actors = {a: M.Recurrent(M.torch.jit.load(os.path.join(export, f"{a}.pt"), map_location="cpu").eval()) for a in ("legs", "arms")}
    sim = T.TickSim(actors, dict(M.NOMINAL, drive=True), deploy, "robocasa", np.random.default_rng(seed + e))
    sim.reset(np.random.default_rng(seed + e))
    pool = R.GoalPool(deploy)
    sim.set_arm_goal(*pool.draw(np.random.default_rng(seed + 1000 + e), where=[(m & 1) != 0 for m in pool.masks]))
    cmd, name = T.program(np.random.default_rng(seed + 2000 + e), sim.policy_dt)
    took = durations(load, np.random.default_rng(seed + 3000 + e), len(cmd))
    estop, h = M.EstopMargins(), 1e3 * sim.m.opt.timestep
    sim.safety_monitor, sim.substeps = estop, 1
    roll = [i for i, n in enumerate(M.ALL_NAMES) if "ankle_roll_joint" in n]
    ts, steps, trip, fell, margin, obs = 0.0, 0, None, False, math.inf, sim.observations()
    with M.torch.no_grad():
        while ts < len(cmd) * PERIOD and not fell:
            k = int(ts / PERIOD)
            sim.vel_cmd = cmd[k]
            d = took(ts)
            nxt = next_start(ts, d, rule)
            held = sim.applied.copy()
            a = {b: sim.actors[b](M.torch.as_tensor(obs[b], dtype=M.torch.float32)[None])[0].numpy().astype(float) for b in ("legs", "arms")}
            sim.process_actions(a["legs"], a["arms"])
            new = sim.applied.copy()
            for s in range(round(ts / h), round(nxt / h)):
                sim.applied = held if s < round((ts + d) / h) else new
                sim.physics_step()
            sim.applied = new
            sim.steps += clock_gain(nxt - ts, rule)
            sim._filter_command()
            sim._update_arm_command()
            obs, ts, steps = sim.observations(), nxt, steps + 1
            q = sim.motor_q()
            estop.update(q, sim.foot_forces())
            margin = min(margin, *(min(q[i] - M.ESTOP_LIMITS[M.ALL_NAMES[i]][0], M.ESTOP_LIMITS[M.ALL_NAMES[i]][1] - q[i]) for i in roll))
            if trip is None and estop.record()["estop"]:
                trip = {"t": 1e-3 * ts, "during": name[min(k, len(name) - 1)]}
            fell = bool(sim.tilt() > M.FALL_TILT or sim.d.qpos[2] < M.FALL_HEIGHT)
    return {"load": load, "rule": rule, "e": e, "fell": fell, "trip": trip, "seconds": 1e-3 * ts, "steps_per_s": 1e3 * steps / ts,
            "margin_ankle_roll_deg": math.degrees(margin)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--loads", default=",".join(LOADS))
    p.add_argument("--rules", default=",".join(RULES))
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--seed", type=int, default=800)
    a = p.parse_args()
    cells = [(x, r) for x in a.loads.split(",") for r in a.rules.split(",") if x != "steady4" or r == "today"]  # no late tick: one rule
    with Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(job, [(os.path.abspath(a.export), x, r, e, a.seed) for x, r in cells for e in range(a.episodes)]))
    json.dump({"export": os.path.abspath(a.export), "seed": a.seed, "rows": rows}, open(a.out + ".json", "w"), indent=1)
    for x, r in cells:
        g = [q for q in rows if (q["load"], q["rule"]) == (x, r)]
        ends = [min(q["trip"]["t"] if q["trip"] else math.inf, q["seconds"] if q["fell"] else math.inf) for q in g]
        print(f"{x:9s} {r:6s} {np.mean([q['steps_per_s'] for q in g]):5.1f} steps/s | falls {sum(q['fell'] for q in g):2d}/{len(g)} e-stops"
              f" {sum(q['trip'] is not None for q in g):2d}/{len(g)} | first trouble, median {np.median(ends):5.1f} s | ankle roll margin"
              f" min {min(q['margin_ankle_roll_deg'] for q in g):5.1f} median {np.median([q['margin_ankle_roll_deg'] for q in g]):5.1f} deg")
    print(f"[evals] wrote {a.out}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
