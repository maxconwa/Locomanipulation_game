"""Skipped and late control ticks during short steps: does a loaded computer alone make a policy trip GOLEM's e-stop?

    python -m evals.deploy.stress_ticks --export <dir> --out <base> [--conditions ...] [--episodes 8] [--workers 3] [--seed 300]

StressMujoco (evals/deploy/stress_mujoco.py: RoboCasa's joint dynamics, the hip-roll drive, /lowstate's IMU) on the program
the step skill sends: after START_S standing (one of the 2026-12-21 e-stops came 4.8 s into a stand), MOVES (0.2-0.4 m at 0.22 m/s backward, forward and sideways, and turns at 0.3 rad/s) in
a random order, each followed by a stop of STOP_S, with one arm goal held.

An overrun, as lmg_deploy's marl_deploy_node has it (its _tick and tick_timing.is_catch_up): the tick reads the state on
time, its command goes out late, after the n ticks it overran (n x 10 ms + LATE_MS), and those n ticks do nothing: no
observation, no network step, no command filter or gait-clock step. The motors hold the last command meanwhile. So each
overrun also leaves the policy's clock n ticks behind. Conditions:
  r<rate>        overruns at random times, <rate> a second on average, n = 1
  r<rate>burst   n = 2 or 3
  hz50, hz33     every tick overruns, by 1 or 2 ticks: a tick that takes 10-16 or 16-21 ms every time. The policy steps at 50 or 33 Hz
                 and its gait clock runs at half or a third of real time
  spells         hz50 for half a second at random times, once a second on average
  spells<t>ms    the same for <t> ms at a time
  loss<p>        overruns of 1 tick at random, so that p % of all ticks are lost
  jitter         no overrun; every tick's observation 2-5 ms old and its command 2-5 ms late
  jitter_r<rate> both
The same seed gives every export the same moves, goals and overruns. Reported: falls, e-stops (EstopMargins: position,
velocity, torque), and the smallest distance of the ankle rolls, hip yaws and hip rolls to the e-stop angles.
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

RATES = (0.1, 1.0, 5.0, 10.0)
LOSSES = (2, 10, 20, 30, 40)  # %
SPELLS_MS = (100, 200)
CONDITIONS = {"none": (0.0, False, False), **{f"r{r:g}": (r, False, False) for r in RATES},
              **{f"r{r:g}burst": (r, True, False) for r in RATES},
              **{f"loss{f}": (100.0 * f / (100 - f), False, False) for f in LOSSES},
              **{f"spells{t}ms": (f"spells{t}", False, False) for t in SPELLS_MS},
              "spells": ("spells", False, False), "hz50": ("every", False, False), "hz33": ("every", True, False),
              "jitter": (0.0, False, True), "jitter_r1": (1.0, False, True), "jitter_r5": (5.0, False, True)}
MOVES = ("back", "forward", "left", "right", "turn_left", "turn_right")
DIRECTION = {"back": (-0.22, 0, 0), "forward": (0.22, 0, 0), "left": (0, 0.22, 0), "right": (0, -0.22, 0),
             "turn_left": (0, 0, 0.3), "turn_right": (0, 0, -0.3)}
LENGTH, TURN = (0.2, 0.4), (0.15, 0.45)  # m, rad
SPELL_S = 0.5
START_S, STOP_S, ROUNDS, LATE_MS, JITTER_MS = 8.0, 2.5, 2, (0.0, 3.0), (2.0, 5.0)
JOINTS = ("ankle_roll", "hip_yaw", "hip_roll")


class TickSim(M.StressMujoco):
    """StressMujoco whose policy step can read the state early and send its command late."""

    def tick(self, obs, overrun: int, late_s: float, obs_early_s: float = 0.0):
        """One executed policy tick from the observations obs, and the overrun ticks after it (none act). The command
        reaches the motors overrun policy steps + late_s after the tick starts. Returns the next executed tick's
        observations, taken obs_early_s before it starts."""
        total = self.substeps * (1 + overrun)
        h = self.m.opt.timestep
        wait = min(int(round((overrun * self.policy_dt + late_s) / h)), total)
        early = min(int(round(obs_early_s / h)), total - 1)
        held = self.applied.copy()
        a = {b: self.actors[b](M.torch.as_tensor(obs[b], dtype=M.torch.float32)[None])[0].numpy().astype(float) for b in ("legs", "arms")}
        self.process_actions(a["legs"], a["arms"])
        new, out, n = self.applied.copy(), None, self.substeps
        self.substeps = 1
        try:
            for s in range(total):
                self.applied = held if s < wait else new
                self.physics_step()
                if s == total - 1 - early:  # the next tick reads this state; its command state steps once
                    self.applied = new
                    self.steps += 1
                    self._filter_command()
                    self._update_arm_command()
                    out = self.observations()
        finally:
            self.substeps, self.applied = n, new
        return out


def program(rng: np.random.Generator, dt: float, rounds: int = ROUNDS) -> tuple[np.ndarray, list[str]]:
    """(T, 3) commands and each step's move ("stop" after one)."""
    cmd, name = [np.zeros((int(START_S / dt), 3))], ["start"] * int(START_S / dt)
    for _ in range(rounds):
        for m in rng.permutation(MOVES):
            v = np.array(DIRECTION[m], float)
            n = int(round((rng.uniform(*TURN) / 0.3 if "turn" in m else rng.uniform(*LENGTH) / 0.22) / dt))
            stop = int(round(STOP_S / dt))
            cmd += [np.tile(v, (n, 1)), np.zeros((stop, 3))]
            name += [str(m)] * n + [f"stop after {m}"] * stop
    return np.concatenate(cmd), name


def overruns(rng: np.random.Generator, T: int, dt: float, rate: float | str, burst: bool) -> np.ndarray:
    """(T,) ticks each tick overruns if it is executed."""
    if rate == "every":
        return np.full(T, 2 if burst else 1)
    if isinstance(rate, str):  # "spells", "spells<ms>"
        spell = 1e-3 * float(rate[6:]) if rate[6:] else SPELL_S
        n, out = int(round(spell / dt)), np.zeros(T, int)
        for k in np.flatnonzero(rng.random(T) < dt):  # one a second on average
            out[k:k + n] = 1
        return out
    u, n = rng.random(T), rng.integers(2, 4, T) if burst else np.ones(T, int)
    return np.where(u < rate * dt, n, 0)


def job(spec) -> dict:
    export, cond, e, seed, rounds = spec
    M.torch.set_num_threads(1)
    from evals.mujoco import runner as R
    deploy = M.load_deploy_cfg(export)
    rate, burst, jitter = CONDITIONS[cond]
    actors = {a: M.Recurrent(M.torch.jit.load(os.path.join(export, f"{a}.pt"), map_location="cpu").eval()) for a in ("legs", "arms")}
    sim = TickSim(actors, dict(M.NOMINAL, drive=True), deploy, "robocasa", np.random.default_rng(seed + e))
    sim.reset(np.random.default_rng(seed + e))
    pool = R.GoalPool(deploy)
    sim.set_arm_goal(*pool.draw(np.random.default_rng(seed + 1000 + e), where=[(m & 1) != 0 for m in pool.masks]))
    dt = sim.policy_dt
    cmd, name = program(np.random.default_rng(seed + 2000 + e), dt, rounds)
    over = overruns(np.random.default_rng(seed + 3000 + e), len(cmd), dt, rate, burst)
    late = np.random.default_rng(seed + 4000 + e)
    estop = M.EstopMargins()
    sim.safety_monitor = estop
    idx = {j: [i for i, n in enumerate(M.ALL_NAMES) if f"{j}_joint" in n] for j in JOINTS}
    margin, trip, fell, skipped = {j: math.inf for j in JOINTS}, None, False, 0
    obs, k = sim.observations(), 0
    with M.torch.no_grad():
        while k < len(cmd):
            sim.vel_cmd = cmd[k]
            n = int(over[k])
            lag = 1e-3 * (late.uniform(*LATE_MS) if n else late.uniform(*JITTER_MS) if jitter else 0.0)
            obs = sim.tick(obs, n, lag, 1e-3 * late.uniform(*JITTER_MS) if jitter else 0.0)
            k, skipped = k + 1 + n, skipped + n
            q = sim.motor_q()
            estop.update(q, sim.foot_forces())
            for j, ii in idx.items():
                margin[j] = min(margin[j], *(min(q[i] - M.ESTOP_LIMITS[M.ALL_NAMES[i]][0], M.ESTOP_LIMITS[M.ALL_NAMES[i]][1] - q[i]) for i in ii))
            if trip is None and estop.record()["estop"]:
                r = estop.record()
                low = [g for g in M.ESTOP_GROUPS if (r[f"estop_margin_{g}"] or 0.0) < 0]
                trip = {"t": k * dt, "during": name[min(k, len(name) - 1)], "what": low or [f"{x} {r[f'estop_{x}_joint']}" for x in ("velocity", "torque") if r[f"estop_{x}_share"] > 1]}
            if sim.tilt() > M.FALL_TILT or sim.d.qpos[2] < M.FALL_HEIGHT:
                fell = True
                break
    return {"cond": cond, "e": e, "fell": fell, "trip": trip, "skipped_per_s": skipped / (k * dt), "seconds": k * dt,
            **{f"margin_{j}_deg": math.degrees(v) for j, v in margin.items()}}


def summarise(rows: list[dict]) -> dict:
    out = {}
    for c in CONDITIONS:
        g = [r for r in rows if r["cond"] == c]
        if g:
            out[c] = {"episodes": len(g), "falls": sum(r["fell"] for r in g), "estops": sum(r["trip"] is not None for r in g),
                      "skipped_per_s": float(np.mean([r["skipped_per_s"] for r in g])),
                      **{f"min_{j}_deg": min(r[f"margin_{j}_deg"] for r in g) for j in JOINTS},
                      **{f"median_{j}_deg": float(np.median([r[f"margin_{j}_deg"] for r in g])) for j in JOINTS},
                      "trips": [r["trip"] for r in g if r["trip"]]}
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=300)
    p.add_argument("--rounds", type=int, default=ROUNDS, help="Times each move is made.")
    a = p.parse_args()
    specs = [(os.path.abspath(a.export), c, e, a.seed, a.rounds) for c in a.conditions.split(",") for e in range(a.episodes)]
    with Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(job, specs))
    out = {"export": os.path.abspath(a.export), "seed": a.seed, "summary": summarise(rows), "rows": rows}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    for c, r in out["summary"].items():
        print(f"{c:12s} skipped {r['skipped_per_s']:5.2f}/s | falls {r['falls']}/{r['episodes']} e-stops {r['estops']}/{r['episodes']} | "
              + " ".join(f"{j} {r[f'min_{j}_deg']:.1f} (med {r[f'median_{j}_deg']:.1f})" for j in JOINTS) + " deg")
    print(f"[evals] wrote {a.out}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
