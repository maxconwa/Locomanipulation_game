"""WalkingSteadyHand: hold a hand goal that rides with the robot, over speeds, turns and stops.

    python -m evals.mujoco.arms.walking_steady_hand --arms_export <dir> [--legs_export <dir>] [--variant policy|ik|
        ik_prediction] --out <base> [--episodes 96] [--workers 12] [--seed 7000]
    python -m evals.mujoco.arms.walking_steady_hand --compare X.json Y.json

One robot per episode with one arm goal (a pool row reachable standing), held throughout. After SETTLE_S standing, moves of
MOVE_S from MOVES in a random order, each followed by a stop of STOP_S. The goal is in the stance frame: it moves smoothly
with the robot, without the pelvis's bob and tilt. Every policy step after SETTLE_S, for each hand:
  error   the wrist's distance to its goal (m)
  shake   the wrist's acceleration in the world (m/s^2), its velocity through a 2nd-order 10 Hz low-pass first
Grouped by what the robot is told: walk, turn (a turn command, with or without a walk), stop (from a stop's start). Per
group the median, the worst 5% (p95) and the RMS over hands and steps. The legs are part of the result: compare arms on
one set of legs (--legs_export). Episodes whose hand is not within HELD_M of the goal at SETTLE_S are left out.

CRITERIA, fixed 2026-12-21 before any policy was scored. "X holds the hand steadier than Y", on the same episodes and legs,
in the walk and in the turn group: one of p95 error and p95 shake is at least 20% lower and the other no more than 5%
higher; in the stop group neither is more than 5% higher; X does not fall more. Anything else is "no better".
"""

import argparse
import json
import os
import sys

import numpy as np

# the command box is +-0.5 m/s, +-0.5 m/s, +-1 rad/s; training draws one axis at a time or uniformly in the box, 4-8 s each
MOVES = ((0.15, 0, 0), (0.35, 0, 0), (0.5, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, -0.3, 0), (0.25, 0.25, 0), (0.25, -0.25, 0),
         (0, 0, 0.3), (0, 0, -0.3), (0, 0, 0.7), (0, 0, -0.7), (0.3, 0, 0.4), (0.3, 0, -0.4))
SETTLE_S, MOVE_S, STOP_S, PER_EPISODE, HELD_M = 5.0, 4.0, 2.5, 5, 0.05
SHAKE_HZ = 10.0
GROUPS = ("walk", "turn", "stop")


def program(e: int, seed: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """(T, 3) commands and (T,) group index (-1: settling)."""
    rng = np.random.default_rng(seed + e)
    n = lambda s: int(round(s / dt))  # noqa: E731
    cmd, group = [np.zeros((n(SETTLE_S), 3))], [np.full(n(SETTLE_S), -1)]
    for i in rng.permutation(len(MOVES))[:PER_EPISODE]:
        cmd += [np.tile(np.array(MOVES[i], float), (n(MOVE_S), 1)), np.zeros((n(STOP_S), 3))]
        group += [np.full(n(MOVE_S), 1 if MOVES[i][2] else 0), np.full(n(STOP_S), 2)]
    return np.concatenate(cmd), np.concatenate(group)


def shake(pos: np.ndarray, dt: float) -> np.ndarray:
    """|acceleration| (T, 2) of the world positions pos (T, 2, 3): the velocity low-passed at SHAKE_HZ, differenced."""
    from evals.mujoco.sim import GyroLowpass
    v = np.diff(pos, axis=0, prepend=pos[:1]) / dt
    lp = GyroLowpass(SHAKE_HZ)
    f = np.stack([lp(x, dt) for x in v.reshape(len(v), -1)]).reshape(v.shape)
    return np.linalg.norm(np.diff(f, axis=0, prepend=f[:1]) / dt, axis=-1)


def job(spec):
    import torch

    from evals.mujoco import runner as R
    from evals.mujoco.arms import variants as V
    torch.set_num_threads(1)
    e, legs, arms, variant, seed, prediction = spec
    sim, settings = V.make_sim(legs, arms, variant, prediction=prediction)
    sim.reset(np.random.default_rng(seed + e))
    R.reset_actors(sim)
    pool = R.GoalPool(settings)
    sim.set_arm_goal(*pool.draw(np.random.default_rng(seed + 10_000 + e), where=[(m & 1) != 0 for m in pool.masks]))
    cmd, group = program(e, seed, sim.policy_dt)
    obs, T = sim.observations(), len(cmd)
    err, pos, end = np.zeros((T, 2)), np.zeros((T, 2, 3)), T
    for k in range(T):
        sim.vel_cmd = cmd[k]
        obs = sim.step(obs)
        err[k] = R.wrist_errors(sim)[0]
        pos[k] = [sim.d.xpos[w] for w in sim.wrists]
        if R.fell(sim):
            end = k
            break
    held = end > int(SETTLE_S / sim.policy_dt) and bool((err[int(SETTLE_S / sim.policy_dt) - 1] < HELD_M).all())
    return {"e": e, "err": err[:end], "shake": shake(pos[:end], sim.policy_dt), "group": group[:end], "fell": end < T, "held": held}


def summarise(results: list[dict]) -> dict:
    kept = [r for r in results if r["held"]]
    out = {"episodes": len(results), "falls": sum(r["fell"] for r in results), "left_out": len(results) - len(kept), "groups": {}}
    for i, g in enumerate(GROUPS):
        E = np.concatenate([r["err"][r["group"] == i].ravel() for r in kept])
        A = np.concatenate([r["shake"][r["group"] == i].ravel() for r in kept])
        out["groups"][g] = {"error_median_mm": 1e3 * float(np.median(E)), "error_p95_mm": 1e3 * float(np.percentile(E, 95)),
                            "error_rms_mm": 1e3 * float(np.sqrt((E ** 2).mean())), "shake_median": float(np.median(A)),
                            "shake_p95": float(np.percentile(A, 95)), "shake_rms": float(np.sqrt((A ** 2).mean()))}
    return out


def better(x: dict, y: dict) -> tuple[bool, list[str]]:
    """The CRITERIA (module docstring): whether x holds the hand steadier than y, and what failed."""
    why = [] if x["falls"] <= y["falls"] else [f"falls {x['falls']} > {y['falls']}"]
    for g in GROUPS:
        r = [x["groups"][g][k] / y["groups"][g][k] for k in ("error_p95_mm", "shake_p95")]
        if max(r) > 1.05 or (g != "stop" and min(r) > 0.8):
            why.append(f"{g}: p95 error x{r[0]:.2f}, p95 shake x{r[1]:.2f}")
    return not why, why


def main() -> int:
    from concurrent.futures import ProcessPoolExecutor

    from evals.mujoco.arms.variants import VARIANTS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms_export")
    p.add_argument("--legs_export", help="Default: the arms' export.")
    p.add_argument("--variant", default="policy", choices=VARIANTS)
    p.add_argument("--compare", nargs=2, metavar=("X.json", "Y.json"), help="Apply the criteria: is X steadier than Y?")
    p.add_argument("--episodes", type=int, default=96)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=7000)
    p.add_argument("--out")
    a = p.parse_args()
    if a.compare:
        x, y = (json.load(open(f)) for f in a.compare)
        if any(x[k] != y[k] for k in ("episodes", "seed", "legs")):
            raise SystemExit("not the same episodes and legs")
        ok, why = better(x, y)
        print("STEADIER" if ok else "NO BETTER: " + "; ".join(why))
        return 0
    if not (a.arms_export and a.out):
        p.error("--arms_export and --out, or --compare")
    arms = os.path.abspath(a.arms_export)
    legs = os.path.abspath(a.legs_export or arms)
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(job, [(e, legs, arms, a.variant, a.seed, None) for e in range(a.episodes)]))
    out = {"legs": legs, "arms": arms, "variant": a.variant, "seed": a.seed, **summarise(results)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    print(f"[evals] wrote {a.out}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
