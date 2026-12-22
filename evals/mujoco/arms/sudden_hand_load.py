"""SuddenHandLoad, a sudden pickup and release: how far the loaded hand is thrown off its goal, and how soon it is back.

    python -m evals.mujoco.arms.sudden_hand_load --checkpoint <run>/checkpoints/agent_<N>.pt | --export <dir> --out <base>
        [--episodes 120] [--workers 12] [--seed 9000]

One robot per episode, one arm goal held throughout (a pool row reachable standing), half the episodes standing and half
walking a constant command. After PICKUP_S a weight comes onto one hand over RAMP_S, and after HOLD_S goes again. It is a
real mass at the pinch point (a body of its own, so its inertia is simulated), unknown to the policy and to the arms'
controller. The weights WEIGHTS lie in the range training draws from (0-1 kg); OUT_OF_RANGE_KG does not and is reported
apart, never judged.

Per event, on the loaded wrist's position error averaged over a gait period (the walking ripple is not the weight's):
  before   the mean over the last second before it
  peak     the largest error in the 2 s after it starts, less `before`
  recover  s from its start until the error stays within RECOVER_M of `before` for STAY_S; EVENT_S when it does not
Episodes whose hand is not on the goal before the first event (over HELD_M) are counted and left out: they measure the
goal, not the weight. Medians and the worst 5% (p95), per standing / walking and pickup / release.

CRITERIA, fixed 2026-12-21 before any policy was scored. "Policy X handles a sudden weight better than Y", on the same
episodes: X's p95 peak AND X's median recovery are each at least 20% lower than Y's, pickup and release pooled, in both
standing and walking; X's median `before` is no more than 2 mm higher; X does not fall more. Anything else is "no better".
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PINCH = (0.231991, 0.0, 0.000625)  # m, wrist_yaw_link frame: training's GRASP_OFFSET
WEIGHTS, OUT_OF_RANGE_KG = (0.35, 0.65, 0.95), 1.3
PICKUP_S, HOLD_S, EVENT_S, RAMP_S = (5.0, 7.0), (6.0, 8.0), 5.0, 0.3
RECOVER_M, STAY_S, HELD_M = 0.005, 0.5, 0.05
WALKS = ((0.3, 0.0, 0.0), (-0.25, 0.0, 0.0), (0.0, 0.25, 0.0), (0.0, -0.25, 0.0), (0.0, 0.0, 0.4), (0.0, 0.0, -0.4))
RADIUS = 0.03  # m, the weight's sphere, for its own inertia


def model():
    """The MJCF with a weight body on each hand (almost massless until an event)."""
    import mujoco

    from evals.mujoco import colliders as K
    s = K.spec("mjcf")
    for side in ("left", "right"):
        b = s.body(f"{side}_wrist_yaw_link").add_body(name=f"{side}_weight", pos=PINCH)
        b.mass, b.inertia, b.ipos, b.explicitinertial = 1e-6, [1e-9] * 3, [0, 0, 0], True
    m = s.compile()
    return m, [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_weight") for side in ("left", "right")]


def set_weight(m, body: int, kg: float):
    kg = max(kg, 1e-6)
    m.body_mass[body] = kg
    m.body_inertia[body] = max(0.4 * kg * RADIUS ** 2, 1e-9)


def weight_at(t: float, t_pick: float, t_drop: float, kg: float) -> float:
    return kg * float(np.clip((t - t_pick) / RAMP_S, 0, 1) - np.clip((t - t_drop) / RAMP_S, 0, 1))


def plan(e: int, seed: int) -> dict:
    rng = np.random.default_rng(seed + e)
    kg = (*WEIGHTS, OUT_OF_RANGE_KG)[(e // 2) % 4]
    t_pick = rng.uniform(*PICKUP_S)
    return {"e": e, "walking": bool(e % 2), "kg": kg, "hand": int(rng.integers(2)), "t_pick": t_pick,
            "t_drop": t_pick + rng.uniform(*HOLD_S), "cmd": WALKS[int(rng.integers(len(WALKS)))] if e % 2 else (0, 0, 0)}


def job(spec):
    import torch

    from evals.mujoco import runner as R
    from evals.mujoco.sim import MarlMujoco
    torch.set_num_threads(1)
    e, settings, export, seed = spec
    p = plan(e, seed)
    m, bodies = model()
    sim = MarlMujoco({b: R.actor(Path(export), b) for b in ("legs", "arms")}, settings, physics="isaac", model=m)
    sim.set_reward_share(**R.reward_share(settings, None))
    sim.reset(np.random.default_rng(seed + e))
    R.reset_actors(sim)
    pool = R.GoalPool(settings)
    standing = [(mask & 1) != 0 for mask in pool.masks]
    sim.set_arm_goal(*pool.draw(np.random.default_rng(seed + 10_000 + e), where=standing))
    obs, dt = sim.observations(), sim.policy_dt
    T = int(round((p["t_drop"] + EVENT_S + 0.5) / dt))
    err, fell = np.full(T, np.nan), False
    for k in range(T):
        t = k * dt
        sim.vel_cmd = np.array(p["cmd"] if t >= 1.0 else (0, 0, 0), float)
        set_weight(sim.m, bodies[p["hand"]], weight_at(t, p["t_pick"], p["t_drop"], p["kg"]))
        obs = sim.step(obs)
        err[k] = R.wrist_errors(sim)[0][p["hand"]]
        if R.fell(sim):
            fell = True
            break
    return {**p, "err": err, "dt": dt, "fell": fell, "gait": float(settings["gait_period"])}


def smooth(err: np.ndarray, n: int) -> np.ndarray:
    """The mean of the last n samples (fewer at the start)."""
    c = np.cumsum(np.r_[0.0, err])
    i = np.arange(1, len(err) + 1)
    lo = np.maximum(i - n, 0)
    return (c[i] - c[lo]) / (i - lo)


def event(err: np.ndarray, dt: float, t0: float) -> dict:
    """before, peak and recover (module docstring) of the event starting at t0, on the smoothed error."""
    k0, n = int(round(t0 / dt)), lambda s: int(round(s / dt))  # noqa: E731
    before = float(err[k0 - n(1.0):k0].mean())
    after = err[k0:k0 + n(EVENT_S)]
    ok = np.abs(after) <= before + RECOVER_M
    stay, recover, run = n(STAY_S), EVENT_S, 0
    last_out = np.flatnonzero(~ok[: n(2.0)])
    start = int(last_out[0]) if len(last_out) else 0  # nothing to recover from before the error first leaves the band
    if len(last_out) == 0:
        recover = 0.0
    else:
        for k in range(start, len(after)):
            run = run + 1 if ok[k] else 0
            if run == stay:
                recover = (k - stay + 1) * dt
                break
    return {"before": before, "peak": float(after[: n(2.0)].max() - before), "recover": float(recover)}


def summarise(results: list[dict]) -> dict:
    rows, left_out = [], 0
    for r in results:
        if r["fell"]:
            continue
        s = smooth(r["err"], int(round(r["gait"] / r["dt"])))
        pick, drop = event(s, r["dt"], r["t_pick"]), event(s, r["dt"], r["t_drop"])
        if pick["before"] > HELD_M:
            left_out += 1
            continue
        for kind, ev in (("pickup", pick), ("release", drop)):
            rows.append({"walking": r["walking"], "kg": r["kg"], "kind": kind, **ev})
    out = {"episodes": len(results), "falls": sum(r["fell"] for r in results), "left_out": left_out, "groups": {}}
    for judged, name in ((True, ""), (False, f"_{OUT_OF_RANGE_KG}kg")):
        for w in (False, True):
            for kind in ("both", "pickup", "release"):
                g = [x for x in rows if x["walking"] == w and (x["kg"] != OUT_OF_RANGE_KG) == judged
                     and kind in ("both", x["kind"])]
                if g:
                    a = {k: np.array([x[k] for x in g]) for k in ("before", "peak", "recover")}
                    out["groups"][("walking" if w else "standing") + f"_{kind}{name}"] = {
                        "n": len(g), "before_median_mm": 1e3 * float(np.median(a["before"])),
                        "peak_median_mm": 1e3 * float(np.median(a["peak"])), "peak_p95_mm": 1e3 * float(np.percentile(a["peak"], 95)),
                        "recover_median_s": float(np.median(a["recover"])), "recover_p95_s": float(np.percentile(a["recover"], 95)),
                        "not_recovered": float((a["recover"] >= EVENT_S).mean())}
    return out


def better(x: dict, y: dict) -> tuple[bool, list[str]]:
    """The CRITERIA (module docstring): whether x handles a sudden weight better than y, and what failed."""
    why = [] if x["falls"] <= y["falls"] else [f"falls {x['falls']} > {y['falls']}"]
    for g in ("standing_both", "walking_both"):
        a, b = x["groups"][g], y["groups"][g]
        for k in ("peak_p95_mm", "recover_median_s"):
            if not a[k] <= 0.8 * b[k]:
                why.append(f"{g} {k} {a[k]:.3g} vs {b[k]:.3g}")
        if a["before_median_mm"] > b["before_median_mm"] + 2.0:
            why.append(f"{g} before {a['before_median_mm']:.3g} vs {b['before_median_mm']:.3g} mm")
    return not why, why


def main() -> int:
    from concurrent.futures import ProcessPoolExecutor

    from evals.common import outputs, runs
    from evals.mujoco.policy import combined_settings, export_for
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint")
    p.add_argument("--export", help="Score an export folder instead (with --out).")
    p.add_argument("--compare", nargs=2, metavar=("X.json", "Y.json"), help="Apply the criteria: is X better than Y?")
    p.add_argument("--episodes", type=int, default=120)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=9000)
    p.add_argument("--out")
    a = p.parse_args()
    if a.compare:
        x, y = (json.load(open(f)) for f in a.compare)
        if any(x[k] != y[k] for k in ("episodes", "seed")):
            raise SystemExit("not the same episodes")
        ok, why = better(x, y)
        print("BETTER" if ok else "NO BETTER: " + "; ".join(why))
        return 0
    if bool(a.checkpoint) == bool(a.export) or (a.export and not a.out):
        p.error("--checkpoint, or --export with --out")
    source = os.path.abspath(a.checkpoint or a.export)
    export = Path(source) if a.export else export_for(source, outputs.eval_dir(runs.name(runs.run_dir_of(source)), "mujoco", "exports"))
    settings = combined_settings(export, export)
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(job, [(e, settings, str(export), a.seed) for e in range(a.episodes)]))
    out = {"source": source, "seed": a.seed, **summarise(results)}
    base = a.out or str(outputs.eval_dir(runs.name(runs.run_dir_of(source)), "mujoco", "arms", f"sudden_hand_load_{runs.step_of(source)}"))
    os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
    json.dump(out, open(base + ".json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    print(f"[evals] wrote {base}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
