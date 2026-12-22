"""How often a policy touches itself, a score of its own beside the scorecards: they run CL_Assets' MJCF, whose torso,
head and upper arms are not solid, and stay as they are.

    python -m evals.mujoco.self_contact --checkpoint <run>/checkpoints/agent_<N>.pt [--colliders isaac+palm]
        [--num_envs 60] [--workers 12] [--seed 7] [--out <base>]

The legs scorecard's coupled program (scripted velocity commands, the arms policy on its export pool's goals, a new one
every GOAL_EVERY_S) with the links solid (colliders.py), the feet the MJCF's. The contacts push back, so the motion is
not the scorecard's: compare this score with itself only. A step counts when an arm or hand touches the body or the
other arm. Reported per arm-goal time: the share in contact, contact episodes per minute, the longest, the share of
goals with any contact, the link pairs, and the share for two parts of a goal: its first 1.5 s (on the way) and the
rest. Writes <base>.json and .md.
"""

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

ON_THE_WAY_S = 1.5


def is_arm(body: str) -> bool:
    return any(k in body for k in ("shoulder", "elbow", "wrist", "finger", "gripper"))


def side_of(body: str) -> str | None:
    if not is_arm(body):
        return None
    return "left" if body.startswith(("left_shoulder", "left_elbow", "left_wrist", "leftg_")) else "right"


def counted(pair) -> bool:
    """An arm against the body, or the two arms; not an arm against itself, nor the legs."""
    a, b = (side_of(x) for x in pair)
    return (a is not None or b is not None) and a != b


def job(spec):
    import torch

    from evals.mujoco import colliders as K
    from evals.mujoco import runner as R
    from evals.mujoco.legs.get_scorecard import GOAL_EVERY_S
    from evals.mujoco.sim import MarlMujoco
    torch.set_num_threads(1)
    e, cmds, settings, export, seed, colliders, drive = spec
    sim = MarlMujoco({b: R.actor(Path(export), b) for b in ("legs", "arms")}, settings, physics="isaac",
                     model=K.model(colliders, keep_feet=True), drive=R.drive_params(drive, "isaac"))
    sim.set_reward_share(**R.reward_share(settings, None))
    sim.reset(np.random.default_rng(seed + e))
    R.reset_actors(sim)
    pool, goal_rng = R.GoalPool(settings), np.random.default_rng(seed + 10_000 + e)  # the coupled scorecard's goals
    every = int(round(GOAL_EVERY_S / sim.policy_dt))
    touch, pairs, depth = np.zeros(len(cmds), bool), collections.Counter(), 0.0
    obs, end = sim.observations(), len(cmds)
    for k in range(len(cmds)):
        sim.vel_cmd = cmds[k]
        if k % every == 0:
            sim.set_arm_goal(*pool.draw(goal_rng))
            obs = sim.observations()
        obs = sim.step(obs)
        for pair, deep in K.self_contacts(sim.m, sim.d).items():
            if counted(pair):
                touch[k] = True
                pairs[pair] += 1
                depth = max(depth, deep)
        if R.fell(sim):
            end = k + 1
            break
    return e, touch[:end], pairs, depth, end < len(cmds), every, sim.policy_dt


def episodes(touch: np.ndarray) -> np.ndarray:
    """Lengths (steps) of the runs of True."""
    edges = np.diff(np.r_[0, touch.astype(int), 0])
    return np.nonzero(edges == -1)[0] - np.nonzero(edges == 1)[0]


def summarise(results) -> dict:
    dt, every = results[0][6], results[0][5]
    touch = [r[1] for r in results]
    steps = sum(len(t) for t in touch)
    runs = np.concatenate([episodes(t) for t in touch])
    goals = [t[i:i + every] for t in touch for i in range(0, len(t), every)]
    n = int(round(ON_THE_WAY_S / dt))
    way, rest = np.concatenate([g[:n] for g in goals]), np.concatenate([g[n:] for g in goals])
    pairs = sum((r[2] for r in results), collections.Counter())
    return {"contact_share": sum(int(t.sum()) for t in touch) / steps,
            "contact_share_on_the_way": float(way.mean()), "contact_share_after": float(rest.mean()) if len(rest) else 0.0,
            "goals": len(goals), "goals_with_contact": float(np.mean([g.any() for g in goals])),
            "episodes_per_min": len(runs) / (steps * dt / 60.0), "longest_s": float(runs.max() * dt) if len(runs) else 0.0,
            "deepest_mm": 1e3 * max(r[3] for r in results), "falls": sum(r[4] for r in results),
            "minutes": steps * dt / 60.0, "pairs_share": {" - ".join(p): c / steps for p, c in pairs.most_common(12)}}


def main() -> int:
    from concurrent.futures import ProcessPoolExecutor

    from evals.common import runs
    from evals.mujoco import colliders as K
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint")
    p.add_argument("--export", help="Score an export folder instead (with --out).")
    p.add_argument("--colliders", default="isaac+palm", choices=K.COLLIDERS[1:])
    p.add_argument("--num_envs", type=int, default=60)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--drive", default="off", choices=["on", "off"])
    p.add_argument("--out")
    a = p.parse_args()
    from evals.common import legs_scorecard as L
    from evals.common import outputs
    from evals.mujoco import runner as R
    from evals.mujoco.legs.get_scorecard import D
    from evals.mujoco.policy import combined_settings, export_for
    if bool(a.checkpoint) == bool(a.export) or (a.export and not a.out):
        p.error("--checkpoint, or --export with --out")
    checkpoint = os.path.abspath(a.checkpoint or a.export)
    export = (Path(checkpoint) if a.export else
              export_for(checkpoint, outputs.eval_dir(runs.name(runs.run_dir_of(checkpoint)), "mujoco", "exports")))
    settings = combined_settings(export, export)
    cmds, _ = L.program(a.num_envs, D["segments_per_env"], float(settings["control_dt"]), np.random.default_rng(a.seed),
                        R.command_edges(settings))
    export = str(export)
    specs = [(e, cmds[e], settings, export, a.seed, a.colliders, a.drive) for e in range(a.num_envs)]
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(job, specs))
    out = {"checkpoint": checkpoint, "colliders": a.colliders, "seed": a.seed, "num_envs": a.num_envs, "drive": a.drive,
           **summarise(results)}
    base = a.out or os.path.join("logs/evals", runs.name(runs.run_dir_of(checkpoint)), "mujoco",
                                 f"self_contact_{runs.step_of(checkpoint)}_{a.colliders.replace('+', '_')}")
    os.makedirs(os.path.dirname(base), exist_ok=True)
    json.dump(out, open(base + ".json", "w"), indent=1)
    rows = "".join(f"| {k} | {v:.4g} |\n" for k, v in out.items() if isinstance(v, float) or k in ("goals", "falls"))
    pairs = "".join(f"| {k} | {v:.2%} |\n" for k, v in out["pairs_share"].items())
    open(base + ".md", "w").write(f"# Self-contact, {a.colliders} colliders: {checkpoint}\n\n| Metric | Value |\n|---|---|\n"
                                  f"{rows}\n| Link pair | Share of steps |\n|---|---|\n{pairs}")
    print(json.dumps(out, indent=1))
    print(f"[evals] wrote {base}.json / .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
