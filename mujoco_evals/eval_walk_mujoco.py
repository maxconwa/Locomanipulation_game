"""The walking test, MuJoCo side: the schedule of eval_sim2sim_walk.py (walk.py) through the MuJoCo port.

    python mujoco_evals/eval_walk_mujoco.py --checkpoint <run>/checkpoints/agent_<N>.pt --out <dir> \
        [--physics robocasa|isaac] [--runs 4] [--schedule ...]

Each run is one robot from mujoco_sim's reset (the task's small reset noise, seeded by the run index) walking the
schedule with deterministic actors and the observation noise the env trains with, as the Isaac side does; a fall
resets it. The legs see the gait clock (human_control.HumanControlSim). Writes <dir>/mujoco_<physics>.json and
prints its segments beside <dir>/isaac.json when that exists.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

# the repository root in place of this directory, so mujoco_evals' modules are only ever imported as mujoco_evals.*
sys.path[0] = str(Path(__file__).resolve().parents[1])
from mujoco_evals import common as C  # noqa: E402
from mujoco_evals import walk  # noqa: E402
from mujoco_evals.mujoco_sim import apply, qconj  # noqa: E402


def _run(job) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """One run: per-step pelvis velocity (vx, vy, wz, pelvis frame), counted mask and the item of each fall."""
    from mujoco_evals.eval_mujoco import _estimator_for
    from mujoco_evals.human_control import HumanControlSim
    from mujoco_evals.mujoco_sim import load_estimator
    from mujoco_evals.policy import load_actors

    seed, checkpoint, physics, schedule = job
    events = walk.parse_schedule(schedule)
    rest = np.array(json.loads((C.GOALS_DIR / "tables_meta.json").read_text())["rest_pose_b"], dtype=float)
    sim = HumanControlSim(load_actors(checkpoint), load_estimator(_estimator_for(checkpoint)), physics=physics,
                          rest_pose_b=rest, target_limits=C.read_target_limits(Path(checkpoint).parent.parent))
    rng = np.random.default_rng(seed)
    sim.reset(rng)
    obs = sim.observations()
    steps = int(round(sum(e["duration"] for e in events) / C.POLICY_DT))
    vel, counted, falls = np.zeros((steps, 3)), np.ones(steps, dtype=bool), []
    restarted = -1e9
    for step in range(steps):
        t = step * C.POLICY_DT
        i = walk.event_index(events, t)
        # the actors see it from the next step's observations on, as on the Isaac side
        sim.vel_cmd = np.array(events[i]["cmd"], dtype=float)
        obs = sim.step(obs)
        q = sim.d.qpos[3:7]
        vel[step, :2] = apply(np.zeros(3), qconj(q), np.r_[sim.d.qvel[0:3], 1.0, 0, 0, 0])[:2]
        vel[step, 2] = sim.d.qvel[5]                    # the free joint's angular velocity is in the pelvis frame
        if sim.fell():
            falls.append(i)
            restarted = t + C.POLICY_DT
            sim.reset(rng)
            obs = sim.observations()
        counted[step] = t + C.POLICY_DT - restarted >= walk.SETTLE_AFTER_FALL_S
    return vel, counted, falls


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--physics", choices=["robocasa", "isaac"], default="robocasa")
    p.add_argument("--runs", type=int, default=4)
    p.add_argument("--schedule", default=walk.DEFAULT_SCHEDULE)
    a = p.parse_args()

    checkpoint = str(Path(a.checkpoint).resolve())
    events = walk.parse_schedule(a.schedule)
    jobs = [(seed, checkpoint, a.physics, a.schedule) for seed in range(a.runs)]
    with mp.get_context("spawn").Pool(min(a.runs, os.cpu_count() or 1)) as pool:
        runs = pool.map(_run, jobs)
    steps = len(runs[0][0])
    ev = np.array([walk.event_index(events, k * C.POLICY_DT) for k in range(steps)])
    per_env = [walk.score(events, ev, vel, counted, falls, C.POLICY_DT) for vel, counted, falls in runs]
    os.makedirs(a.out, exist_ok=True)
    side = f"mujoco_{a.physics}"
    result = walk.write(os.path.join(a.out, f"{side}.json"), side, {
        "checkpoint": checkpoint, "schedule": a.schedule, "runs": a.runs}, per_env)
    results = [result]
    isaac = Path(a.out) / "isaac.json"
    if isaac.is_file():
        results.insert(0, json.loads(isaac.read_text()))
    print(walk.table(results))
    print(f"[eval_walk_mujoco] {a.runs} runs, falls {[len(r[2]) for r in runs]}; wrote {a.out}/{side}.json")


if __name__ == "__main__":
    main()
