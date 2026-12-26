"""waypoints.py's cases in MuJoCo, on an exported policy, one robot per row (mujoco.CaseSim: the case's own robot).

    python -m evals.policy_tests.waypoints_mujoco --export <dir> --out m.npz [--workers 12]
        [--sets varied] [--groups turn hands] [--few 24] [--law-from <the run's checkout>] [--settings <export.yaml>]

Needs evals/common/target_walk.py and sim.walk (evals/mujoco/sim.py). Not the same as in Isaac: see mujoco.py."""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from evals.mujoco import colliders as COL
from evals.policy_tests import waypoints as WP
from evals.policy_tests.mujoco import FALL_HEIGHT, FALL_TILT, CaseSim, collision_shapes

CASES: dict = {}


def begin(a):
    """In every process, once: the cases, the policy's inputs and the run's own law. -> the legs' inputs."""
    import torch
    from evals.mujoco.policy import combined_settings
    torch.set_num_threads(1)
    settings = combined_settings(a.export, a.export)
    terms = settings["legs_obs_terms"]
    WP.prepare(a, WP.layout(terms, settings.get("target_odometry")), settings.get("target"))
    CASES.update(WP.load(a.cases))
    return terms


def wrist_misses(sim, spare: list) -> np.ndarray:
    """(2,) m, how far each wrist is from its goal, both on the true floor, as mujoco.py has them."""
    import mujoco
    if not spare:
        spare.append(mujoco.MjData(sim.m))
    now = spare[0]
    now.qpos[:] = sim.d.qpos   # after mj_step the body poses are still those before it
    mujoco.mj_kinematics(sim.m, now)
    return np.linalg.norm(np.array([now.xpos[w] for w in sim.wrists]) - np.asarray(sim.targets_w())[:, :3], axis=1)


def job(spec):
    from evals.mujoco import runner as R
    from evals.mujoco.policy import actor, combined_settings
    i, a = spec
    whole = ("trip_low", "trip_high", "trip_dq", "trip_tau", "joints", "payload_offset")
    c = {**{k: v[i] for k, v in WP.rows_of(CASES).items()}, **{k: CASES[k] for k in whole}}
    settings = combined_settings(a.export, a.export)
    sim = CaseSim({"legs": actor(a.export, "legs"), **({"arms": actor(a.export, "arms")} if a.correction == "on" else {})}, settings, c)
    walks = WP.Walks(CASES, [i])
    sim.walk = walks.walk
    sim.start(np.random.default_rng([int(CASES["seed"]), int(c["twin"])]))
    R.reset_actors(sim)
    now = lambda: WP.pelvis_row(*sim.root())  # noqa: E731
    pose = lambda: now()[None, [0, 1, 3]]  # noqa: E731
    walks.begin(pose())
    spare = []
    end, fell, rec = int(c["end"]), -1, WP.tape((int(c["end"]),))
    try:
        obs, limits = sim.observations(), (0.0, 1.0, 1.0)
    except KeyError as e:
        raise SystemExit(f"an input this simulator doesn't have: {e}; the run's: {sim.obs_terms}") from e
    for k in range(end):
        walks.before(k, pose())
        for at, key in ((c["goal_at"], "goal"), (c["hands_at"], "hands")):
            if k == at:
                sim.set_arm_goal(c[f"{key}_pose"], c[f"{key}_q"], drop=float(c[f"{key}_drop"]))
                obs = sim.observations()
        obs = sim.step(obs)
        p = now()
        for key, v in {**{key: v[0] for key, v in walks.now().items()}, "pelvis": p, "feet": sim.foot_forces().min(), "hands": wrist_misses(sim, spare), "trip": bool((sim.worst > limits).any())}.items():
            rec[key][k] = v
        if p[2] < FALL_HEIGHT or p[4] > FALL_TILT:
            fell = k
            break
    return i, rec, (fell if fell >= 0 else end), fell, walks.floor[0], collision_shapes(sim.m)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    WP.add_arguments(p)
    COL.add_argument(p)
    a = p.parse_args()
    terms = begin(a)
    rows = WP.choose(CASES, a.sets, a.groups, a.few, a.gate)
    WP.check_limits(CASES, rows)
    print(f"[waypoints] law {WP.sha(WP.FILES['law'])}, walk {WP.sha(WP.FILES['walk'])}, settings {WP.SETTINGS['walk']}; the legs read {WP.follows(terms)}", flush=True)
    rows = rows[np.argsort(-CASES["end"][rows], kind="stable")]   # the longest first
    got = []
    with Pool(a.workers, begin, (a,)) as pool:
        for g in pool.imap_unordered(job, [(int(i), a) for i in rows]):
            got.append(g)
            if len(got) % 100 == 0:
                print(f"[waypoints] {len(got)}/{len(rows)}", flush=True)   # no result here: a policy's stay unopened until its training is over
    got.sort(key=lambda g: g[0])
    from evals.common import conditions
    WP.save(a.out, CASES, [g[0] for g in got], {k: [g[1][k] for g in got] for k in WP.RECORDED}, [g[2] for g in got], [g[3] for g in got], np.stack([g[4] for g in got]),
            simulator="mujoco", policy=str(a.export), sees_target="target" in terms, follows=WP.follows(terms), shapes=got[0][5], commit=str(conditions.commit()), **WP.said(a))
    print(f"[waypoints] {len(got)} robots -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
