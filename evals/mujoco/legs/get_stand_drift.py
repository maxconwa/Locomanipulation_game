"""Stand drift in MuJoCo: how far a policy pair's legs wander under a zero velocity command while the arms work.

GOLEM's stacking sim shows the legs drifting 0.10-0.17 m and up to 0.29 rad through the skills' "settle" phases, with
the velocity command at zero and the arms moving. This measures the same in the eval sim. Each episode is a reset and
SETTLE_S at rest, then --seconds with a zero velocity command and the arms either:
  skills  the arms policy replaying one real skill run's goals (skill_goals.npz, as evals/mujoco/arms/get_skill_replay:
          its goals in order from the run's start, each held its recorded hold, sent as lmg_deploy sends them);
  still   the arms policy running with no goal sent: the arms at rest (the control).

Per episode, from the pelvis (the free joint) and the feet's contact forces:
  xy_drift_m_per_min   the pelvis's net xy displacement over the window, per minute
  yaw_drift_rad_per_min  its net heading change, per minute
  max5_xy_m / max5_yaw_rad  the largest net xy displacement / heading change over any WINDOW_S
  path_m               the pelvis's xy path length (the stepping sway included)
  foot_shift_m         the larger of the two feet's net xy displacement over the window (with no steps: how far they
                       slid; a path length would add up the contact jitter, ~0.4 m a minute standing still)
  feet_rel_mm          the left foot's net xy shift in the right foot's frame (what forward kinematics alone gives on
                       the robot: a slide of one foot against the other, blind to both sliding together)
  steps_per_min        touchdowns of either foot (the contact force rising past TOUCH_N after falling under LIFT_N)
  fell                 whether it fell (the window cut there)

    python -m evals.mujoco.legs.get_stand_drift --export <dir> [--export <dir> ...] [--label B ...]
        [--goals skill_goals.npz] [--seq left_only] [--arms skills,still] [--episodes 10] [--seconds 60]
        [--plant robocasa] [--drive on] [--workers 2] [--out <base>]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root

SETTLE_S = 3.0
WINDOW_S = 5.0
TOUCH_N, LIFT_N = 100.0, 20.0


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def set_contact(m, cone: str = "pyramidal", impratio: float | None = None, floor_friction: float | None = None):
    """The contact model's knobs: the friction cone, impratio, and the floor's sliding friction (the floor given
    priority, so its friction is the contact's whatever the feet's)."""
    import mujoco
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC if cone == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL
    if impratio is not None:
        m.opt.impratio = impratio
    if floor_friction is not None:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        m.geom_friction[g, 0], m.geom_priority[g] = floor_friction, 1


def job(spec):
    import torch

    from evals.mujoco import runner as R
    from evals.mujoco.arms import get_skill_replay as SR
    from evals.mujoco.policy import combined_settings
    torch.set_num_threads(1)
    label, export, mode, run, goals_path, plant, drive, seconds, seed, e, obs_delay_ms, contact = spec
    settings = combined_settings(export, export)
    sim = R.make_sim(settings, export, export, plant, drive=drive, obs_delay_ms=obs_delay_ms)
    set_contact(sim.m, **contact)
    rng = np.random.default_rng(seed + e)
    sim.reset(rng)
    R.reset_actors(sim)
    sim.vel_cmd = np.zeros(3)
    obs = sim.observations()
    dt = sim.policy_dt
    for _ in range(int(round(SETTLE_S / dt))):
        obs = sim.step(obs)
    goals = []
    if mode == "skills":
        offsets = sim._kin.grasp_offset.numpy().astype(float)
        goals = SR.skill_goals(goals_path, run, "upper_ik", offsets)
    pool = R.GoalPool(settings)
    rot_weight = float(settings["arm_ik"]["solve"]["rot_weight"])
    n = int(round(seconds / dt))
    xy, yaw, force = np.zeros((n, 2)), np.zeros(n), np.zeros((n, 2))
    feet = np.zeros((n, 2, 2))
    rel = np.zeros((n, 2))
    gi, next_goal_k, last_poses, fell, sent = 0, 0, None, False, 0
    k = 0
    for k in range(n):
        if goals and k >= next_goal_k:
            g = goals[gi % len(goals)]
            _, _, last_poses = SR.send_goal(sim, g, pool, rot_weight, last_poses)
            next_goal_k = k + max(1, int(round(g["hold_s"] / dt)))
            gi, sent = gi + 1, sent + 1
            obs = sim.observations()
        obs = sim.step(obs)
        p, q = sim.root()
        xy[k], yaw[k], force[k] = p[:2], yaw_of(q), sim.foot_forces()
        feet[k] = [sim.d.xpos[f][:2] for f in sim.feet]
        Rr = sim.d.xmat[sim.feet[1]].reshape(3, 3)
        rel[k] = (Rr.T @ (sim.d.xpos[sim.feet[0]] - sim.d.xpos[sim.feet[1]]))[:2]
        if R.fell(sim):
            fell = True
            break
    m = k + 1
    xy, yaw, force, feet, rel = xy[:m], np.unwrap(yaw[:m]), force[:m], feet[:m], rel[:m]
    t = m * dt
    w = max(1, int(round(WINDOW_S / dt)))
    if m > w:
        max5_xy = float(np.linalg.norm(xy[w:] - xy[:-w], axis=1).max())
        max5_yaw = float(np.abs(yaw[w:] - yaw[:-w]).max())
    else:
        max5_xy = max5_yaw = float("nan")
    steps = 0
    for f in range(2):
        down = force[0, f] > TOUCH_N
        for v in force[:, f]:
            if down and v < LIFT_N:
                down = False
            elif not down and v > TOUCH_N:
                down, steps = True, steps + 1
    return {"label": label, "mode": mode, "run": run, "episode": e, "fell": fell, "seconds": round(t, 2),
            "goals_sent": sent,
            "xy_drift_m_per_min": float(np.linalg.norm(xy[-1] - xy[0]) / t * 60),
            "yaw_drift_rad_per_min": float(abs(yaw[-1] - yaw[0]) / t * 60),
            "max5_xy_m": max5_xy, "max5_yaw_rad": max5_yaw,
            "path_m": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
            "foot_shift_m": float(np.linalg.norm(feet[-1] - feet[0], axis=1).max()),
            "feet_rel_mm": float(1e3 * np.linalg.norm(rel[-1] - rel[0])),
            "steps_per_min": steps / t * 60}


def table(rows: list[dict]) -> str:
    out = ["| policy | arms | episodes | falls | xy drift (m/min) median / max | yaw drift (rad/min) median / max |"
           " max 5 s xy (m) median / max | max 5 s yaw (rad) median / max | foot shift (m) median | L-in-R foot (mm) median / max | steps/min median |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault((r["label"], r["mode"]), []).append(r)
    for (label, mode), rs in groups.items():
        def mm(key):
            v = np.array([r[key] for r in rs], float)
            return f"{np.nanmedian(v):.3f} / {np.nanmax(v):.3f}"
        out.append(f"| {label} | {mode} | {len(rs)} | {sum(r['fell'] for r in rs)} | {mm('xy_drift_m_per_min')} |"
                   f" {mm('yaw_drift_rad_per_min')} | {mm('max5_xy_m')} | {mm('max5_yaw_rad')} |"
                   f" {np.median([r['foot_shift_m'] for r in rs]):.3f} |"
                   f" {mm('feet_rel_mm')} | {np.median([r['steps_per_min'] for r in rs]):.0f} |")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", action="append", required=True, help="An export folder with legs.pt and arms.pt.")
    p.add_argument("--label", action="append", help="A name per --export (default: the folder's name).")
    p.add_argument("--goals", default="/tmp/claude-1000/align/skill_goals.npz")
    p.add_argument("--seq", default="left_only")
    p.add_argument("--arms", default="skills,still")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--plant", default="robocasa", choices=["robocasa", "isaac"])
    p.add_argument("--drive", default="on", choices=["on", "off"])
    p.add_argument("--seed", type=int, default=7)
    from evals.common import conditions as C
    C.add_obs_delay_argument(p)
    p.add_argument("--cone", default="pyramidal", choices=["pyramidal", "elliptic"],
                   help="the friction cone (the MJCF's: pyramidal; GOLEM's lmg_sim: elliptic)")
    p.add_argument("--impratio", type=float, default=None, help="default: the MJCF's (1; lmg_sim: 20)")
    p.add_argument("--floor_friction", type=float, default=None, help="the floor's sliding friction (MJCF: 1)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", required=True, help="Output base: <out>.json and <out>.md")
    a = p.parse_args()
    from evals.mujoco.arms.get_skill_replay import skill_runs
    labels = a.label or [os.path.basename(os.path.normpath(x)) for x in a.export]
    runs = skill_runs(a.goals, "upper_ik", a.seq)
    specs = [(lab, os.path.abspath(ex), mode, runs[e % len(runs)], a.goals, a.plant, a.drive, a.seconds, a.seed, e,
              a.obs_delay_ms, {"cone": a.cone, "impratio": a.impratio, "floor_friction": a.floor_friction})
             for lab, ex in zip(labels, a.export) for mode in a.arms.split(",") for e in range(a.episodes)]
    print(f"[drift] {len(specs)} episodes on {a.workers} workers: {a.seconds:g} s zero command, plant {a.plant},"
          f" drive {a.drive}, obs delay {a.obs_delay_ms:g} ms, arms {a.arms}, goals {a.goals} ({a.seq}: {len(runs)} runs)", flush=True)
    with Pool(a.workers) as pool:
        rows = pool.map(job, specs)
    conditions = {"plant": a.plant, "drive": a.drive, "obs_delay_ms": a.obs_delay_ms, "cone": a.cone,
                  "impratio": a.impratio, "floor_friction": a.floor_friction, "seconds": a.seconds, "settle_s": SETTLE_S,
                  "window_s": WINDOW_S, "goals": a.goals, "seq": a.seq, "seed": a.seed}
    json.dump({"conditions": conditions, "episodes": rows}, open(a.out + ".json", "w"), indent=1)
    md = (f"# Stand drift under a zero velocity command\n\n{a.seconds:g} s per episode after {SETTLE_S:g} s at rest,"
          f" plant {a.plant}, hip-roll drive {a.drive}, joint readings {a.obs_delay_ms:g} ms late, {a.cone} cone,"
          f" impratio {a.impratio or 'MJCF'}, floor friction {a.floor_friction or 'MJCF'}. skills: the arms replaying a real {a.seq} run's goals"
          f" (skill_goals.npz, recorded holds); still: the arms policy with no goal (at rest).\n\n" + table(rows) + "\n")
    open(a.out + ".md", "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
