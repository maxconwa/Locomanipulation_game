"""The arms scorecard in MuJoCo: arm goals held in a row on the exported arms policy, scored as the Isaac arms
scorecard (evals/common/arms_scorecard.py), against the base controller alone under the same conditions.

    python -m evals.mujoco.arms.get_scorecard --checkpoint <run>/checkpoints/agent_<N>.pt [--legs_checkpoint <ckpt>|same]
    python -m evals.mujoco.arms.get_scorecard --run <run> [--steps all|last|<N>,...]   (the IK-only reference first)
        [--num_envs 125] [--goals 8] [--level 10] [--plant isaac|robocasa] [--ik_only]
        [--reward_share <v>|<legs>/<arms>] [--walk_stands] [--workers 12] [--force]

Every goal is drawn from the export's goal pool as training draws it (evals/mujoco/runner.py GoalPool) and held
GOAL_S.

Pinned (no --legs_checkpoint): the pelvis held by a weld at the stance height and the legs at their default pose; the
goals ride on the pelvis, from the standing reach (level 1).

Coupled (--legs_checkpoint, `same`: this checkpoint's own legs): the pelvis free and the legs policy running. Two
phases of --goals goals each, each from a reset:
  standing  the paper's workspace evaluation: zero velocity command, the goals riding on the stance frame, drawn from the goal
            curriculum's rows at --level (10: the whole pool, the box opened 0.3 m down, so about half need the legs
            to lower the pelvis);
  walking   the paper's loco-manipulation evaluation: per goal a new velocity command, a moving command drawn as
            training draws them (evals/common/legs_scorecard.py walking_commands), held WALK_LEAD_S before the goal is
            drawn and through it; the goals ride on the stance frame, drawn at --level too. --walk_stands: the
            commands drawn as training draws them one after another, stands included (a stand with probability
            rel_standing_envs: evals/common/legs_scorecard.py training_commands), not moving commands only.
Both phases also report the legs' velocity errors over the goals (arms_scorecard.legs_tracking).

--ik_only: no arms actor (the base controller alone): the reference, under the same conditions as the scorecard it is
the reference of (pinned or coupled with the same legs, --level, --reward_share), which its file name carries; a
scorecard takes its Reference column from that file only, and only if its conditions match.

--reward_share v: the lambda both actors observe, or L/A: the legs' L, the arms' A; in the file name. Without it each
agent's is 0.5, or the nearest its run trained with. The lambdas are stamped into the conditions either way.

Each scorecard's json also keeps every goal's record ("per_goal"; "walk"'s too), robot-major: its height (m above the
ground, the offset included), its height offset and whether it needs the legs, its reached flags (False with a
fall), whether the robot fell during it, and the pelvis height over it (mean, lowest, highest; None with a fall).
CPU only.

Writes logs/evals/<run>/mujoco/arms/scorecard_<N><conditions>.{json,md}, and the reference
scorecard_ik_only<conditions>.{json,md}; <conditions> is [_robocasa][_with_<legs run>_<M>[_level<k>]][_stands][_share<v>|
_share<L>-<A>][_drive][_obs<v>ms][_full][_ind] (_level only when not 10).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root
from evals.common import arms_scorecard as A  # noqa: E402
from evals.common import conditions as C  # noqa: E402
from evals.common import legs_scorecard as L  # noqa: E402
from evals.common import outputs, runs, scorecard  # noqa: E402
from evals.common import seeding as S  # noqa: E402
from evals.mujoco import colliders as COL  # noqa: E402

D = C.DEFAULTS[("mujoco", "arms")]
LEVEL = 10  # the goal curriculum's last level: the standing goals' height offsets over its full range


def job(spec):
    """One robot: per phase (standing; with legs, walking too) a reset and `goals` goals. Returns its recordings."""
    import torch

    from evals.mujoco import runner as R
    torch.set_num_threads(1)
    e, settings, arms_export, legs_export, plant, goals, seed, walk_cmds, share, level, drive, obs_delay_ms = spec
    coupled = legs_export is not None
    sim = R.make_sim(settings, legs_export, arms_export, plant, pinned=not coupled, share=share, drive=drive,
                     obs_delay_ms=obs_delay_ms)
    rng = S.rng(seed, "robot", e)
    pool, goal_rng = R.GoalPool(settings), S.rng(seed, "goals", e)
    steps, lead = int(round(A.GOAL_S / sim.policy_dt)), int(round(A.WALK_LEAD_S / sim.policy_dt))
    out = []
    for cmds in [None] + ([walk_cmds] if coupled else []):
        sim.reset(rng)
        R.reset_actors(sim)
        obs = sim.observations()
        rec = {"err": np.zeros((goals, steps, 2), np.float32), "rot": np.zeros((goals, steps, 2), np.float32),
               "pos": np.zeros((goals, steps, 2, 3), np.float32), "qd": np.zeros((goals, steps, 14), np.float32),
               "cmd": np.zeros((goals, steps, 3), np.float32), "vel": np.zeros((goals, steps, 3), np.float32),
               "pelvis": np.full((goals, steps), np.nan, np.float32),   # pelvis height (m); NaN from a fall on
               "fell": np.zeros(goals, bool),
               "height": np.zeros(goals, np.float32), "offset": np.zeros(goals, np.float32)}

        def step():
            """One policy step; True when the robot fell (it is then reset)."""
            nonlocal obs
            obs = sim.step(obs)
            if sim.pinned or not R.fell(sim):
                return False
            sim.reset(rng)
            R.reset_actors(sim)
            obs = sim.observations()
            return True

        for g in range(goals):
            if cmds is not None:  # the command first: the arm command reads it to tell a walk from a stand
                sim.vel_cmd = cmds[g]
                for _ in range(lead):
                    step()
            poses, joints = pool.draw(goal_rng, level if coupled else 1)  # pinned: no crouch
            sim.set_arm_goal(poses, joints, drop=pool.drop)
            obs = sim.observations()
            # the goal as drawn: both wrists' goal heights above the ground, averaged (the offset included)
            rec["height"][g], rec["offset"][g] = sim.targets_w()[:, 2].mean(), sim.z_offset
            for k in range(steps):
                if step():
                    rec["fell"][g] = True
                    break
                rec["err"][g, k], rec["rot"][g, k] = R.wrist_errors(sim)
                rec["pos"][g, k] = [sim.d.xpos[w] for w in sim.wrists]
                rec["qd"][g, k] = sim.d.qvel[sim.vadr[13:27]]
                rec["cmd"][g, k], rec["vel"][g, k] = sim.observed_cmd(), R.yaw_frame_velocity(sim)
                rec["pelvis"][g, k] = sim.root()[0][2]
        out.append(rec)
    return e, out, sim.policy_dt


def pelvis_per_goal(pelvis: np.ndarray, fell: np.ndarray) -> dict:
    """Each goal's pelvis height (m above the ground) over its GOAL_S: the mean, the lowest and the highest, robot-major;
    None for a goal with a fall. pelvis: (robots, goals, steps), fell: (robots, goals)."""
    flat, ok = pelvis.reshape(-1, pelvis.shape[-1]).astype(float), ~fell.ravel()
    return {f"pelvis_{name}_m": [round(float(f(row)), 4) if good else None for row, good in zip(flat, ok)]
            for name, f in (("mean", np.mean), ("min", np.min), ("max", np.max))}


def conditions_suffix(checkpoint: str, a) -> str:
    """What the file name says of the conditions: the plant if not the training's; coupled, the legs and the level
    if not the default; the reward share if given."""
    suffix = "" if a.plant == "isaac" else f"_{a.plant}"
    if a.legs_checkpoint:
        legs = checkpoint if a.legs_checkpoint == "same" else a.legs_checkpoint
        suffix += f"_with_{runs.short(runs.run_dir_of(legs))}_{runs.step_of(legs)}"
        if a.level != LEVEL:
            suffix += f"_level{a.level}"
    return (suffix + ("_stands" if a.legs_checkpoint and a.walk_stands else "") + C.reward_share_suffix(a.reward_share)
            + C.drive_suffix(a.drive) + C.obs_delay_suffix(a.obs_delay_ms)
            + C.colliders_suffix(a.colliders) + S.suffix())


def out_base(checkpoint, a) -> str:
    name = runs.name(runs.run_dir_of(checkpoint))
    tail = conditions_suffix(checkpoint, a)
    if a.ik_only:
        return str(outputs.base(name, "mujoco", "arms", "scorecard_ik_only" + tail, None))
    return str(outputs.base(name, "mujoco", "arms", "scorecard", runs.step_of(checkpoint), tail))


def reference_for(res: dict, path: str) -> dict | None:
    """The IK-only scorecard at path, if it was taken under res's conditions (but for the actions) with the same
    legs; None, and why, otherwise."""
    if res["ik_only"] or not os.path.isfile(path):
        return None
    ref = json.load(open(path))
    same = lambda d: {k: v for k, v in (d.get("conditions") or {}).items() if k != "actions"}  # noqa: E731
    if same(ref) != same(res) or ref.get("other_policy") != res.get("other_policy"):
        print(f"[evals] {path} was taken under other conditions ({same(ref)}, {ref.get('other_policy')}): no reference")
        return None
    return ref


def score_one(a, checkpoint: str):
    from evals.mujoco import runner as R
    from evals.mujoco.policy import combined_settings, export_for
    run_dir = runs.run_dir_of(checkpoint)
    base = a.out or out_base(checkpoint, a)
    if outputs.cached(base) and not a.force:
        print(f"[evals] cached: {base}.json")
        return 0
    arms_export = export_for(checkpoint, outputs.eval_dir(runs.name(run_dir), "mujoco", "exports"))
    legs_export = None
    if a.legs_checkpoint:
        lc = checkpoint if a.legs_checkpoint == "same" else os.path.abspath(a.legs_checkpoint)
        legs_export = export_for(lc, outputs.eval_dir(runs.name(runs.run_dir_of(lc)), "mujoco", "exports"))
    coupled = legs_export is not None
    settings = combined_settings(legs_export, arms_export)
    if not settings["arm_goals"]:
        raise SystemExit("[evals] the arms' export never trained an arm goal (arm_goals: false)")
    share = R.reward_share(settings, a.reward_share)
    rng = S.rng(a.seed, "commands")
    if a.walk_stands:
        walk = np.stack([L.training_commands(a.goals, rng, settings["command_sampler"]) for _ in range(a.num_envs)])
    else:
        walk = L.walking_commands(a.num_envs * a.goals, rng, settings["command_sampler"]).reshape(a.num_envs, a.goals, 3)
    specs = [(e, settings, None if a.ik_only else str(arms_export), str(legs_export) if coupled else None, a.plant,
              a.goals, a.seed, walk[e], share, a.level, a.drive, a.obs_delay_ms) for e in range(a.num_envs)]
    print(f"[evals] mujoco arms scorecard: {a.num_envs} robots x {a.goals} goals, plant {a.plant}, drive {a.drive},"
          f" {'the base controller alone' if a.ik_only else 'arms policy'},"
          f" legs {'policy ' + str(legs_export) + f', standing goals at level {a.level}' if coupled else 'pinned'},"
          f" reward share {share}"
          + (f"; walking phase: training's commands, {int((np.abs(walk).sum(-1) == 0).sum())} of {walk.shape[0] * walk.shape[1]}"
             " are stands" if coupled and a.walk_stands else ""), flush=True)
    with Pool(a.workers) as pool:
        results = sorted(pool.map(job, specs), key=lambda x: x[0])
    dt = results[0][2]

    def phase(i):
        rec = {k: np.stack([r[1][i][k] for r in results]) for k in results[0][1][i]}
        out = A.compute(rec["err"], rec["rot"], rec["pos"], rec["qd"], rec["fell"], dt)
        if coupled:
            out["legs_tracking"] = A.legs_tracking(rec["cmd"], rec["vel"], rec["fell"], dt, float(settings["gait_period"]))
        reached = {("reached" if name == "5cm_20deg" else f"reached_{name}"): flags
                   for name, flags in out.pop("per_goal_reached").items()}
        out["per_goal"] = {"height_m": rec["height"].ravel().round(4).tolist(),
                           "z_offset": rec["offset"].ravel().round(4).tolist(),
                           "needs_legs": (np.abs(rec["offset"]) > 1e-6).ravel().tolist(),
                           **reached, "fell": rec["fell"].ravel().tolist(),
                           **pelvis_per_goal(rec["pelvis"], rec["fell"])}
        return out
    res = phase(0)
    if coupled:
        res["walk"] = phase(1)
    res.update(backend="mujoco", body="arms", run=runs.name(run_dir), step=runs.step_of(checkpoint),
               checkpoint=checkpoint, export=str(arms_export), plant=a.plant, ik_only=a.ik_only, stochastic=False,
               level=a.level if coupled else None, other_policy=(f"legs policy {legs_export}" if coupled else None),
               overrides=[],
               **C.stamp("mujoco", "arms", num_envs=a.num_envs, goals=a.goals, seed=a.seed, plant=a.plant,
                         actions="zero" if a.ik_only else "mean", legs="policy" if coupled else "pinned",
                         **({"level": a.level, "walk": "training_with_stands" if a.walk_stands else "training",
                             "standing": "riding"} if coupled else {}),
                         wrist_up_cone_deg=R.wrist_up_cone(settings), **R.reward_share_condition(share),
                         **C.drive_condition(a.drive), **C.colliders_condition(a.colliders), **C.obs_delay_condition(a.obs_delay_ms),
                         **S.condition()))
    ref_path = out_base(checkpoint, argparse.Namespace(**{**vars(a), "ik_only": True})) + ".json"
    ref = reference_for(res, ref_path)
    res["reference"] = ref_path if ref else None
    scorecard.write(base, res, A.rows(res, ref), A.header(res, res["reference"]), A.footer(res))
    print(open(base + ".md").read())
    print(f"[evals] wrote {base}.json / .md")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint")
    p.add_argument("--run")
    p.add_argument("--steps", default="all")
    p.add_argument("--legs_checkpoint", help="Run this legs policy, the pelvis free (`same`: this checkpoint's).")
    p.add_argument("--num_envs", type=int, default=D["num_envs"])
    p.add_argument("--goals", type=int, default=D["goals"], help="Arm goals per robot (and per phase).")
    p.add_argument("--seed", type=int, default=D["seed"])
    p.add_argument("--level", type=int, default=LEVEL,
                   help="Coupled: the goal curriculum's level the goals (standing and walking) are drawn at.")
    p.add_argument("--plant", default=D["plant"], choices=["isaac", "robocasa"])
    C.add_drive_argument(p)
    C.add_obs_delay_argument(p)
    p.add_argument("--ik_only", action="store_true", help="No arms actor: the base controller alone (the reference).")
    p.add_argument("--walk_stands", action="store_true",
                   help="Coupled: the walking phase's commands as training draws them, stands included.")
    p.add_argument("--reward_share", type=C.reward_share, default=None,
                   help="The lambda the actors observe: `v` (both) or `legs/arms` (default 0.5, or the nearest the"
                        " run trained with).")
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument("--force", action="store_true")
    p.add_argument("--out")
    COL.add_argument(p)
    S.add_argument(p)
    a = p.parse_args()
    if a.run:
        from evals.common import dispatch
        code = 0
        if not a.ik_only:
            # the reference first, under the same conditions: one for the run pinned or with another run's legs, one
            # per step with the run's own legs (each step has its own)
            ref = argparse.Namespace(**{**vars(a), "ik_only": True, "out": None})
            last = dispatch.select(runs.resolve(a.run), a.steps)[-1:]
            code = dispatch.score_all(a.run, a.steps if a.legs_checkpoint == "same" else ",".join(str(s) for s, _ in last) or a.steps,
                                      lambda ckpt: score_one(ref, ckpt))
        return code | dispatch.score_all(a.run, a.steps, lambda ckpt: score_one(a, ckpt))
    if a.checkpoint:
        return score_one(a, os.path.abspath(a.checkpoint))
    p.error("--checkpoint or --run")


if __name__ == "__main__":
    sys.exit(main())
