"""The crouch test (MuJoCo): does the pelvis follow the arm goal? Standing still, each robot gets goals (riding on
the stance frame, as training's) balanced over the pelvis drops the run's goals need (0 to curriculum_drop, the pool's steps), in a shuffled order, and
the pelvis height at the end of each goal is scored against the drop the goal needs. The legs and the arms policies
both run (`--legs_checkpoint`, default this checkpoint's own).

    python -m evals.mujoco.arms.get_crouch --checkpoint <run>/checkpoints/agent_<N>.pt [--legs_checkpoint <ckpt>]
        [--num_envs 32] [--repeats 2] [--goal_s 4] [--seed 7] [--plant isaac|robocasa] [--workers 4] [--force]
    python -m evals.mujoco.arms.get_crouch --run <run> [--steps all|last|N,M]

A goal that needs a drop d is drawn as training draws its goals at the last curriculum level, again until the pair's
drop is d (so the goals of one drop are training's own, given the drop). Each robot is reset once, then gets every
drop `--repeats` times, shuffled, `--goal_s` each (4 s: the shortest a training goal lasts), with no pause between.
The pelvis height is the mean over the goal's last second; a goal during which the robot fell is left out of the
heights and counts as not reached.

Reported:
  - crouch gain: minus the slope of the pelvis height over the needed drop (least squares over all goals): 1 = the
    pelvis lowers by the whole drop, 0 = it does not move with the goal. Its 95% interval is over the robots' own
    slopes; the crouch is goal-dependent when the interval is above 0. Target: >= 0.5.
  - step gain: the same, between consecutive goals (the change in pelvis height over the change in needed drop):
    what one robot does from one goal to the next, whatever height it settled at. The rise gain and the lowering
    gain are its two halves: the goals after which the next one needs less drop (the pelvis should rise) and more.
  - the correlation of the pelvis height with the goal's height above the ground, over all goals.
  - standing: the pelvis height for goals within the standing reach (drop 0), against the stance height. Target:
    within 5 cm of it. Split by the goal before (the first after the reset, after another such goal, after a goal
    needing >= 15 cm: the rise) and by the goal's own height (the top and the bottom third of these goals).
  - per drop: the pelvis height, what the goal needs (stance height - drop), the share reached (5 cm / 20 deg held
    1 s) and the wrists' end position error.

Writes logs/evals/<run>/mujoco/arms/crouch_<N>[_with_<legs run>_<M>].{json,md}; the json keeps every goal's record
("per_goal", robot-major, in the order given).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root
from evals.common import arms_scorecard as A  # noqa: E402
from evals.common import conditions as C  # noqa: E402
from evals.common import outputs, runs, scorecard  # noqa: E402
from evals.common.scorecard import Row  # noqa: E402
from evals.common import seeding as S  # noqa: E402
from evals.mujoco import colliders as COL  # noqa: E402

D = C.DEFAULTS[("mujoco", "arms")]
END_S = A.REACH_HOLD_S   # s: the pelvis height is the mean over the goal's last END_S
DRAW_TRIES = 2000        # draws until the pair's drop is the wanted one
LOW_DROP = 0.15          # m: a goal needing at least this is a "low" goal (the rise is scored after one)
GAIN_TARGET = 0.5        # the pelvis lowers by at least half of the drop the goal needs
STAND_TOL = 0.05         # m: goals within the standing reach, the pelvis within this of the stance height
POS_TOL, ROT_TOL = A.REACH_TOLS["5cm_20deg"]


def job(spec):
    """One robot: a reset, then its goals. Returns per goal (drop, goal height, pelvis start, pelvis end, end error,
    reached, fell)."""
    import torch

    from evals.mujoco import runner as R
    torch.set_num_threads(1)
    e, settings, arms_export, legs_export, plant, drops, repeats, goal_s, seed, share = spec
    sim = R.make_sim(settings, legs_export, arms_export, plant, pinned=False, share=share)
    rng = S.rng(seed, "robot", e)
    pool, goal_rng = R.GoalPool(settings), S.rng(seed, "goals", e)
    steps, last = int(round(goal_s / sim.policy_dt)), int(round(END_S / sim.policy_dt))
    held = int(round(A.REACH_HOLD_S / sim.policy_dt))
    order = goal_rng.permutation(np.repeat(np.asarray(drops, float), repeats))
    sim.reset(rng)
    R.reset_actors(sim)
    obs = sim.observations()
    rows = []
    for d in order:
        for _ in range(DRAW_TRIES):
            poses, joints = pool.draw(goal_rng, pool.levels)
            if abs(pool.drop - d) < 1e-6:
                break
        else:
            raise RuntimeError(f"no goal needing a {d:.2f} m drop in {DRAW_TRIES} draws")
        sim.set_arm_goal(poses, joints, drop=pool.drop)
        obs = sim.observations()
        start, z, err, inside, fell = float(sim.root()[0][2]), [], [], [], False
        for _ in range(steps):
            obs = sim.step(obs)
            if R.fell(sim):
                sim.reset(rng)
                R.reset_actors(sim)
                obs = sim.observations()
                fell = True
                break
            pos, rot = R.wrist_errors(sim)
            z.append(sim.root()[0][2])
            err.append(pos.mean())
            inside.append(bool((pos < POS_TOL).all() and (rot < ROT_TOL).all()))
        if fell:
            rows.append((d, float(sim.targets_w()[:, 2].mean()), start, np.nan, np.nan, False, True))
            continue
        run = np.convolve(np.asarray(inside, float), np.ones(held), mode="valid").max() if len(inside) >= held else 0.0
        rows.append((d, float(sim.targets_w()[:, 2].mean()), start, float(np.mean(z[-last:])),
                     float(np.mean(err[-last:])), bool(run >= held), False))
    return e, rows, sim.policy_dt


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of y over x; NaN when x does not vary."""
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (x * x).sum()) if (x * x).sum() > 1e-12 else float("nan")


def analyse(rec: np.ndarray, stance: float) -> dict:
    """rec (robots, goals, 7): job's rows. The module docstring says what is reported."""
    drop, z, err, reached, fell = rec[..., 0], rec[..., 3], rec[..., 4], rec[..., 5] > 0.5, rec[..., 6] > 0.5
    ok = ~fell
    gain = -_slope(drop[ok], z[ok])
    per_robot = np.array([-_slope(drop[e][ok[e]], z[e][ok[e]]) for e in range(len(rec)) if ok[e].sum() >= 3])
    per_robot = per_robot[np.isfinite(per_robot)]
    half = 1.96 * per_robot.std(ddof=1) / np.sqrt(len(per_robot)) if len(per_robot) > 1 else float("nan")
    # between consecutive goals of one robot, both without a fall
    pair = ok[:, 1:] & ok[:, :-1]
    d_drop, d_z = (drop[:, 1:] - drop[:, :-1])[pair], (z[:, 1:] - z[:, :-1])[pair]
    moved = np.abs(d_drop) > 1e-6

    def through_origin(m):
        return float(-(d_drop[m] * d_z[m]).sum() / (d_drop[m] ** 2).sum()) if m.any() else float("nan")
    step_gain, rise_gain, lower_gain = through_origin(moved), through_origin(d_drop < -1e-6), through_origin(d_drop > 1e-6)

    def mean(x):
        return float(np.mean(x)) if np.size(x) else float("nan")
    stand = ok & (drop < 1e-6)
    goal_h = rec[..., 1]
    thirds = np.quantile(goal_h[stand], [1 / 3, 2 / 3]) if stand.any() else (np.nan, np.nan)
    first = np.zeros_like(stand)
    first[:, 0] = stand[:, 0]
    after = np.zeros_like(stand)
    after[:, 1:] = stand[:, 1:] & ok[:, :-1]
    prev = np.concatenate([np.zeros((len(rec), 1)), drop[:, :-1]], axis=1)
    prev_z = np.concatenate([np.full((len(rec), 1), np.nan), z[:, :-1]], axis=1)
    after_low, after_stand = after & (prev >= LOW_DROP - 1e-6), after & (prev < 1e-6)
    low_after_stand = ok & (drop >= LOW_DROP - 1e-6) & (prev < 1e-6)
    low_after_stand[:, 0] = False
    low_after_stand[:, 1:] &= ok[:, :-1]
    by_drop = []
    for d in np.unique(drop):
        m = drop == d
        by_drop.append({"drop_m": float(d), "goals": int(m.sum()), "needed_height_m": stance - float(d),
                        "pelvis_height_m": mean(z[m & ok]), "pelvis_height_sd_m": float(np.std(z[m & ok])) if (m & ok).any() else float("nan"),
                        "reached": float(reached[m].mean()), "end_error_m": mean(err[m & ok]), "falls": int(fell[m].sum())})
    return {"crouch_gain": gain, "crouch_gain_robots_mean": mean(per_robot), "crouch_gain_ci95": float(half),
            "goal_dependent": bool(np.isfinite(half) and mean(per_robot) - half > 0.0),
            "crouch_r": float(-np.corrcoef(drop[ok], z[ok])[0, 1]) if ok.sum() > 2 else float("nan"),
            "step_gain": step_gain, "rise_gain": rise_gain, "lower_gain": lower_gain,
            "goal_height_r": float(np.corrcoef(goal_h[ok], z[ok])[0, 1]) if ok.sum() > 2 else float("nan"),
            "stand_height_high_goals_m": mean(z[stand & (goal_h >= thirds[1])]),
            "stand_height_low_goals_m": mean(z[stand & (goal_h <= thirds[0])]),
            "stand_height_m": mean(z[stand]), "stand_deficit_m": stance - mean(z[stand]),
            "stand_height_first_m": mean(z[first]), "stand_height_after_stand_m": mean(z[after_stand]),
            "stand_height_after_low_m": mean(z[after_low]), "rise_after_low_m": mean((z - prev_z)[after_low]),
            "lower_after_stand_m": mean((prev_z - z)[low_after_stand]),
            "low_height_m": mean(z[ok & (drop >= LOW_DROP - 1e-6)]),
            "range_m": mean(z[stand]) - mean(z[ok & (drop >= drop.max() - 1e-6)]),
            "reached": float(reached.mean()), "fall_rate": float(fell.mean()), "by_drop": by_drop,
            "counts": {"stand_first": int(first.sum()), "stand_after_stand": int(after_stand.sum()),
                       "stand_after_low": int(after_low.sum()), "low_after_stand": int(low_after_stand.sum())}}


def rows(res: dict) -> list[Row]:
    stance, sec = res["stance_height_m"], "Does the pelvis follow the goal? (standing)"
    out = [
        Row(sec, "crouch_gain", "Crouch gain: pelvis lowered per m of drop the goal needs", res["crouch_gain"], 1.0,
            GAIN_TARGET, "ge"),
        Row(sec, "crouch_gain_low95", "Crouch gain, lower end of the 95% interval over robots (goal-dependent if > 0)",
            res["crouch_gain_robots_mean"] - res["crouch_gain_ci95"]),
        Row(sec, "crouch_r", "Correlation of the pelvis's lowering with the needed drop", res["crouch_r"], 1.0),
        Row(sec, "step_gain", "Step gain: change in pelvis height per m change in needed drop, goal to goal",
            res["step_gain"], 1.0),
        Row(sec, "rise_gain", "Rise gain: the same, when the next goal needs less drop (the pelvis should rise)",
            res["rise_gain"], 1.0),
        Row(sec, "lower_gain", "Lowering gain: the same, when the next goal needs more drop", res["lower_gain"], 1.0),
        Row(sec, "goal_height_r", "Correlation of the pelvis height with the goal's height above the ground",
            res["goal_height_r"], 1.0),
        Row(sec, "range_m", "Pelvis height, in-reach goals less the deepest goals (m)", res["range_m"],
            res["by_drop"][-1]["drop_m"]),
    ]
    sec = "Standing for goals within the standing reach (pelvis height, m)"
    out += [
        Row(sec, "stand_height_m", "All in-reach goals", res["stand_height_m"], stance, stance - STAND_TOL, "ge"),
        Row(sec, "stand_height_first_m", "First goal after the reset", res["stand_height_first_m"], stance),
        Row(sec, "stand_height_after_stand_m", "After another in-reach goal", res["stand_height_after_stand_m"], stance),
        Row(sec, "stand_height_after_low_m", f"After a goal needing >= {LOW_DROP * 100:.0f} cm",
            res["stand_height_after_low_m"], stance),
        Row(sec, "stand_height_high_goals_m", "In-reach goals in the top third by goal height",
            res["stand_height_high_goals_m"], stance),
        Row(sec, "stand_height_low_goals_m", "In-reach goals in the bottom third by goal height",
            res["stand_height_low_goals_m"], stance),
        Row(sec, "rise_after_low_m", f"Rise from a goal needing >= {LOW_DROP * 100:.0f} cm to the in-reach goal after it",
            res["rise_after_low_m"]),
        Row(sec, "lower_after_stand_m", f"Lowering from an in-reach goal to a goal needing >= {LOW_DROP * 100:.0f} cm after it",
            res["lower_after_stand_m"]),
    ]
    sec = "By the drop the goal needs: pelvis height (m; reference: the height the goal needs)"
    out += [Row(sec, f"pelvis_drop_{round(b['drop_m'] * 100):02d}cm", f"{b['drop_m'] * 100:.0f} cm drop ({b['goals']} goals)",
                b["pelvis_height_m"], b["needed_height_m"]) for b in res["by_drop"]]
    sec = "By the drop the goal needs: reached 5 cm / 20 deg held 1 s, share of all goals"
    out += [Row(sec, f"reached_drop_{round(b['drop_m'] * 100):02d}cm", f"{b['drop_m'] * 100:.0f} cm drop", b["reached"])
            for b in res["by_drop"]]
    sec = "By the drop the goal needs: wrists' end position error (cm)"
    out += [Row(sec, f"end_error_drop_{round(b['drop_m'] * 100):02d}cm", f"{b['drop_m'] * 100:.0f} cm drop",
                b["end_error_m"] * 100.0, digits=1) for b in res["by_drop"]]
    return out


def header(res: dict) -> str:
    c = res["counts"]
    verdict = ("goal-dependent: the pelvis lowers with the drop the goal needs" if res["goal_dependent"] else
               "not scored: too few goals without a fall" if not math.isfinite(res["crouch_gain_ci95"]) else
               "not goal-dependent: the interval of the crouch gain includes 0")
    return (f"# Crouch test (mujoco): {res['run']} @ {res['step']}\n\n"
            f"{res['num_envs']} robots x {res['goals']} goals, {res['goal_s']:g} s each, standing still, goals"
            f" balanced over the drops they need ({', '.join('{:.0f}'.format(b['drop_m'] * 100) for b in res['by_drop'])} cm),"
            f" shuffled per robot; pelvis height = the mean over a goal's last {END_S:g} s; stance height"
            f" {res['stance_height_m']:.3f} m.\n"
            f"Legs: {res['other_policy']}. Plant {res['plant']}.\n"
            f"Falls: {res['fall_rate'] * 100:.1f}% of goals. Reached 5 cm / 20 deg: {res['reached'] * 100:.0f}% of goals.\n"
            f"**Verdict: {verdict}** (gain {res['crouch_gain']:.2f}; over robots {res['crouch_gain_robots_mean']:.2f}"
            f" +- {res['crouch_gain_ci95']:.2f}).\n"
            f"Goals behind the split rows: first after the reset {c['stand_first']}, after an in-reach goal"
            f" {c['stand_after_stand']}, after a low goal {c['stand_after_low']}, low after in-reach {c['low_after_stand']}.\n"
            f"Code {res['code_commit']}, conditions {res['conditions_hash']}.")


def out_base(checkpoint: str, a) -> str:
    tail = ""
    if a.legs_checkpoint != "same":
        tail = f"_with_{runs.short(runs.run_dir_of(a.legs_checkpoint))}_{runs.step_of(a.legs_checkpoint)}"
    if a.plant != "isaac":
        tail += f"_{a.plant}"
    tail += C.colliders_suffix(a.colliders) + S.suffix()
    return str(outputs.base(runs.name(runs.run_dir_of(checkpoint)), "mujoco", "arms", "crouch", runs.step_of(checkpoint), tail))


def score_one(a, checkpoint: str) -> int:
    from evals.mujoco import runner as R
    from evals.mujoco.policy import combined_settings, export_for
    base = a.out or out_base(checkpoint, a)
    if outputs.cached(base) and not a.force:
        print(f"[evals] cached: {base}.json")
        return 0
    run_dir = runs.run_dir_of(checkpoint)
    arms_export = export_for(checkpoint, outputs.eval_dir(runs.name(run_dir), "mujoco", "exports"))
    lc = checkpoint if a.legs_checkpoint == "same" else os.path.abspath(a.legs_checkpoint)
    legs_export = export_for(lc, outputs.eval_dir(runs.name(runs.run_dir_of(lc)), "mujoco", "exports"))
    settings = combined_settings(legs_export, arms_export)
    if not settings["arm_goals"]:
        raise SystemExit("[evals] the arms' export never trained an arm goal (arm_goals: false)")
    share = R.reward_share(settings, a.reward_share)
    pool = R.GoalPool(settings)
    drops = [float(d) for d in pool.drops if d <= pool.max_drop + 1e-6]
    stance = float(settings["arm_goal_sampler"]["stance_height"])
    specs = [(e, settings, str(arms_export), str(legs_export), a.plant, drops, a.repeats, a.goal_s, a.seed, share)
             for e in range(a.num_envs)]
    print(f"[evals] mujoco crouch test: {a.num_envs} robots x {len(drops) * a.repeats} goals ({a.goal_s:g} s each),"
          f" drops {drops}, plant {a.plant}, legs {legs_export}, reward share {share}", flush=True)
    with Pool(a.workers) as p:
        results = sorted(p.map(job, specs), key=lambda x: x[0])
    rec = np.array([r[1] for r in results], float)
    res = analyse(rec, stance)
    res.update(backend="mujoco", body="arms", test="crouch", run=runs.name(run_dir), step=runs.step_of(checkpoint),
               checkpoint=checkpoint, export=str(arms_export), plant=a.plant, other_policy=f"legs policy {legs_export}",
               num_envs=a.num_envs, goals=len(drops) * a.repeats, goal_s=a.goal_s, stance_height_m=stance,
               policy_dt=results[0][2],
               per_goal={"drop_m": rec[..., 0].ravel().round(4).tolist(), "goal_height_m": rec[..., 1].ravel().round(4).tolist(),
                         "pelvis_start_m": rec[..., 2].ravel().round(4).tolist(),
                         "pelvis_end_m": [None if np.isnan(v) else round(float(v), 4) for v in rec[..., 3].ravel()],
                         "end_error_m": [None if np.isnan(v) else round(float(v), 4) for v in rec[..., 4].ravel()],
                         "reached": (rec[..., 5] > 0.5).ravel().tolist(), "fell": (rec[..., 6] > 0.5).ravel().tolist()},
               **C.stamp("mujoco", "arms", test="crouch", standing="riding", num_envs=a.num_envs, repeats=a.repeats, goal_s=a.goal_s,
                         drops=drops, seed=a.seed, plant=a.plant, actions="mean", legs="policy",
                         wrist_up_cone_deg=R.wrist_up_cone(settings), **R.reward_share_condition(share),
                         **C.colliders_condition(a.colliders), **S.condition()))
    scorecard.write(base, res, rows(res), header(res))
    print(open(base + ".md").read())
    print(f"[evals] wrote {base}.json / .md")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint")
    p.add_argument("--run")
    p.add_argument("--steps", default="all")
    p.add_argument("--legs_checkpoint", default="same", help="The legs policy (`same`: this checkpoint's own).")
    p.add_argument("--num_envs", type=int, default=32)
    p.add_argument("--repeats", type=int, default=2, help="Goals per needed drop, per robot.")
    p.add_argument("--goal_s", type=float, default=A.GOAL_S, help="Seconds per goal.")
    p.add_argument("--seed", type=int, default=D["seed"])
    p.add_argument("--plant", default=D["plant"], choices=["isaac", "robocasa"])
    p.add_argument("--reward_share", type=C.reward_share, default=None)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument("--force", action="store_true")
    p.add_argument("--out")
    COL.add_argument(p)
    S.add_argument(p)
    a = p.parse_args()
    if a.run:
        from evals.common import dispatch
        code = 0
        for _, ckpt in dispatch.select(runs.resolve(a.run), a.steps):
            code |= score_one(a, str(ckpt))
        return code
    if not a.checkpoint:
        p.error("--checkpoint or --run")
    return score_one(a, os.path.abspath(a.checkpoint))


if __name__ == "__main__":
    sys.exit(main())
