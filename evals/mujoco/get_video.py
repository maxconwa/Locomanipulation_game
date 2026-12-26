"""A video of a policy in MuJoCo running THE command program (evals/common/program.py).

    python -m evals.mujoco.get_video --legs <ckpt or export dir> [--arms <ckpt or export dir>]
    python -m evals.mujoco.get_video --arms <ckpt or export dir>                  (the pelvis pinned)
        [--plant isaac|robocasa] [--reward_share <v>|<legs>/<arms>] [--seed 0] [--every 2] [--squat_offset -0.3]
        [--out <mp4>] [--save_program]

--save_program (legs and arms, without --elbows_out, a bias only this simulator's controller has): the program as run,
its goals with it, into <out>.program.json for evals.isaac.get_video --program, and a trace of every step into
<out>.trace.npz; evals.policy_tests.side_by_side joins the two videos.

Legs active: hung on the hoist with the feet off the ground, lowered onto its feet, the rope released (training's
rope model: a spring-damper at a hook on the torso carrying the program's share of the weight), then the moves,
each followed by a stop. Without --arms every arm joint is held at 0 rad. Arms active: a goal every GOAL_EVERY_S from
the arms export's goal pool at the goal curriculum's first level (riding on the stance frame: the pelvis's position at
stance_height over the floor), drawn as a thick RGB frame (x red, y green, z blue) at the goal and a thin one at the
wrist it moves. Legs and arms: right after the rope's release, standing still, four goals of
GOAL_EVERY_S, low, high, low, high (REACH_GOALS): a low goal needs the pelvis lowered by at least |--squat_offset| (m,
at most curriculum_drop), a high one has both wrists in the top HIGH_SHARE of the goal box's heights and needs no
drop; then the standing and the moves. The program ends with a squat goal, as the Isaac video's: standing still, a
low goal held SQUAT_S. Every goal is a pool row training can draw (runner.GoalPool: the wrist's z within the run's
up cone), made natural-looking by default (video only; training never sees this): --upright turns an upside-down
gripper over (180 deg about its approach axis, the pinch point kept: the parallel gripper's same grasp, the wrist's z
up), --elbows_out picks the goal's IK branch with the elbows out and keeps pushing them out in the wrists' null space
(sim.MarlMujoco.elbows_out), and a goal is drawn again (GOAL_TRIES) until its joint solution is within REACH_TOL of
it, the pelvis lowered by the goal's drop, with both elbows at least --min_elbow out. --upright 0 --elbows_out 0:
training's goals and solve exactly.
Arms alone: the pelvis pinned, goals only. On the ground: velocity arrows and
turn-rate arcs, commanded green, actual orange. Two tiles: a third-person tracking view and a side view.
--reward_share: the lambda the actors observe (default 0.5, or the nearest the run trained with).

A checkpoint is exported once into logs/evals/<run>/mujoco/exports. Writes logs/evals/<run>/mujoco/video_<N>[...].mp4
(the legs' run when given, else the arms') and a smaller copy (_small.mp4, 960 px, if ffmpeg is there). Needs
mujoco with an offscreen GL (MUJOCO_GL=egl is set if unset), imageio[ffmpeg], opencv.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # the repo root

import numpy as np  # noqa: E402

from evals.common import conditions, outputs, program, runs  # noqa: E402
from evals.mujoco import colliders as COL  # noqa: E402

AXIS_RGBA = [np.array(c, np.float32) for c in ([0.95, 0.1, 0.1, 1.0], [0.1, 0.85, 0.1, 1.0], [0.15, 0.3, 1.0, 1.0])]
CMD_RGBA = np.array([0.1, 0.9, 0.2, 0.9], np.float32)
ACT_RGBA = np.array([1.0, 0.55, 0.0, 0.9], np.float32)
ROPE_RGBA, HOOK_RGBA = np.array([1.0, 0.5, 0.05, 1.0], np.float32), np.array([0.9, 0.1, 0.1, 1.0], np.float32)
M_PER_MPS, RAD_PER_RADPS, ARROW_Z = 2.0, 2.0, 0.03
# training's rope (MarlEventCfg.prepose): spring-damper at a hook 0.55 m above the torso link
HOOK, ROPE_TOP = np.array([0.0, 0.0, 0.55]), 2.6
ROPE_KZ, ROPE_CZ, ROPE_KXY, ROPE_CXY = 3000.0, 400.0, 200.0, 100.0
TILE_W, TILE_H = 960, 540
SQUAT_S = 8.0  # s: the closing squat goal (evals/isaac/get_video.py)
REACH_GOALS = ("low", "high", "low", "high")  # the goals right after the release, GOAL_EVERY_S each
HIGH_SHARE = 1.0 / 3.0  # a high goal: both wrists in this top share of the goal box's heights
GOAL_TRIES, REACH_TOL = 60, 0.005  # the natural goals: draws per goal; m, the joint solution's wrist error at most


def resolve(spec: str) -> tuple[Path, Path | None]:
    """(export dir, checkpoint or None) for a checkpoint path or an export folder."""
    from evals.mujoco.policy import export_for
    p = Path(spec).resolve()
    if p.is_dir() and (p / "export.yaml").is_file():
        return p, None
    run_dir = runs.run_dir_of(p)
    return export_for(p, outputs.eval_dir(runs.name(run_dir), "mujoco", "exports")), p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legs")
    ap.add_argument("--arms")
    ap.add_argument("--plant", default="isaac", choices=["isaac", "robocasa"])
    ap.add_argument("--reward_share", type=conditions.reward_share, default=None,
                    help="The lambda the actors observe: `v` (both) or `legs/arms`.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=2, help="Render every n-th policy step (50 fps at 100 Hz).")
    ap.add_argument("--squat_offset", type=float, default=-0.3,
                    help="Legs and arms: the pelvis drop (m, as a negative offset) the low goals and the closing squat"
                         " goal need at least (at most the run's curriculum_drop); 0 = no squat goal.")
    ap.add_argument("--upright", type=int, default=1,
                    help="1: an upside-down goal gripper (its z pointing down) is turned over about its approach axis"
                         " (video only, never trained); 0: as drawn.")
    ap.add_argument("--elbows_out", type=float, default=0.08,
                    help="m: the arm IK prefers, and pushes toward, each elbow at least this far outward of its"
                         " shoulder-wrist line (video only, never trained); 0: training's solve.")
    ap.add_argument("--min_elbow", type=float, default=0.03,
                    help="m: with --upright or --elbows_out, a goal is redrawn until both elbows are at least this far"
                         " out and its joint solution reaches it.")
    ap.add_argument("--out")
    ap.add_argument("--save_program", action="store_true", help="Save the program and its goals for the Isaac video.")
    COL.add_argument(ap)
    a = ap.parse_args()
    if not (a.legs or a.arms):
        ap.error("--legs and/or --arms")
    if a.save_program and (not (a.legs and a.arms) or a.elbows_out > 0.0):
        ap.error("--save_program needs --legs, --arms and --elbows_out 0")

    import cv2
    import imageio
    import mujoco
    import torch

    from evals.mujoco import runner as R
    from evals.mujoco.common import SOLE_Z
    from evals.mujoco.policy import combined_settings
    from evals.mujoco.sim import qmul, qrot

    legs_export, legs_ckpt = resolve(a.legs) if a.legs else (None, None)
    arms_export, arms_ckpt = resolve(a.arms) if a.arms else (None, None)
    settings = combined_settings(legs_export, arms_export)
    legs, arms = legs_export is not None, arms_export is not None
    sim = R.make_sim(settings, legs_export, arms_export, a.plant, pinned=not legs, hold_zero=legs and not arms,
                     share=a.reward_share)
    model, d = sim.m, sim.d
    model.vis.global_.offwidth, model.vis.global_.offheight = TILE_W, TILE_H
    rng = np.random.default_rng(a.seed)
    natural = arms and (bool(a.upright) or a.elbows_out > 0.0)
    sim.elbows_out = a.elbows_out if arms else 0.0
    sim.reset(rng)
    R.reset_actors(sim)
    segs = program.segments(legs, R.command_edges(settings))
    pool, goal_rng = (R.GoalPool(settings), np.random.default_rng(a.seed + 1)) if arms else (None, None)
    special = {}  # policy step -> "low" | "high": the goals right after the release and the squat goal
    if legs and arms:
        need = min(abs(a.squat_offset) or pool.max_drop, pool.max_drop)
        i = next(n for n, s in enumerate(segs) if s.kind == "stand")
        t, reach = segs[i].start, []
        for n, kind in enumerate(REACH_GOALS):
            reach.append(program.Segment(f"{kind} goal, standing still", "reach", t, program.GOAL_EVERY_S))
            special[int(round(t / sim.policy_dt))] = kind
            t += program.GOAL_EVERY_S
        segs = segs[:i] + reach + [program.Segment(s.name, s.kind, s.start + t - segs[i].start, s.seconds, s.cmd)
                                   for s in segs[i:]]
        if a.squat_offset != 0:
            start = program.duration(segs)
            segs.append(program.Segment(f"squat goal: {-need:+.2f} m, standing still", "squat", start, SQUAT_S))
            special[int(round(start / sim.policy_dt))] = "low"
        # the high goals are drawn at level 1: the top of its rows
        z_top = max(float(p[z <= pool.z_high + 1e-6, 2].max()) for p, z in zip(pool.poses, pool._z_vals))
        z_high = z_top - HIGH_SHARE * (z_top - pool.z_low)
        where = {"low": (pool.levels, [pool.lowest_drops(arm) >= need - 1e-6 for arm in range(2)]),
                 "high": (1, [p[:, 2] >= z_high for p in pool.poses])}
    goal_at = set(int(round(t / sim.policy_dt)) for t in program.goal_times(segs, legs)) if arms else set()
    goals, trace = [], {k: [] for k in ("t", "cmd", "share", "pelvis", "wrist_mm", "falls")}  # --save_program
    goal_note = ""  # the last goal's natural-goal note, for the overlay

    def turned_upright(poses: np.ndarray) -> tuple[np.ndarray, int]:
        """poses (2, 7) with each upside-down wrist (z . up < 0) turned 180 deg about its approach axis (x) through its
        pinch point (ArmKinematics.grasp_offset); and how many were."""
        poses, n = poses.copy(), 0
        for arm in range(2):
            quat = poses[arm, 3:]
            if 1.0 - 2.0 * (quat[1] ** 2 + quat[2] ** 2) < 0.0:
                off = sim._kin.grasp_offset[arm].numpy()
                pinch = poses[arm, :3] + qrot(quat, off)
                turned = qmul(quat, np.array([0.0, 1.0, 0.0, 0.0]))
                poses[arm] = np.r_[pinch - qrot(turned, off), turned]
                n += 1
        return poses, n

    def set_goal(level: int = 1, rows=None):
        """An arm goal from the pool (level, rows: as pool.draw), natural (module doc) unless both biases are off."""
        nonlocal goal_note
        step = k
        for tries in range(1, GOAL_TRIES + 1):
            poses, q = pool.draw(goal_rng, level, rows)
            turned = 0
            if a.upright:
                poses, turned = turned_upright(poses)
            sim.set_arm_goal(poses, q, drop=pool.drop)
            if not natural or a.elbows_out <= 0.0 and sim.seed_error <= REACH_TOL:
                break
            # the branch chosen for the goal as reached (the pelvis lowered by its drop): within reach, elbows out
            if a.elbows_out > 0.0 and sim.branch_error <= REACH_TOL and sim.branch_elbows.min() >= a.min_elbow:
                break
        goals.append({"step": step, "poses": np.asarray(poses, float).tolist(),
                      "start_q": np.asarray(q, float).reshape(-1).tolist(), "drop": float(pool.drop)})
        if natural:
            out = sim.branch_elbows if a.elbows_out > 0.0 else sim.elbow_offsets(sim.seed_q)
            goal_note = (f"natural goal (video only): draw {tries}, {turned} gripper(s) turned upright,"
                         f" elbows out L {100 * out[0]:.0f} R {100 * out[1]:.0f} cm")
            print(f"[evals] {goal_note}", flush=True)
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    weight = float(model.body_mass.sum() * -model.opt.gravity[2])

    def hook_point():
        return d.xpos[torso] + d.xmat[torso].reshape(3, 3) @ HOOK

    anchor0 = None
    if legs:  # hung: the default pose, the feet HANG_LIFT off the ground, the hook's anchor where it is
        d.qpos[sim.qadr], d.qvel[:] = sim.default, 0.0
        d.qpos[3:7], d.qpos[0:3] = (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.2)
        mujoco.mj_forward(model, d)
        sole = min(d.xpos[f][2] for f in sim.feet) + SOLE_Z
        d.qpos[2] += program.HANG_LIFT - sole
        mujoco.mj_forward(model, d)
        sim.start_episode()
        anchor0 = hook_point().copy()

    def rope(t):
        """Training's rope force for this step; returns (share carried, anchor) or (0, None)."""
        d.qfrc_applied[:] = 0.0
        share = program.rope_share(t) if legs else 0.0
        if share <= 0.0:
            return 0.0, None
        anchor = anchor0.copy()
        anchor[2] -= program.anchor_drop(t)
        pos = hook_point()
        v6 = np.zeros(6)
        mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, torso, v6, 0)
        vel = v6[3:6] + np.cross(v6[0:3], pos - d.xpos[torso])
        f = np.zeros(3)
        f[2] = max(share * (weight + ROPE_KZ * (anchor[2] - pos[2]) - ROPE_CZ * vel[2]), 0.0)
        f[:2] = share * (ROPE_KXY * (anchor[:2] - pos[:2]) - ROPE_CXY * vel[:2])
        mujoco.mj_applyFT(model, d, f, np.zeros(3), pos, torso, d.qfrc_applied)
        return f[2] / weight, anchor

    def connector(scn, kind, width, p0, p1, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
        mujoco.mjv_connector(g, kind, width, np.asarray(p0, float), np.asarray(p1, float))
        scn.ngeom += 1

    def arrow(scn, origin, v, rgba):
        dv = np.r_[v[:2], 0.0] * M_PER_MPS
        if np.linalg.norm(dv) >= 0.02:
            connector(scn, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, origin, origin + dv, rgba)

    def arc(scn, center, yaw, wz, radius, rgba):
        sweep = wz * RAD_PER_RADPS
        if abs(sweep) < 0.05:
            return
        n = max(int(abs(sweep) / 0.1), 2)
        pts = [center + radius * np.array([math.cos(yaw + sweep * i / n), math.sin(yaw + sweep * i / n), 0.0])
               for i in range(n + 1)]
        for p0, p1 in zip(pts[:-2], pts[1:-1]):
            connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, p0, p1, rgba)
        connector(scn, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, pts[-2], pts[-1], rgba)

    def frame_geom(scn, pose, length, width, alpha=1.0):
        for axis, rgba in enumerate(AXIS_RGBA):
            tip = pose[:3] + qrot(pose[3:], np.eye(3)[axis]) * length
            connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, width, pose[:3], tip, rgba * [1, 1, 1, alpha])

    def text(img, lines, color=(255, 255, 255), bottom=False):
        for i, line in enumerate(lines):
            y = (TILE_H - 16 - 24 * (len(lines) - 1 - i)) if bottom else 26 + 24 * i
            cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)

    renderer = mujoco.Renderer(model, TILE_H, TILE_W)
    cams = []
    for az, el in ((135.0, -15.0), (90.0, -8.0)):
        c = mujoco.MjvCamera()
        c.type, c.trackbodyid, c.distance, c.azimuth, c.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, sim.pelvis, 3.2, az, el
        cams.append(c)
    owner = legs_ckpt or arms_ckpt
    if a.out:
        out = Path(a.out)
    elif owner is not None:
        tag = (f"video_{runs.step_of(owner)}" + (f"_with_{runs.short(runs.run_dir_of(arms_ckpt))}_{runs.step_of(arms_ckpt)}"
                                                if legs_ckpt and arms_ckpt else "")
               + ("" if a.plant == "isaac" else f"_{a.plant}") + conditions.reward_share_suffix(a.reward_share)
               + ("_natural" if natural else "") + conditions.colliders_suffix(COL.selected()))
        out = outputs.eval_dir(runs.name(runs.run_dir_of(owner)), "mujoco", "legs" if legs else "arms") / f"{tag}.mp4"
    else:
        ap.error("--out is needed for an export without its run")
    out.parent.mkdir(parents=True, exist_ok=True)
    dt = sim.policy_dt
    writer = imageio.get_writer(str(out), fps=round(1 / (dt * a.every)), codec="libx264", quality=8, macro_block_size=1)
    torch.set_num_threads(4)
    obs = sim.observations()
    steps, falls, down, goal_n = int(round(program.duration(segs) / dt)), 0, 0, 0
    mode = ("legs " + ("+ arms policies" if arms else "policy, arms held at 0 rad") if legs
            else "arms policy, pelvis pinned")
    for k in range(steps):
        t = k * dt
        seg = program.at(segs, t)
        sim.vel_cmd = np.array(seg.cmd)
        if k in goal_at:
            set_goal()
            goal_n += 1
            obs = sim.observations()
        if k in special:
            # a low goal (the curriculum's last level, rows needing at least the drop) or a high one (the first
            # level, both wrists high), riding on the stance frame as every goal
            level, rows = where[special[k]]
            set_goal(level, rows)
            tw = sim.targets_w()
            print(f"[evals] t {t:5.1f} s {special[k]} goal: stance frame, height offset"
                  f" {sim.z_offset:+.2f} m, goal heights L {tw[0, 2]:.2f} R {tw[1, 2]:.2f} m")
            goal_n += 1
            obs = sim.observations()
        carried, anchor = rope(t)
        obs = sim.step(obs)
        if legs and carried <= 0.0 and R.fell(sim):
            down += 1
            if down > int(1.0 / dt):  # a second on the ground, then back up (on its feet; the program goes on)
                falls, down = falls + 1, 0
                sim.reset(rng)
                R.reset_actors(sim)
                obs = sim.observations()
        for key, v in (("t", t), ("cmd", seg.cmd), ("share", program.rope_share(t) if legs else 0.0), ("falls", falls),
                       ("pelvis", np.concatenate(sim.root())),
                       ("wrist_mm", 1000 * np.asarray(R.wrist_errors(sim)[0]) if arms and sim.arm_mode else [np.nan] * 2)):
            trace[key].append(v)
        if k % a.every:
            continue
        pos, q = sim.root()
        vw = d.qvel[0:3]
        fwd = qrot(q, np.array([1.0, 0.0, 0.0]))
        yaw = math.atan2(fwd[1], fwd[0])
        meas = R.yaw_frame_velocity(sim)
        c, s = math.cos(yaw), math.sin(yaw)
        tiles = []
        for i, cam in enumerate(cams):
            renderer.update_scene(d, cam)
            scn = renderer.scene
            ground = np.array([pos[0], pos[1], ARROW_Z])
            if legs:
                arrow(scn, ground, np.array([c * seg.cmd[0] - s * seg.cmd[1], s * seg.cmd[0] + c * seg.cmd[1]]), CMD_RGBA)
                arrow(scn, ground, vw, ACT_RGBA)
                arc(scn, ground, yaw, seg.cmd[2], 0.55, CMD_RGBA)
                arc(scn, ground, yaw, meas[2], 0.70, ACT_RGBA)
            if arms and sim.arm_mode:
                for b, w in zip(sim.believed, sim.wrists):
                    frame_geom(scn, np.r_[pos + qrot(q, b[:3]), qmul(q, b[3:])], 0.15, 0.012)
                    frame_geom(scn, np.r_[d.xpos[w], d.xquat[w]], 0.09, 0.005, alpha=0.7)
            if anchor is not None:
                hook = hook_point()
                connector(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, 0.012, hook, [anchor[0], anchor[1], ROPE_TOP], ROPE_RGBA)
                connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.03, hook - [0, 0, 0.01], hook + [0, 0, 0.01], HOOK_RGBA)
            img = renderer.render().copy()
            if i == 0:
                lines = [f"MuJoCo ({a.plant} plant), {mode}   t = {t:5.1f} s   {seg.name}"]
                if legs:
                    lines += [f"cmd  vx {seg.cmd[0]:+.2f}  vy {seg.cmd[1]:+.2f}  wz {seg.cmd[2]:+.2f}",
                              f"meas vx {meas[0]:+.2f}  vy {meas[1]:+.2f}  wz {meas[2]:+.2f}   falls {falls}"]
                    if carried > 0:
                        lines.append(f"hoist carries {carried:.0%} of the weight")
                if arms and sim.arm_mode:
                    err, rot = R.wrist_errors(sim)
                    lines.append(f"arm goal {goal_n}: wrist error L {1000 * err[0]:5.1f} mm {math.degrees(rot[0]):4.1f} deg,"
                                 f"  R {1000 * err[1]:5.1f} mm {math.degrees(rot[1]):4.1f} deg")
                    lines.append("riding on the stance frame"
                                 + (f", NEEDS THE LEGS (pelvis drop {-sim.z_offset:.2f} m)" if sim.z_offset < -1e-6
                                    else "") + f"   pelvis height {pos[2]:.2f} m")
                    if goal_note:
                        lines.append(goal_note)
                text(img, lines)
                legend = (["green: commanded, orange: actual (arrow velocity, arc turn rate)"] if legs else []) + \
                         (["arm goal: thick RGB frame; wrist: thin (x red, y green, z blue)"] if arms else [])
                text(img, legend, (230, 230, 230), bottom=True)
            else:
                text(img, ["side view"])
            tiles.append(img)
        writer.append_data(np.concatenate(tiles, axis=1))
    writer.close()
    if a.save_program:
        program.save(out.with_suffix(".program.json"), segs, goals, dt, sim.reward_share)
        np.savez(out.with_suffix(".trace.npz"), **{key: np.array(v) for key, v in trace.items()})
    print(f"[evals] wrote {out}: {program.duration(segs):.0f} s, falls {falls}")
    if shutil.which("ffmpeg"):
        small = out.with_name(out.stem + "_small.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf", "scale=960:-2", "-crf", "28",
                        str(small)], check=False)
        print(f"[evals] wrote {small}")


if __name__ == "__main__":
    main()
