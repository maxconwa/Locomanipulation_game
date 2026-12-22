"""A MuJoCo video of a policy pair on GOLEM's real skill goals: one recorded skill run (skill_goals.npz, e.g.
left_only-1) replayed goal by goal as get_skill_replay replays it (send_goal: each pelvis-frame goal kept in the
stance frame from its send, an arm not in a goal keeping its command, lmg_deploy's seeding), free-standing, the legs
policy holding the robot up under a zero velocity command.

    python -m evals.mujoco.arms.get_skill_video --arms <ckpt or export> [--legs <ckpt or export>] --out <mp4>
        [--goals skill_goals.npz] [--run left_only-1] [--timing reactive|holds] [--drive on|off] [--plant robocasa]
        [--label "C: legs 163.2k + arms 105.6k"] [--every 1] [--all_goals]

--legs defaults to --arms (the same checkpoint's legs). --timing reactive (default): the next goal once the goal is
reached (lmg_deploy's GoalJudge: every targeted grasp frame within 15 mm / 0.1 rad for 0.5 s) or at its recorded
timeout, as the skills wait; holds: each goal its recorded hold. --drive on (default): the robot's hip-roll drive
(evals/mujoco/drive.py; GOLEM's sim's default). The goals as training's solve takes them (no video-only natural-goal
biases). A fall ends the video 1.5 s later.

Two tiles: a third-person view of the whole humanoid (tracking the pelvis) and a close view of the hands from the front
left. In both: each targeted arm's goal grasp frame (thick RGB axes, x red, y green, z blue) inside a 15 mm sphere
(GoalJudge's tolerance; green while that hand is inside it, red otherwise), and the hand's grasp frame (thin axes).
The overlay: the goal (index, phase, the skill's tag), each targeted hand's grasp-frame error, GoalJudge's verdict, the
goals reached so far. Writes <out> and <out>_small.mp4 (960 px, if ffmpeg is there). Needs mujoco with an offscreen
GL (MUJOCO_GL=egl is set if unset), imageio[ffmpeg], opencv.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root

import numpy as np  # noqa: E402

from evals.common import outputs  # noqa: E402
from evals.mujoco import colliders as COL  # noqa: E402

GOALS = outputs.SKILL_GOALS  # GOLEM's skill_goals.npz (evals/common/outputs.py)
TILE_W, TILE_H = 960, 540
AXIS_RGBA = [np.array(c, np.float32) for c in ([0.95, 0.1, 0.1, 1.0], [0.1, 0.85, 0.1, 1.0], [0.15, 0.3, 1.0, 1.0])]
IN_RGBA, OUT_RGBA = np.array([0.1, 0.9, 0.2, 0.25], np.float32), np.array([0.95, 0.15, 0.1, 0.25], np.float32)
TOL_M, TOL_RAD, JUDGE_S = 0.015, 0.1, 0.5  # lmg_deploy's GoalJudge (GRASP_DEFAULTS)
AFTER_FALL_S = 1.5
FFMPEG_THREADS = 2  # the encoders' threads (a video beside training: few cores)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", required=True, help="The arms policy: a checkpoint or an export folder.")
    ap.add_argument("--legs", help="The legs policy (default: --arms's).")
    ap.add_argument("--goals", default=GOALS)
    ap.add_argument("--run", default="left_only-1", help="The skill run replayed (skill_goals.npz's run column).")
    ap.add_argument("--controller", default="upper_ik")
    ap.add_argument("--timing", default="reactive", choices=["reactive", "holds"])
    ap.add_argument("--drive", default="on", choices=["on", "off"])
    ap.add_argument("--plant", default="robocasa", choices=["robocasa", "isaac"])
    ap.add_argument("--all_goals", action="store_true", help="The goals the skills did not reach too.")
    ap.add_argument("--label", default="", help="A line naming the candidate in the overlay.")
    ap.add_argument("--every", type=int, default=1, help="Render every n-th policy step.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_goals", type=int, default=0, help="Only the first N goals (0: all).")
    ap.add_argument("--out", required=True)
    COL.add_argument(ap)
    a = ap.parse_args()
    outputs.need(a.goals, "GOLEM's skill goals (--goals)")

    import cv2
    import imageio
    import mujoco
    import torch

    from evals.mujoco import runner as R
    from evals.mujoco.arms.get_skill_replay import send_goal, skill_goals
    from evals.mujoco.get_video import resolve
    from evals.mujoco.policy import combined_settings
    from evals.mujoco.sim import qconj, qmul, qrot

    arms_export, _ = resolve(a.arms)
    legs_export, _ = resolve(a.legs) if a.legs else (arms_export, None)
    settings = combined_settings(legs_export, arms_export)
    sim = R.make_sim(settings, legs_export, arms_export, a.plant, drive=a.drive)
    model, d = sim.m, sim.d
    model.vis.global_.offwidth, model.vis.global_.offheight = TILE_W, TILE_H
    offsets = sim._kin.grasp_offset.numpy().astype(float)
    goals = skill_goals(a.goals, a.run, a.controller, offsets, a.all_goals)
    goals = goals[:a.max_goals] if a.max_goals else goals
    pool = R.GoalPool(settings)
    rot_weight = float(settings["arm_ik"]["solve"]["rot_weight"])
    rng = np.random.default_rng(a.seed)
    sim.reset(rng)
    R.reset_actors(sim)
    torch.set_num_threads(1)
    dt = sim.policy_dt
    need = int(round(JUDGE_S / dt))

    def pinch(poses_w):
        return np.stack([poses_w[i, :3] + qrot(poses_w[i, 3:], offsets[i]) for i in range(2)])

    def connector(scn, kind, width, p0, p1, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, kind, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
        mujoco.mjv_connector(g, kind, width, np.asarray(p0, float), np.asarray(p1, float))
        scn.ngeom += 1

    def sphere(scn, p, r, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, 0.0, 0.0]),
                            np.asarray(p, float), np.eye(3).ravel(), rgba)
        scn.ngeom += 1

    def frame(scn, p, quat, length, width):
        for axis, rgba in enumerate(AXIS_RGBA):
            connector(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, width, p, p + qrot(quat, np.eye(3)[axis]) * length, rgba)

    def text(img, lines, color=(255, 255, 255), bottom=False, scale=0.55):
        for i, line in enumerate(lines):
            y = (TILE_H - 14 - 22 * (len(lines) - 1 - i)) if bottom else 24 + 22 * i
            cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    renderer = mujoco.Renderer(model, TILE_H, TILE_W)
    third = mujoco.MjvCamera()  # the whole humanoid, tracking the pelvis
    third.type, third.trackbodyid, third.distance, third.azimuth, third.elevation = (
        mujoco.mjtCamera.mjCAMERA_TRACKING, sim.pelvis, 3.0, 135.0, -15.0)
    close = mujoco.MjvCamera()  # the hands, from the front left
    close.type = mujoco.mjtCamera.mjCAMERA_FREE
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out), fps=round(1 / (dt * a.every)), codec="libx264", quality=8, macro_block_size=1,
                                ffmpeg_params=["-threads", str(FFMPEG_THREADS)])
    obs = sim.observations()
    last_poses, reached_n, fell_t, k = None, 0, None, 0
    print(f"[skill-video] {a.run}: {len(goals)} goals, {a.timing}, drive {a.drive}, plant {a.plant} -> {out}", flush=True)
    for gi, goal in enumerate(goals):
        goal, solve, last_poses = send_goal(sim, goal, pool, rot_weight, last_poses)
        obs = sim.observations()
        scored = list(goal["arms"])
        steps = int(round((goal["timeout_s"] if a.timing == "reactive" else goal["hold_s"]) / dt))
        inside_run, verdict = 0, None
        for s in range(max(steps, 1)):
            obs = sim.step(obs)
            k += 1
            tw = sim.targets_w()
            cur = np.stack([np.r_[d.xpos[w], d.xquat[w]] for w in sim.wrists])
            pt, pc = pinch(tw), pinch(cur)
            err = np.linalg.norm(pt - pc, axis=1)
            rot = np.array([2 * math.acos(min(1.0, abs(qmul(tw[i, 3:], qconj(cur[i, 3:]))[0]))) for i in range(2)])
            inside = [(err[i] < TOL_M and rot[i] < TOL_RAD) for i in range(2)]
            inside_run = inside_run + 1 if all(inside[i] for i in scored) else 0
            if verdict is None and inside_run >= need:
                verdict = (s + 1) * dt
                reached_n += 1
            if fell_t is None and R.fell(sim):
                fell_t = k * dt
            if k % a.every == 0:
                pos, q = sim.root()
                fwd = qrot(q, np.array([1.0, 0.0, 0.0]))
                yaw = math.atan2(fwd[1], fwd[0])
                c, sn = math.cos(yaw), math.sin(yaw)
                close.lookat[:] = pos + np.array([c * 0.35 - sn * 0.1, sn * 0.35 + c * 0.1, 0.05])
                close.distance, close.azimuth, close.elevation = 1.35, math.degrees(yaw) + 205.0, -28.0
                tiles = []
                for ti, cam in enumerate((third, close)):
                    renderer.update_scene(d, cam)
                    scn = renderer.scene
                    for i in scored:
                        sphere(scn, pt[i], TOL_M, IN_RGBA if inside[i] else OUT_RGBA)
                        frame(scn, pt[i], tw[i, 3:], 0.12 if ti == 0 else 0.08, 0.010 if ti == 0 else 0.006)
                        frame(scn, pc[i], cur[i, 3:], 0.07 if ti == 0 else 0.05, 0.004 if ti == 0 else 0.003)
                    img = renderer.render().copy()
                    if ti == 0:
                        hands = "  ".join(f"{'LR'[i]} {1000 * err[i]:5.1f} mm {math.degrees(rot[i]):4.1f} deg" for i in scored)
                        status = (f"REACHED at {verdict:.2f} s" if verdict is not None else
                                  f"in tolerance {inside_run * dt:.2f} / {JUDGE_S:g} s" if inside_run else "moving")
                        lines = ([a.label] if a.label else []) + [
                            f"MuJoCo {a.plant}, hip-roll drive {a.drive}, {a.timing}   t {k * dt:6.1f} s"
                            + (f"   FELL at {fell_t:.1f} s" if fell_t is not None else ""),
                            f"{a.run} goal {gi + 1}/{len(goals)}: {goal['phase']}   reached so far {reached_n}/{gi + 1 if verdict is not None else gi}",
                            *textwrap.wrap(goal["tag"], 95)[:2],
                            f"grasp-frame error  {hands}   {status}"]
                        text(img, lines)
                        text(img, ["goal: thick axes in a 15 mm sphere (green: hand inside, red: outside); hand: thin axes"],
                             (230, 230, 230), bottom=True, scale=0.5)
                    else:
                        text(img, ["the hands, front left"])
                    tiles.append(img)
                writer.append_data(np.concatenate(tiles, axis=1))
            if fell_t is not None and k * dt > fell_t + AFTER_FALL_S:
                break
            if a.timing == "reactive" and verdict is not None:
                break
        if fell_t is not None:
            break
    writer.close()
    print(f"[skill-video] wrote {out}: {k * dt:.0f} s, goals reached {reached_n}/{len(goals)}"
          + (f", fell at {fell_t:.1f} s" if fell_t is not None else ", no fall"), flush=True)
    if shutil.which("ffmpeg"):
        small = out.with_name(out.stem + "_small.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", str(FFMPEG_THREADS), "-i", str(out), "-vf",
                        "scale=960:-2", "-crf", "28", "-threads", str(FFMPEG_THREADS), str(small)], check=False)
        print(f"[skill-video] wrote {small}", flush=True)


if __name__ == "__main__":
    main()
