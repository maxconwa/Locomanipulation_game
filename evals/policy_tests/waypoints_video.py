"""Film a waypoint policy walking to a list of targets in MuJoCo, and print how far it misses each one.

    python -m evals.policy_tests.waypoints_video --export <policy export> --out walk.mp4

The robot, the odometry's errors and the law are those of the waypoint test's first row (waypoints.npz). A move is over
once the robot has stood at its target for STAND_S, or after LONGEST_S. Left picture: from the side. Right: from above, with
only the feet drawn, the target in green (5 cm radius) and the pelvis in orange. Needs ffmpeg.
"""
import argparse
import json
import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from evals.mujoco import colliders, runner  # noqa: E402
from evals.mujoco.policy import actor, combined_settings  # noqa: E402
from evals.policy_tests import waypoints as WP, waypoints_mujoco as M  # noqa: E402
from evals.policy_tests.mujoco import FALL_HEIGHT, FALL_TILT, CaseSim  # noqa: E402

# (m forward, m left, rad left to turn) seen from where the robot stands, and the words shown for it
MOVES = [((0.30, 0.0, 0.0), "30 cm forward"), ((0.0, 0.20, 0.0), "20 cm to the left"),
         ((0.0, 0.0, math.pi / 4), "turn 45 deg left"), ((-0.25, 0.0, 0.0), "25 cm back"),
         ((0.30, -0.20, -math.pi / 4), "30 cm forward, 20 right, turn 45 deg right"),
         ((1.20, 0.0, 0.0), "1.2 m forward"), ((0.0, -0.10, 0.0), "10 cm to the right")]
START_S, STAND_S, LONGEST_S = 2.0, 2.0, 14.0
STANDING = 0.05                        # m/s, the pelvis's speed under which the robot counts as standing
LEFT, RIGHT, HEIGHT = 960, 640, 720    # px
GREEN, ORANGE, WHITE = (120, 255, 140), (255, 170, 80), (255, 255, 255)


def _marker(scene, x, y, yaw, radius, length, z, rgba):
    """Draw a disc on the floor with an arrow that shows a heading."""
    c, s = math.cos(yaw), math.sin(yaw)
    turn, rgba = np.array([c, -s, 0, s, c, 0, 0, 0, 1.0]), np.array(rgba, np.float32)
    for kind, size, at in ((mujoco.mjtGeom.mjGEOM_CYLINDER, (radius, 0.002, 0), (x, y, z)),
                           (mujoco.mjtGeom.mjGEOM_BOX, (length / 2, 0.008, 0.002), (x + c * length / 2, y + s * length / 2, z))):
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], kind, np.array(size, float), np.array(at, float), turn, rgba)
        scene.ngeom += 1


def _write(img, lines):
    """Write (text, colour) lines with a dark edge into the picture's corner."""
    for i, (line, colour) in enumerate(lines):
        for ink, width in (((0, 0, 0), 5), (colour, 2)):
            cv2.putText(img, line, (16, 36 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ink, width, cv2.LINE_AA)


class Film:
    """Two cameras side by side, written to a video at 50 pictures a second."""

    def __init__(self, sim, path: Path):
        self.m, self.d = sim.m, sim.d
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = LEFT, HEIGHT
        self.m.vis.headlight.ambient[:], self.m.vis.headlight.diffuse[:] = 0.45, 0.6
        self.side, self.top = mujoco.Renderer(self.m, HEIGHT, LEFT), mujoco.Renderer(self.m, HEIGHT, RIGHT)
        self.side_cam, self.top_cam = mujoco.MjvCamera(), mujoco.MjvCamera()
        self.side_cam.distance, self.side_cam.azimuth, self.side_cam.elevation = 3.4, 140, -18
        self.top_cam.distance, self.top_cam.azimuth, self.top_cam.elevation = 1.35, 0, -89.9
        self.feet = {mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{x}_ankle_roll_link") for x in ("left", "right")}
        self.look = np.array([*sim.root()[0][:2], 0.75])
        self.out = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{LEFT + RIGHT}x{HEIGHT}",
             "-r", "50", "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def _hide_body(self, scene):
        """Leave only the feet and the floor: from above, the body would hide the target."""
        for g in scene.geoms[:scene.ngeom]:
            geom = g.objtype == mujoco.mjtObj.mjOBJ_GEOM
            if geom and self.m.geom_bodyid[g.objid] > 0:
                g.rgba[3] = 0.75 if self.m.geom_bodyid[g.objid] in self.feet else 0.0
            elif not geom:
                g.rgba[3] = 0.0
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

    def add(self, x, y, yaw, target, words):
        """Add one picture: the pelvis at x, y (m), yaw (rad), the target (x, y, yaw) or None, the lines on the left."""
        self.look += 0.03 * (np.array([x, y, 0.75]) - self.look)
        self.side_cam.lookat[:], self.top_cam.lookat[:] = self.look, [*self.look[:2], 0]
        for view, cam in ((self.side, self.side_cam), (self.top, self.top_cam)):
            view.update_scene(self.d, cam)
            if view is self.top:
                self._hide_body(view.scene)
            if target is not None:
                _marker(view.scene, *target, 0.05, 0.35, 0.004, (0.1, 0.85, 0.2, 1))
            _marker(view.scene, x, y, yaw, 0.02, 0.30, 0.009, (1, 0.5, 0.05, 1))
        left, right = self.side.render().copy(), self.top.render().copy()
        _write(left, words)
        _write(right, [("from above, only the feet shown", WHITE), ("green: target, 5 cm radius", GREEN),
                       ("orange: middle of the robot", ORANGE)])
        self.out.stdin.write(np.concatenate([left, right], 1).tobytes())

    def close(self):
        """Finish the file."""
        self.out.stdin.close()
        self.out.wait()


def main():
    """Walk the moves, film them, print each miss and a summary."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", type=Path, required=True)
    WP.add_arguments(p)
    colliders.add_argument(p)
    a = p.parse_args()
    M.begin(a)
    cases, shared = M.CASES, ("trip_low", "trip_high", "trip_dq", "trip_tau", "joints", "payload_offset")
    row = int(np.flatnonzero((cases["set"] == 0) & (cases["group"] == 0))[0])
    c = {**{k: v[row] for k, v in WP.rows_of(cases).items()}, **{k: cases[k] for k in shared}}
    sim = CaseSim({"legs": actor(a.export, "legs")}, combined_settings(a.export, a.export), c)
    walks = WP.Walks(cases, [row])
    walk = sim.walk = walks.walk
    sim.start(np.random.default_rng([int(cases["seed"]), int(c["twin"])]))
    runner.reset_actors(sim)
    state = lambda: WP.pelvis_row(*sim.root())      # noqa: E731  x, y, height, yaw, tilt
    pose = lambda: state()[None, [0, 1, 3]]         # noqa: E731
    walks.begin(pose())
    sim.observations()
    sim.set_arm_goal(c["goal_pose"], c["goal_q"], drop=float(c["goal_drop"]))
    obs, film, dt = sim.observations(), Film(sim, a.out), WP.K.DT
    move, step, since, still, target, results, fell = -1, 0, 0.0, 0.0, None, [], False
    while True:
        here = pose()[0]
        if step * dt >= START_S if move < 0 else (still >= STAND_S or since > LONGEST_S):
            if move >= 0:
                turn = abs(math.degrees(math.remainder(here[2] - target[2], 2 * math.pi)))
                results.append({"move": MOVES[move][1], "miss_cm": round(100 * math.dist(here[:2], target[:2]), 1),
                                "heading_deg": round(turn, 1), "seconds": round(since, 1), "stood": still >= STAND_S})
                print(results[-1], flush=True)
            move, since, still = move + 1, 0.0, 0.0
            if move == len(MOVES):
                break
            way = np.array(MOVES[move][0])
            walk.give(pose(), way[None, None, :2], way[2:3], np.ones(1, int), np.asarray(c["limits"], float)[None])
            target = walk.asked[0].copy()
        obs = sim.step(obs)
        x, y, height, yaw, tilt = state()[:5]
        step, since = step + 1, since + dt
        stands = move >= 0 and bool(walk.arrived[0]) and float(np.hypot(*sim.d.qvel[:2])) < STANDING
        still = still + dt if stands else 0.0
        if height < FALL_HEIGHT or tilt > FALL_TILT:
            fell = True
            break
        if step % 2:
            continue
        words = [("standing, no target yet", WHITE)]
        if target is not None:
            miss = 100 * math.dist((x, y), target[:2])
            words = [(f"{move + 1}/{len(MOVES)}: {MOVES[move][1]}", WHITE),
                     (f"distance to target {miss:4.1f} cm", GREEN if miss <= 5 else WHITE), ("standing" if stands else "walking", WHITE)]
        film.add(x, y, yaw, target, words)
    film.close()
    print(json.dumps({"seconds": round(step * dt, 1), "fell": fell, "mujoco": mujoco.__version__, "results": results}))


if __name__ == "__main__":
    main()
