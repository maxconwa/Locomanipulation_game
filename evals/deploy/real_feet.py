"""Do the real H1-2's feet slide while it stands? The feet from forward kinematics of /lowstate's joint angles (CL_Assets
h1_2_magpie.xml), over standing windows of a bag converted to npz.

Two quantities, kept apart:
  feet-relative  the left foot's net xy shift in the right foot's frame, from FK alone (no odometry): a slide of one
                 foot against the other; blind to both feet sliding together. The robot, 2026-11-24 coop150k standing
                 under zero command: 0.2-2.7 mm over 8-35 s (the eval sim's default contact: 30-100 mm a minute).
  odometry       with /Odometry (FAST-LIO, the livox IMU frame) in the npz: each foot in the world (odometry pose times
                 its FK pose in the livox IMU frame) and the odometry's own net shift over the window. Those carry the
                 odometry's drift and the pelvis's sway (GolemSysID: 12-14 mm a minute over quiet half-minute stands), so
                 they cannot resolve a whole-stance slide at the cm level.

Input, either npz:
  golem_sys_id analysis/extract.py   ls_t (ns), ls_q (27 body slots); with "/Odometry" in its topics:
                                     Odometry__t (ns), Odometry__p (x y z qx qy qz qw)
  the coop150k analysis extract.py   ls_t (s), ls_q, od_t, od_p (x y z), od_q (qx qy qz qw)
Windows: --window START END (s from the bag's first /lowstate; repeatable), else found: stretches of at least --min_s
where the legs' mean |dq| stays under --still (rad/s) on a 1 s average. Found windows include stretches with the robot
not engaged (hanging before the engage, after the exit): check them against the bag's log, or give --window.

    python -m evals.deploy.real_feet <npz> [<npz> ...] [--window 46 81 ...] [--min_s 8] [--still 0.02] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # the repo root
from evals.mujoco import common as C  # noqa: E402
from evals.mujoco.sim import ALL_NAMES, mjcf_path  # noqa: E402

ARMS = slice(13, 27)
LEGS = slice(0, 12)


class FK:
    """Both feet in the livox IMU frame from the 27 body joint angles."""

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(mjcf_path(C.DEFAULT_ASSETS)))
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ALL_NAMES]
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "livox_imu_site")
        self.feet = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")]

    def __call__(self, q27):
        m, d = self.m, self.d
        d.qpos[:] = m.qpos0
        d.qpos[self.qadr] = q27
        mujoco.mj_kinematics(m, d)
        Rs, ps = d.site_xmat[self.site].reshape(3, 3), d.site_xpos[self.site]
        return [(Rs.T @ (d.xpos[f] - ps), Rs.T @ d.xmat[f].reshape(3, 3)) for f in self.feet]


def quat_mat(q_wxyz) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q_wxyz, float))
    return R.reshape(3, 3)


def load(path: str) -> dict:
    """The bag's /lowstate (t s from its first sample, q (N, 27)) and odometry (t, p (N, 3), q (N, 4) w x y z) or None."""
    d = np.load(path, allow_pickle=True)
    t = d["ls_t"].astype(float)
    scale = 1e-9 if t[0] > 1e12 else 1.0
    t0 = t[0]
    out = {"name": os.path.basename(path), "t": (t - t0) * scale, "q": d["ls_q"][:, :27].astype(float),
           "dq": d["ls_dq"][:, :27].astype(float) if "ls_dq" in d.files else None, "odom": None}
    if "od_t" in d.files and len(d["od_t"]):
        out["odom"] = ((d["od_t"].astype(float) - t0) * scale, d["od_p"][:, :3], d["od_q"][:, [3, 0, 1, 2]])
    elif "Odometry__t" in d.files and "Odometry__p" in d.files and len(d["Odometry__t"]):
        p = d["Odometry__p"]
        out["odom"] = ((d["Odometry__t"].astype(float) - t0) * scale, p[:, :3], p[:, [6, 3, 4, 5]])
    return out


def find_windows(b: dict, min_s: float, still: float) -> list[tuple[float, float]]:
    """Stretches of at least min_s with the legs' mean |dq| under still (1 s moving average)."""
    if b["dq"] is None:
        return []
    t = b["t"]
    rate = 1.0 / max(np.median(np.diff(t)), 1e-4)
    n = max(1, int(round(rate)))
    v = np.convolve(np.abs(b["dq"][:, LEGS]).mean(1), np.ones(n) / n, "same")
    ok = v < still
    wins, start = [], None
    for i, o in enumerate(ok):
        if o and start is None:
            start = i
        if (not o or i == len(ok) - 1) and start is not None:
            if t[i] - t[start] >= min_s:
                wins.append((float(t[start]) + 0.5, float(t[i]) - 0.5))
            start = None
    return wins


def window(b: dict, fk: FK, a: float, e: float, hz: float = 10.0) -> dict:
    t, q = b["t"], b["q"]
    ts = np.arange(a, e, 1.0 / hz)
    idx = np.clip(np.searchsorted(t, ts), 0, len(t) - 1)
    rel, yaw = [], []
    world, lidar = [], []
    for k, i in zip(ts, idx):
        (pl, Rl), (pr, Rr) = fk(q[i])
        rel.append((Rr.T @ (pl - pr))[:2])
        yaw.append([np.arctan2(Rl[1, 0], Rl[0, 0]), np.arctan2(Rr[1, 0], Rr[0, 0])])
        if b["odom"] is not None:
            ot, op, oq = b["odom"]
            j = int(np.clip(np.searchsorted(ot, k), 0, len(ot) - 1))
            Rw, pw = quat_mat(oq[j]), op[j]
            world.append([(pw + Rw @ pl)[:2], (pw + Rw @ pr)[:2]])
            lidar.append(pw[:2])
    rel, yaw = np.array(rel), np.unwrap(np.array(yaw), axis=0)
    dur = e - a
    out = {"bag": b["name"], "start_s": round(a, 2), "end_s": round(e, 2), "seconds": round(dur, 2),
           "feet_relative_net_mm": float(1e3 * np.linalg.norm(rel[-1] - rel[0])),
           "feet_relative_sd_mm": float(1e3 * np.linalg.norm(rel.std(0))),
           "feet_relative_per_min_mm": float(1e3 * np.linalg.norm(rel[-1] - rel[0]) / dur * 60),
           "feet_yaw_change_deg_in_livox_frame": np.degrees(yaw[-1] - yaw[0]).round(3).tolist(),
           "arm_motion_rad_s": (float(np.abs(b["dq"][(t >= a) & (t < e), ARMS]).mean()) if b["dq"] is not None else None)}
    if world:
        w, li = np.array(world), np.array(lidar)
        out.update(odometry_feet_net_mm=[float(1e3 * np.linalg.norm(w[-1, f] - w[0, f])) for f in range(2)],
                   odometry_net_mm=float(1e3 * np.linalg.norm(li[-1] - li[0])),
                   odometry_per_min_mm=float(1e3 * np.linalg.norm(li[-1] - li[0]) / dur * 60))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("npz", nargs="+")
    p.add_argument("--window", nargs=2, type=float, action="append", metavar=("START", "END"),
                   help="A window (s from the bag's first /lowstate); repeatable. Default: found standing stretches.")
    p.add_argument("--min_s", type=float, default=8.0)
    p.add_argument("--still", type=float, default=0.02, help="The legs' mean |dq| (rad/s) under which it stands.")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    fk, rows = FK(), []
    for path in a.npz:
        b = load(path)
        wins = [tuple(w) for w in a.window] if a.window else find_windows(b, a.min_s, a.still)
        if not wins:
            print(f"{b['name']}: no standing window found (--window to give one)")
        for s, e in wins:
            r = window(b, fk, s, e)
            rows.append(r)
            od = ("" if "odometry_net_mm" not in r else
                  f"; odometry (sway + drift): feet net {r['odometry_feet_net_mm'][0]:.1f} / {r['odometry_feet_net_mm'][1]:.1f} mm,"
                  f" itself {r['odometry_net_mm']:.1f} mm ({r['odometry_per_min_mm']:.1f} mm/min)")
            arm = "" if r["arm_motion_rad_s"] is None else f", arms |dq| {r['arm_motion_rad_s']:.3f} rad/s"
            print(f"{b['name']} {s:.1f}-{e:.1f} s ({r['seconds']:.0f} s{arm}): feet-relative net {r['feet_relative_net_mm']:.1f} mm"
                  f" (sd {r['feet_relative_sd_mm']:.1f}, {r['feet_relative_per_min_mm']:.1f} mm/min){od}")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
