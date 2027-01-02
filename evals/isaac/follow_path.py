"""PhysX test of a longer walk along a curved path, ordered about as Nav2 does it (Isaac Lab 3.1+).

The path is 5 m long: 0.6 m straight, a half circle to one side and one back to the other side (radius 0.7 m), for half the
robots mirrored; the robot is to look along it. It stays within 3 m of the start, on the flat part of the ground. Ordered 20
times a second from a pose as late and noisy as the one the waypoint policies were trained on:
- a policy that is given velocities: --speeds along the path from the nearest point on it, GAIN x the way to the path and the
  path's turn 0.5 s ahead plus GAIN x the heading error, within that speed and Nav2's 0.5 rad/s, changed no faster than Nav2's smoother
  lets it. MPPI, the local controller Nav2 runs in GOLEM, looks ahead and weighs its orders differently: this is a stand-in.
- a policy that is given places: a place on the path, so far ahead that the task's own law walks at that speed, or --ahead m: it
  sees the way left to it in its own frame, as measured, and exactly zero once ordered to stand
  (--by velocities: as the others, each order as a constant way left, which is how GOLEM hands it Nav2's orders).
At less than 0.25 m from the end, Nav2's tolerance, the robot is ordered to stand, and does so for --rest_s.

Measured per robot, from its true pose on the way: how far it is from the path and its heading from the path's, mean and
largest; the rocking in pitch and in roll (the range within 2 s, mean over the walk); the real speed along the path. Then
whether it got to the end, falls, and standing there the rocking of the last 2 s and the hands' error. One walk per robot.

Usage:
    python -m evals.isaac.follow_path --checkpoint <run>/checkpoints/agent_<N>.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for folder in (ROOT, os.path.join(ROOT, "scripts", "skrl")):
    if folder not in sys.path:
        sys.path.insert(0, folder)

RATE_HZ = 20.0  # Nav2's controller
GAIN = 1.0  # 1/s: speed per m beside the path, turn rate per rad of heading error
MAX_TURN = 0.5  # rad/s, Nav2's
MAX_CHANGE = (1.0, 1.0, 1.5)  # m/s^2, rad/s^2: Nav2's velocity smoother
AHEAD_S = 0.5  # s: the path's turn is ordered this long before it comes, as a controller does that looks ahead
END = 0.25  # m: Nav2's goal tolerance
SPACING = 0.01  # m between the path's points
STRAIGHT, RADIUS = 0.6, 0.7  # m
LENGTH = STRAIGHT + 2.0 * math.pi * RADIUS


def path_points(mirrored: bool = False) -> np.ndarray:
    """(points, 4): x, y (m), heading (rad, unwrapped) and curvature (1/m) every SPACING, from the start's pose."""
    s = np.arange(round(LENGTH / SPACING) + 1) * SPACING
    half = STRAIGHT + math.pi * RADIUS
    bend = np.where(s < STRAIGHT, 0.0, np.where(s < half, 1.0, -1.0)) / RADIUS
    yaw = np.where(s < STRAIGHT, 0.0, np.where(s < half, (s - STRAIGHT) / RADIUS, math.pi - (s - half) / RADIUS))
    middle = 0.5 * (yaw[1:] + yaw[:-1])
    x, y = (np.concatenate([[0.0], np.cumsum(SPACING * f(middle))]) for f in (np.cos, np.sin))
    side = -1.0 if mirrored else 1.0
    return np.stack([x, side * y, side * yaw, side * bend], axis=1)


class Path5m:
    """Each robot's path in the world, and the nearest point on it."""

    def __init__(self, start, mirrored):
        import torch
        both = torch.tensor(np.stack([path_points(False), path_points(True)]), dtype=torch.float, device=start.device)
        local = both[mirrored.long()]
        c, s = torch.cos(start[:, 2:3]), torch.sin(start[:, 2:3])
        self.x = start[:, 0:1] + c * local[..., 0] - s * local[..., 1]
        self.y = start[:, 1:2] + s * local[..., 0] + c * local[..., 1]
        self.yaw = start[:, 2:3] + local[..., 2]
        self.bend = local[..., 3]
        self.last = self.x.shape[1] - 1
        self.index = torch.arange(self.x.shape[1], device=start.device)

    def nearest(self, pose, near):
        """(n,) the nearest point's index, looked for from 0.1 m before to 0.5 m after near, the index found last."""
        import torch
        away = (self.x - pose[:, 0:1]) ** 2 + (self.y - pose[:, 1:2]) ** 2
        ahead = self.index - near.unsqueeze(1)
        return torch.where((ahead < -0.1 / SPACING) | (ahead > 0.5 / SPACING), torch.inf, away).argmin(dim=1)

    def at(self, index):
        """(x, y, heading, curvature) at each robot's index, each (n,)."""
        index = index.clamp(max=self.last).unsqueeze(1)
        return tuple(v.gather(1, index).squeeze(1) for v in (self.x, self.y, self.yaw, self.bend))

    def beside(self, pose, index):
        """(m, rad): pose's distance to the path to its left, and its heading from the path's."""
        import torch
        from evals.isaac.agent_feedback import _wrap
        x, y, yaw, _ = self.at(index)
        return torch.cos(yaw) * (pose[:, 1] - y) - torch.sin(yaw) * (pose[:, 0] - x), _wrap(pose[:, 2] - yaw)


def velocity_orders(path: Path5m, pose, index, speed):
    """(n, 3): vx, vy, yaw rate in the heading frame of pose (as measured), for walking the path at speed (n,)."""
    import torch
    off, turned = path.beside(pose, index)
    across = (-GAIN * off).clamp(-speed, speed)
    along = torch.sqrt(speed ** 2 - across ** 2)
    c, s = torch.cos(turned), torch.sin(turned)  # from the path's frame to the robot's
    bend = path.at(index + torch.round(speed * AHEAD_S / SPACING).long())[3]
    turn = (bend * along - GAIN * turned).clamp(-MAX_TURN, MAX_TURN)
    return torch.stack([c * along + s * across, c * across - s * along, turn], dim=1)


def follow_path(r, args, seed: int, hands: str) -> dict[str, np.ndarray]:
    """One walk of every robot; per robot: speed (ordered), mirrored, off, off_max (m), heading, heading_max (deg), pitch, roll (deg,
    walking), pace (m/s), reached, fell, rest_pitch (deg), hand_walk, hand_stand (m, nan without hand goals), step_rest (a foot was off
    the ground in the last 2.5 s)."""
    import torch
    from evals.isaac import env as E
    from evals.isaac.agent_feedback import LIFTED_STEPS
    from evals.isaac.small_steps import LatePose

    dt, arm, n, device = float(r.base.step_dt), r.arm, r.base.num_envs, r.base.device
    arm.cfg.arm_goal_prob = 0.0
    r.reset(seed)
    r.orders.stand(r.ids)
    for k in range(round((5.0 if hands == "goals" else 2.0) / dt)):
        if hands == "goals" and k == round(2.0 / dt):
            arm.cfg.arm_goal_prob, arm.cfg.rest_goal_prob, arm.level = 1.0, 0.0, 1  # as in agent_feedback
            E.resample_arm_goals_collision_free(r.base, r.ids)
            r.refresh()
        r.orders.stand(r.ids)
        r.step()

    speed = torch.tensor(args.speeds, device=device)[(r.ids // 2) % len(args.speeds)]
    mirrored = r.ids % 2 == 1
    path, late = Path5m(r.pose(), mirrored), LatePose(r)
    places = r.orders.places and args.by == "places"
    if places:  # the law's speed is speed_gain x the way left
        ahead = torch.round((speed / r.vel.cfg.speed_gain if args.ahead is None else torch.full_like(speed, args.ahead)) / SPACING).long()
        r.vel.go_to(r.ids, torch.zeros(n, 3, device=device))
        late.lag = r.vel._lag  # the place ahead and the way left come from the same measured pose

    zeros = lambda: torch.zeros(n, device=device)  # noqa: E731
    flags = lambda: torch.zeros(n, dtype=torch.bool, device=device)  # noqa: E731
    seen, true = torch.zeros_like(r.ids), torch.zeros_like(r.ids)  # indices on the path
    command, held = torch.zeros(n, 3, device=device), torch.zeros(n, 3, device=device)
    most = command.new_tensor(MAX_CHANGE) / RATE_HZ
    every, window, rest = round(1.0 / (RATE_HZ * dt)), round(2.0 / dt), round(args.rest_s / dt)
    limit = every * round(args.limit * LENGTH / min(args.speeds) / dt / every)
    ended, lost, step_rest, end_k = flags(), flags(), flags(), torch.full((n,), float(limit), device=device)
    sums = {k: zeros() for k in ("off", "heading", "hand_walk", "hand_stand")}
    top = {k: zeros() for k in ("off", "heading")}
    count, stood, foot = zeros(), zeros(), torch.zeros(n, 2, device=device)
    tilts = torch.zeros(window, n, 2, device=device)
    rocks, windows, rest_pitch = torch.zeros(n, 2, device=device), zeros(), zeros()
    for k in range(limit + rest):
        pose = r.pose()
        late.keep(pose)
        if k % every == 0:
            measured = late.read()
            seen = path.nearest(measured, seen)
            left = torch.hypot(path.x[:, -1] - measured[:, 0], path.y[:, -1] - measured[:, 1])
            now = ~ended & ~r.fell & (((left < END) & (seen > path.last // 2)) | (k >= limit))
            end_k, ended = torch.where(now, float(k), end_k), ended | now
            if not places:
                wanted = velocity_orders(path, measured, seen, speed) * (~ended).unsqueeze(1)
                command += torch.maximum(torch.minimum(wanted - command, most), -most)
                command[ended] = 0.0
        if places:
            x, y, yaw, _ = path.at(seen + ahead)
            turn = torch.atan2(torch.sin(yaw - r.vel._yaw), torch.cos(yaw - r.vel._yaw))
            walks = ~ended
            r.vel.goal[walks] = torch.stack([x, y, r.vel._yaw + turn], dim=1)[walks]
            if k == 0:  # go_to places its goal in the next update: give it this one
                c, s = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
                dx, dy = x - pose[:, 0], y - pose[:, 1]
                r.vel.goal_offset[:] = torch.stack([c * dx + s * dy, c * dy - s * dx, turn], dim=1)
            r.orders.stand(r.ids[ended])
        else:
            r.order(command)
            r.orders.stand(r.ids[ended])
        r.step()

        after = r.pose()
        lost |= (after[:, :2] - pose[:, :2]).norm(dim=1) > 0.3  # put back at its start
        foot = torch.where(r.lifted(), foot + 1, torch.zeros_like(foot))
        up = (foot >= LIFTED_STEPS).any(dim=1)
        true = torch.where(ended, true, path.nearest(after, true))
        off, heading = path.beside(after, true)
        walks, since = ~ended & ~r.fell, k + 1 - end_k
        count += walks
        for key, value in (("off", off.abs()), ("heading", torch.rad2deg(heading.abs()))):
            sums[key] += torch.where(walks, value, 0.0)
            top[key] = torch.where(walks, torch.maximum(top[key], value), top[key])
        tilts[k % window] = torch.rad2deg(r.roll_pitch())
        if (k + 1) % (window // 2) == 0 and k + 1 >= window:
            spread = tilts.amax(dim=0) - tilts.amin(dim=0)
            rocks += spread * walks.unsqueeze(1)
            windows += walks
        last = ended & (since > rest - window) & (since <= rest)
        if hands == "goals":
            error = arm.errors()[0].mean(dim=1)
            sums["hand_walk"] += torch.where(walks, error, 0.0)
            sums["hand_stand"] += torch.where(last, error, 0.0)
        stood += last
        step_rest |= ended & (since > rest - window - round(0.5 / dt)) & (since <= rest) & up
        now = ended & (since == rest)
        rest_pitch = torch.where(now, tilts[..., 1].amax(dim=0) - tilts[..., 1].amin(dim=0), rest_pitch)
        if (r.fell | (ended & (since >= rest))).all():
            break
    nan = torch.full((n,), float("nan"), device=device)
    hand = {k: sums[k] / c if hands == "goals" else nan for k, c in (("hand_walk", count), ("hand_stand", stood))}
    out = {"speed": speed, "mirrored": mirrored, "off": sums["off"] / count, "off_max": top["off"], "heading": sums["heading"] / count,
           "heading_max": top["heading"], "roll": rocks[:, 0] / windows, "pitch": rocks[:, 1] / windows,
           "pace": true * SPACING / (end_k * dt), "reached": ended & (end_k < limit), "fell": r.fell | lost,
           "rest_pitch": rest_pitch, "step_rest": step_rest, **hand}
    return {key: x.cpu().numpy() for key, x in out.items()}


ROWS = (("off", "off the path, mean over the walk, cm", 100.0), ("off_max", "... at most, cm", 100.0),
        ("heading", "heading from the path's, mean, deg", 1.0), ("heading_max", "... at most, deg", 1.0),
        ("pitch", "rocking while walking, pitch, deg", 1.0), ("roll", "... roll, deg", 1.0),
        ("pace", "real speed along the path, m/s", 1.0), ("rest_pitch", "rocking standing at the end, pitch, deg", 1.0),
        ("hand_stand", "hand error standing at the end, mm", 1000.0), ("hand_walk", "hand error walking, for information, mm", 1000.0))


def table(rows: dict[str, np.ndarray]) -> dict:
    """By ordered speed: counts, and [median, 95th percentile] over the robots that did not fall (the real speed: 5th)."""
    out = {}
    for speed in np.unique(rows["speed"]):
        pick = rows["speed"] == speed
        up = pick & ~rows["fell"]
        s = out[f"{speed:g} m/s"] = {"robots": int(pick.sum()), "falls": int((pick & rows["fell"]).sum()),
                                      "reached_pct": round(100.0 * float((up & rows["reached"]).sum()) / pick.sum(), 1)}
        for key, _, scale in ROWS:
            x = scale * rows[key][up & ~rows["step_rest"] if key == "hand_stand" else up]
            x = x[np.isfinite(x)]
            s[key] = [round(float(np.quantile(x, q)), 2) for q in (0.5, 0.05 if key == "pace" else 0.95)] if len(x) else None
    return out


def markdown(report: dict) -> str:
    lines = [f"# Along a curved path of 5 m: {report['policy']}", "", f"{report['task']}, PhysX, seed {report['seed']}. The arms' learned "
             f"correction x {report.get('arms_correction')}. {report['orders']} Median / worst 5 % over the robots that did not fall."]
    for hands, rows in report["hands"].items():
        lines += ["", f"## Hands {'at rest' if hands == 'rest' else 'holding goals'}", "",
                  "| | " + " | ".join(f"ordered {k}" for k in rows) + " |", "|---" + "|---:" * len(rows) + "|"]
        for key, name in (("robots", "robots"), ("falls", "falls"), ("reached_pct", "got to the end, %")):
            lines.append(f"| {name} | " + " | ".join(f"{s[key]}" for s in rows.values()) + " |")
        for key, name, _ in ROWS:
            if any(s[key] for s in rows.values()):
                lines.append(f"| {name} | " + " | ".join("-" if s[key] is None else "{:g} / {:g}".format(*s[key]) for s in rows.values()) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    import launch
    from evals.isaac import agent_feedback as AF

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint of a run that trained legs and arms.")
    parser.add_argument("--num_envs", type=int, default=512)
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.2, 0.3], help="m/s, shared out over the robots (Nav2 orders up to 0.2).")
    parser.add_argument("--by", choices=("places", "velocities"), default="places", help="How a policy that is given places gets the path.")
    parser.add_argument("--ahead", type=float, default=None, help="m: the place this far ahead at every speed (policies given places).")
    parser.add_argument("--hands", choices=("rest", "goals", "both"), default="goals")
    parser.add_argument("--rest_s", type=float, default=5.0, help="Standing at the end.")
    parser.add_argument("--limit", type=float, default=2.5, help="Time for the walk, x the path's length / the slowest speed.")
    parser.add_argument("--imu_lag_ms", type=float, nargs=2, default=(24.0, 33.0))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="Output folder (default: logs/evals/<run>/physx/agent_<step>).")
    args, hydra_args = launch.start(parser, default_engine="physx")

    def body(r: AF.Rollout, report: dict, out: Path):
        by = "places" if r.orders.places and args.by == "places" else "velocities"
        report.update(policy=f"{out.parent.parent.name} {out.name}", by=by, hands={}, orders=f"Ordered as {by}, 20 times a second." + (f" The place {args.ahead:g} m ahead." if args.ahead is not None and by == "places" else ""))
        name = "follow_path" + ("_velocities" if r.orders.places and by == "velocities" else "" if args.ahead is None else f"_{100 * args.ahead:g}cm_ahead")
        for hands in ("rest", "goals") if args.hands == "both" else (args.hands,):
            rows = follow_path(r, args, args.seed + 6, hands)
            np.savez(out / f"{name}_{hands}.npz", **rows)
            report["hands"][hands] = table(rows)
        (out / f"{name}.json").write_text(json.dumps(report, indent=2))
        (out / f"{name}.md").write_text(markdown(report))
        print(markdown(report), flush=True)
        print(f"[follow_path] saved {out / f'{name}.md'}", flush=True)

    AF.run(args, hydra_args, body)


if __name__ == "__main__":
    main()
