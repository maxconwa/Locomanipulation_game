"""PhysX test of how well a policy holds an ordered velocity: 0.2, 0.3 and 0.5 m/s forward, back, left and right, and turns of
0.3 and 0.6 rad/s both ways, each for --walk_s from a stand (Isaac Lab 3.1+). --slow: instead the speeds near and under where
the waypoint task starts to walk, which Nav2 orders too. --grid: 0.05 to 0.5 m/s and 0.05 to 0.8 rad/s in every direction, each
direction by itself, as a table of ordered against real speed for choosing Nav2's limits.

A policy that is given places gets the order as a constant way left (orders.py). Each robot has one order, so the robots are independent. Measured over
the last --over_s of the walk, in the robot's heading frame: the mean speed along the order, what it does besides (speed
across it and turn on a walk, speed on a turn), whether it took a step at all, falls and the hands' error while walking.

Usage:
    python -m evals.isaac.steady_walks --checkpoint <run>/checkpoints/agent_<N>.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for folder in (ROOT, os.path.join(ROOT, "scripts", "skrl")):
    if folder not in sys.path:
        sys.path.insert(0, folder)


def order_list(slow: bool = False, grid: bool = False) -> list[tuple[str, float, tuple[float, float, float]]]:
    """(direction, speed, (vx, vy, yaw rate)) of every order."""
    ways = {"forward": (1, 0, 0), "back": (-1, 0, 0), "left": (0, 1, 0), "right": (0, -1, 0)}
    if grid:
        return [(name, v, tuple(v * a for a in way)) for name, way in ways.items() for v in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)] + [
            (name, w, (0.0, 0.0, sign * w)) for name, sign in (("turn left", 1), ("turn right", -1)) for w in (0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8)]
    if slow:
        return [("forward", v, (v, 0.0, 0.0)) for v in (0.05, 0.07, 0.10, 0.15)] + [
            ("left", 0.1, (0.0, 0.1, 0.0)), ("right", 0.1, (0.0, -0.1, 0.0))] + [
            (name, w, (0.0, 0.0, sign * w)) for name, sign in (("turn left", 1), ("turn right", -1)) for w in (0.1, 0.2)]
    orders = [(name, v, tuple(v * a for a in way)) for name, way in ways.items() for v in (0.2, 0.3, 0.5)]
    return orders + [(name, w, (0.0, 0.0, sign * w)) for name, sign in (("turn left", 1), ("turn right", -1)) for w in (0.3, 0.6)]


def steady_walks(r, args, seed: int, hands: str) -> dict[str, np.ndarray]:
    """Per robot: along (m/s or rad/s, along its order), vx, vy, wz, fell, hand (m), stepped (a foot was off the
    ground for 50 ms), order (index in order_list())."""
    import torch
    from evals.isaac import env as E
    from evals.isaac.agent_feedback import LIFTED_STEPS, _wrap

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
    orders = order_list(args.slow, args.grid)
    which = r.ids % len(orders)
    command = torch.tensor([o[2] for o in orders], device=device)[which]
    off, stepped = torch.zeros(n, 2, device=device), torch.zeros(n, dtype=torch.bool, device=device)
    moved, error, count = torch.zeros(n, 3, device=device), torch.zeros(n, device=device), 0
    steps, over = round(args.walk_s / dt), round(args.over_s / dt)
    for k in range(steps):
        r.order(command)
        before = r.pose()
        r.step()
        off = torch.where(r.lifted(), off + 1, torch.zeros_like(off))
        stepped |= (off >= LIFTED_STEPS).any(dim=1)
        if k >= steps - over:
            d = r.pose() - before
            yaw = before[:, 2] + 0.5 * _wrap(d[:, 2])
            c, s = torch.cos(yaw), torch.sin(yaw)
            moved += torch.stack([c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0], _wrap(d[:, 2])], dim=1)
            error += arm.errors()[0].mean(dim=1) if hands == "goals" else float("nan")
            count += 1
    v = moved / (count * dt)
    out = {"along": (v * command).sum(dim=1) / command.norm(dim=1), "vx": v[:, 0], "vy": v[:, 1], "wz": v[:, 2], "fell": r.fell,
           "hand": error / count, "stepped": stepped, "order": which}
    return {key: x.cpu().numpy() for key, x in out.items()}


def table(rows: dict[str, np.ndarray], slow: bool = False) -> dict:
    """By order and by direction pair: medians and 95th percentiles over the robots that did not fall."""
    orders, out = order_list(slow), {}
    pairs = (("forward", ("forward",)), ("back", ("back",)), ("sideways", ("left", "right")), ("turning", ("turn left", "turn right")))
    for name, ways in pairs:
        for speed in dict.fromkeys(o[1] for o in orders if o[0] in ways):
            pick = np.isin(rows["order"], [i for i, o in enumerate(orders) if o[0] in ways and o[1] == speed])
            up = pick & ~rows["fell"]
            turns = name == "turning"
            across = np.hypot(rows["vx"], rows["vy"]) if turns else np.abs(rows["vx"] if name == "sideways" else rows["vy"])
            q = lambda x, p, digits=3: round(float(np.quantile(x[up], p)), digits) if up.any() else None  # noqa: E731
            hand = rows["hand"] * 1000
            out[f"{name} {speed:g} {'rad/s' if turns else 'm/s'}"] = {
                "robots": int(pick.sum()), "steps_pct": round(100.0 * float(rows["stepped"][pick].mean()), 1), "speed": q(rows["along"], 0.5), "speed_5_95": [q(rows["along"], 0.05), q(rows["along"], 0.95)],
                "across_mps": q(across, 0.5), "turn_besides_radps": None if turns else q(np.abs(rows["wz"]), 0.5),
                "falls": int((pick & rows["fell"]).sum()), "hands_mm": None if np.isnan(hand).all() else [q(hand, 0.5, 1), q(hand, 0.95, 1)]}
    return out


def markdown(report: dict) -> str:
    lines = [f"# Held velocities: {report['policy']}", "", f"{report['task']}, PhysX, seed {report['seed']}. "
             f"The arms' learned correction x {report.get('arms_correction')}. {report['orders']}"]
    for hands, rows in report["hands"].items():
        lines += ["", f"## Hands {'at rest' if hands == 'rest' else 'holding goals'}", "", "| order | robots | take a step % | speed, median (5 - 95 %) "
                  "| across the order m/s | turn besides rad/s | falls | hands mm, median / 95 % |", "|---" + "|---:" * 7 + "|"]
        for name, s in rows.items():
            lines.append(f"| {name} | {s['robots']} | {s['steps_pct']} | {s['speed']} ({s['speed_5_95'][0]} - {s['speed_5_95'][1]}) | {s['across_mps']} | "
                         f"{'-' if s['turn_besides_radps'] is None else s['turn_besides_radps']} | {s['falls']} | "
                         f"{'-' if s['hands_mm'] is None else '{} / {}'.format(*s['hands_mm'])} |")
    return "\n".join(lines) + "\n"


def grid_table(rows: dict[str, np.ndarray]) -> dict:
    """Per order of the grid: the median real speed along it, its share of the order, the drift and the turn besides (signed), over
    the robots that did not fall."""
    out = {}
    for i, (name, speed, _) in enumerate(order_list(grid=True)):
        pick = rows["order"] == i
        up, turns = pick & ~rows["fell"], name.startswith("turn")
        mid = lambda x: round(float(np.median(x[up])), 3) if up.any() else None  # noqa: E731
        out[f"{name} {speed:g} {'rad/s' if turns else 'm/s'}"] = {
            "robots": int(pick.sum()), "falls": int((pick & rows["fell"]).sum()), "steps_pct": round(100.0 * float(rows["stepped"][pick].mean()), 1),
            "speed": mid(rows["along"]), "speed_5_95": [round(float(np.quantile(rows["along"][up], q)), 3) for q in (0.05, 0.95)] if up.any() else None,
            "of_order_pct": round(100.0 * mid(rows["along"]) / speed) if up.any() else None,
            "forward": mid(rows["vx"]) if name not in ("forward", "back") else None, "left": mid(rows["vy"]) if name not in ("left", "right") else None,
            "turn": None if turns else mid(rows["wz"])}
    return out


def grid_markdown(report: dict) -> str:
    lines = [f"# Ordered and real speed: {report['policy']}", "", f"{report['task']}, PhysX, seed {report['seed']}. The arms' learned correction x "
             f"{report.get('arms_correction')}. {report['orders']} Medians over the last {report['over_s']:g} of {report['walk_s']:g} s. Besides: what the robot "
             "does that was not ordered; + is forward, left, to the left."]
    for hands, rows in report["hands"].items():
        lines += ["", f"## Hands {'at rest' if hands == 'rest' else 'holding goals'}", "", "| order | real speed (5 - 95 %) | % of the order | take a step % "
                  "| besides forward m/s | besides left m/s | besides turn rad/s | falls of |", "|---" + "|---:" * 7 + "|"]
        show = lambda v: "-" if v is None else f"{v:+.3f}"  # noqa: E731
        for name, s in rows.items():
            speed = "- | -" if s["speed"] is None else "{:.3f} ({:.3f} - {:.3f}) | {}".format(s["speed"], *s["speed_5_95"], s["of_order_pct"])
            lines.append(f"| {name} | {speed} | {s['steps_pct']:g} | {show(s['forward'])} | {show(s['left'])} | {show(s['turn'])} | {s['falls']} of {s['robots']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    import launch
    from evals.isaac import agent_feedback as AF

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint of a run that trained legs and arms.")
    parser.add_argument("--repeats", type=int, default=32, help="Robots per order (16 orders; 10 with --slow, 42 with --grid).")
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--grid", action="store_true", help="0.05 to 0.5 m/s and 0.05 to 0.8 rad/s, for Nav2's limits.")
    kind.add_argument("--slow", action="store_true", help="0.05 to 0.15 m/s and 0.1, 0.2 rad/s.")
    parser.add_argument("--hands", choices=("rest", "goals", "both"), default="both")
    parser.add_argument("--walk_s", type=float, default=8.0)
    parser.add_argument("--over_s", type=float, default=5.0)
    parser.add_argument("--imu_lag_ms", type=float, nargs=2, default=(24.0, 33.0))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="Output folder (default: logs/evals/<run>/physx/agent_<step>).")
    args, hydra_args = launch.start(parser, default_engine="physx")
    args.num_envs = args.repeats * len(order_list(args.slow, args.grid))

    def body(r: AF.Rollout, report: dict, out: Path):
        report.update(policy=f"{out.parent.parent.name} {out.name}", walk_s=args.walk_s, over_s=args.over_s, hands={},
                      orders="Ordered as a constant way left." if r.orders.places else "Ordered as velocities.")
        name = "speed_grid" if args.grid else "slow_walks" if args.slow else "steady_walks"
        text = grid_markdown if args.grid else markdown
        for hands in ("rest", "goals") if args.hands == "both" else (args.hands,):
            rows = steady_walks(r, args, args.seed + 5, hands)
            np.savez(out / f"{name}_{hands}.npz", **rows)
            report["hands"][hands] = grid_table(rows) if args.grid else table(rows, args.slow)
        (out / f"{name}.json").write_text(json.dumps(report, indent=2))
        (out / f"{name}.md").write_text(text(report))
        print(text(report), flush=True)
        print(f"[steady_walks] saved {out / f'{name}.md'}", flush=True)

    AF.run(args, hydra_args, body)


if __name__ == "__main__":
    main()
