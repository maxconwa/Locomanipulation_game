"""PhysX test of single goals for the base: small steps, turns on the spot, and walks of up to 1 m (Isaac Lab 3.1+).

From a stand, each robot gets one goal (x, y, yaw from where it stands) and then stands for --rest_s:
- steps of 2, 5 and 10 cm forward, back, left and right;
- turns of 15, 45, 90 and 180 degrees on the spot, both ways;
- walks of 0.3, 0.6 and 1 m in eight directions, keeping the heading.
Once with the hands at rest (--hands rest), once holding a pair of hand goals that move with the robot (--hands goals).

A policy that is given places gets the goal itself (go_to) and is done once it has reported itself there for 1 s. One that
is given velocities is walked there as GOLEM's step skill does it (golem_step.py, which lists what it leaves out), from a
pose as late and noisy as the one the waypoint policies were trained on, and is done when the skill is. Differences to
GOLEM: the coasts the skill aims with were measured in GOLEM's MuJoCo simulator, not in PhysX (--coasts here measures them
here first, as GOLEM did there); goals over 0.7 m or 57 degrees, which GOLEM refuses, are walked. GOLEM's tolerance (8 cm, 8.6 degrees) lets goals smaller than it pass without a
step: --skill_tol 0.04 0.08, its defaults for policies not yet measured, makes it walk more of them.

Reported per kind of goal: the share that arrives (done within --tol and three quarters of the way, so within 1.5 cm for
2 cm: a robot that never moves does not arrive, but for its sway; not fallen), the error when done, how far the pelvis left
its place on the way (what a turn on the spot should not do), the time until the robot was within --tol for good and until it
was done, how many end within 2, 3 and 5 cm of the goal as ordered and how many are outside 1.5 cm both when done and after the
rest, the drift in the --rest_s after, falls, and the hands' error standing and walking apart. Each robot has one
goal, so the robots are independent; a share's +- is its 95 % interval over them.

Usage:
    python -m evals.isaac.small_steps --checkpoint <run>/checkpoints/agent_<N>.pt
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

from evals.isaac import golem_step  # noqa: E402

COMPASS = ("forward", "forward left", "left", "back left", "back", "back right", "right", "forward right")
SKILL_TOL = (golem_step.StepCfg.lin_tol, golem_step.StepCfg.ang_tol)  # m, rad
GOLEM_TOL = (SKILL_TOL[0], math.degrees(SKILL_TOL[1]))  # m, deg
DONE_AFTER_S = 1.0  # a robot given places is done once it has reported itself there for this long (the skill's still_sec)


def goal_list() -> list[tuple[str, str, str, tuple[float, float, float]]]:
    """(kind, size, direction, (x m, y m, yaw rad)) of every goal."""
    way = lambda d, k: (d * math.cos(k * math.pi / 4), d * math.sin(k * math.pi / 4), 0.0)  # noqa: E731
    goals = [("tiny step" if d < 0.05 else "step", f"{100 * d:.0f} cm", COMPASS[k], way(d, k)) for d in (0.02, 0.05, 0.10) for k in (0, 4, 2, 6)]
    goals += [("turn", f"{deg} deg", side, (0.0, 0.0, sign * math.radians(deg)))
              for deg in (15, 45, 90, 180) for side, sign in (("left", 1.0), ("right", -1.0))]
    goals += [("walk", f"{d:g} m", COMPASS[k], way(d, k)) for d in (0.3, 0.6, 1.0) for k in range(8)]
    return goals


def summary(rows: dict[str, np.ndarray], pick: np.ndarray, tol_deg: float) -> dict:
    """What the picked robots did. rows, per robot: tol (m), pos_end (m, the error after the rest), pos, yaw (error when done, m, deg), away (m), settled_s (nan: not within
    tol when done), done_s, drift (m), drift_yaw (deg), fell, estop, stepped (a foot was off the ground for 50 ms), hand_stand, hand_walk (m, nan: none), step_rest (a foot was off
    the ground in hand_stand's 2 s or the 0.5 s before: that robot was not standing)."""
    r = {k: v[pick] for k, v in rows.items()}
    n, up = int(pick.sum()), ~r["fell"]
    if n == 0:  # all of them fell before their goal
        return {"robots": 0}
    there = lambda m, deg: float((up & (r["pos"] <= m) & (r["yaw"] <= deg)).sum()) / n  # noqa: E731
    share, z = there(r["tol"], tol_deg), 1.96
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)  # Wilson's interval

    near = lambda m: round(100 * float((up & (r["pos"] <= m)).sum()) / n, 1)  # noqa: E731

    def spread(key, scale=1.0, digits=1):
        x = scale * r[key][up & np.isfinite(r[key])]
        return [round(float(np.quantile(x, q)), digits) for q in (0.5, 0.95)] if len(x) else None
    return {
        "robots": n, "arrives_pct": round(100 * share, 1), "arrives_pm": round(100 * half, 1),
        "arrives_golem_tol_pct": round(100 * there(*GOLEM_TOL), 1), "no_step_pct": round(100 * float((~r["stepped"]).mean()), 1),
        "within_2_3_5_cm_pct": [near(0.02), near(0.03), near(0.05)],
        "left_outside_1.5_cm_pct": round(100 * float((up & (r["pos"] > 0.015) & (r["pos_end"] > 0.015)).sum()) / max(up.sum(), 1), 1),
        "pos_err_cm": spread("pos", 100), "yaw_err_deg": spread("yaw"), "left_place_by_cm": spread("away", 100),
        "within_tol_after_s": spread("settled_s"), "done_after_s": spread("done_s"),
        "drift_cm": spread("drift", 100), "drift_deg": spread("drift_yaw"),
        "falls": int(r["fell"].sum()), "fell_pct": round(100 * float(r["fell"].mean()), 1),
        "estop_pct": round(100 * float(r["estop"].mean()), 1),
        "hands_standing_mm": spread("hand_stand", 1000), "hands_walking_mm": spread("hand_walk", 1000),
    }


def tables(rows: dict[str, np.ndarray], which: np.ndarray, tol_deg: float) -> dict:
    """The summaries by kind, by kind and size, and by goal. which: each robot's index in goal_list()."""
    goals = goal_list()
    out = {"kinds": {}, "sizes": {}, "goals": {}}
    for level, key in (("kinds", lambda g: g[0]), ("sizes", lambda g: f"{g[0]} {g[1]}"), ("goals", lambda g: f"{g[0]} {g[1]} {g[2]}")):
        names = [key(g) for g in goals]
        for name in dict.fromkeys(names):
            out[level][name] = summary(rows, np.isin(which, [i for i, x in enumerate(names) if x == name]), tol_deg)
    far = [i for i, g in enumerate(goals) if math.hypot(*g[3][:2]) > 0.04]
    out["kinds"] = {"steps and walks of 5 cm and up": summary(rows, np.isin(which, far), tol_deg), **out["kinds"]}
    return out


def markdown(report: dict) -> str:
    pair = lambda v: "-" if v is None else f"{v[0]:g} / {v[1]:g}"  # noqa: E731
    lines = [f"# Single goals: {report['policy']}", "",
             f"Checkpoint `{report['checkpoint']}`, {report['task']}, PhysX, seed {report['seed']}. The arms' learned correction x {report.get('arms_correction')}. Goals are given as "
             f"{report['ordered_as']}. Arrives: done within {100 * report['tol'][0]:g} cm and {report['tol'][1]:g} deg, "
             f"and three quarters of the way, not fallen (in brackets: within GOLEM's {100 * GOLEM_TOL[0]:g} cm and {GOLEM_TOL[1]:.1f} deg). Pairs are median / 95th "
             "percentile over the robots that did not fall.", ""]
    for hands, part in report["hands"].items():
        lines += [f"## Hands {'at rest' if hands == 'rest' else 'holding goals'}", "", f"How they ended: {part['ended']}. Fell before their goal, in none of the rows: {part['fell_before']}.", "",
                  "| goal | robots | arrives % | took no step % | within 2 / 3 / 5 cm % | stays outside 1.5 cm % | off by cm | off by deg | left its place by cm | within tolerance "
                  "after s | done after s | drift cm | drift deg | falls | hands standing mm | hands walking mm |",
                  "|---" + "|---:" * 15 + "|"]
        for name, s in [*part["kinds"].items(), *part["sizes"].items()]:
            if not s["robots"]:
                continue
            lines.append(f"| {name} | {s['robots']} | {s['arrives_pct']:g} ± {s['arrives_pm']:g} ({s['arrives_golem_tol_pct']:g}) | "
                         f"{s['no_step_pct']:g} | " + " / ".join(f"{v:g}" for v in s["within_2_3_5_cm_pct"])
                         + f" | {s['left_outside_1.5_cm_pct']:g} | " + " | ".join(pair(s[k]) for k in (
                             "pos_err_cm", "yaw_err_deg", "left_place_by_cm", "within_tol_after_s", "done_after_s", "drift_cm",
                             "drift_deg")) + f" | {s['falls']} | {pair(s['hands_standing_mm'])} | {pair(s['hands_walking_mm'])} |")
        lines.append("")
    return "\n".join(lines)


def measured_coasts(r, seed: int) -> dict[str, tuple[float, float, float]]:
    """StepCfg's lmg_coast_*: how far the base still goes (x, y, yaw in its frame at the stop) in the 3 s after an order of
    0.5 to 3.5 s at the skill's speeds, the mean over the robots."""
    import torch
    from evals.isaac.agent_feedback import _wrap

    dt, n, device, cfg = float(r.base.step_dt), r.base.num_envs, r.base.device, golem_step.StepCfg()
    ways = {"forward": (cfg.lmg_speed, 0, 0), "back": (-cfg.lmg_speed, 0, 0), "left": (0, cfg.lmg_speed, 0),
            "right": (0, -cfg.lmg_speed, 0), "turn_left": (0, 0, cfg.lmg_turn), "turn_right": (0, 0, -cfg.lmg_turn)}
    r.arm.cfg.arm_goal_prob = 0.0
    r.reset(seed)
    way = r.ids % len(ways)
    command = torch.tensor(list(ways.values()), dtype=torch.float, device=device)[way]
    on, off = round(2.0 / dt), torch.round((2.5 + 3.0 * torch.rand(n, device=device)) / dt)
    stop, rest = torch.zeros(n, 3, device=device), torch.zeros(n, 3, device=device)
    for k in range(round(8.5 / dt) + 1):
        stop = torch.where((k == off).unsqueeze(1), r.pose(), stop)
        rest = torch.where((k == off + round(3.0 / dt)).unsqueeze(1), r.pose(), rest)
        r.order(command * ((k >= on) & (k < off)).float().unsqueeze(1))
        r.step()
    d, c, s = rest - stop, torch.cos(stop[:, 2]), torch.sin(stop[:, 2])
    coast = torch.stack([c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0], _wrap(d[:, 2])], dim=1)
    return {f"lmg_coast_{name}": tuple(round(v, 3) for v in coast[(way == i) & ~r.fell].mean(dim=0).tolist())
            for i, name in enumerate(ways)}


class Places:
    """Gives the goals to a policy that takes them."""

    ordered_as = "places"

    def __init__(self, r, args):
        self.r, self.need = r, round(DONE_AFTER_S / float(r.base.step_dt))

    def start(self, offset):
        import torch
        self.r.vel.go_to(self.r.ids, offset)
        self.there = torch.zeros_like(self.r.ids)

    def step(self, gone):
        """Before every step; (n,) bool: who is done. gone: fell."""
        import torch
        self.there = torch.where(self.r.vel.arrived & ~self.r.vel._pose_fresh, self.there + 1, torch.zeros_like(self.there))
        return self.there >= self.need

    def ended(self, i: int) -> str:
        return "arrived by its own measure"


class LatePose:
    """The robots' pose as the waypoint policies' training measures it: late (drawn once per robot) and with noise."""

    def __init__(self, r):
        import torch
        from locomanipulation_game.tasks.locomanip_marl.mdp.waypoint import WaypointCommandCfg
        lag, self.noise, dt = WaypointCommandCfg().pose_lag_s, WaypointCommandCfg().pose_noise, float(r.base.step_dt)
        self.ids = r.ids
        self.lag = torch.randint(round(lag[0] / dt), round(lag[1] / dt) + 1, (len(r.ids),), device=r.base.device)
        self.past = r.pose().repeat(round(lag[1] / dt) + 1, 1, 1)  # newest first

    def keep(self, pose):
        """Every step: the true pose now."""
        import torch
        self.past = torch.cat([pose.unsqueeze(0), self.past[:-1]])

    def read(self):
        import torch
        late = self.past[self.lag, self.ids]
        return late + (2.0 * torch.rand_like(late) - 1.0) * late.new_tensor([self.noise[0], self.noise[0], self.noise[1]])


class Skill:
    """Walks a policy that takes velocities to the goals with GOLEM's step skill."""

    def __init__(self, r, args):
        coasts = measured_coasts(r, args.seed + 4) if args.coasts == "here" else {}
        self.r, self.cfg = r, golem_step.StepCfg(lin_tol=args.skill_tol[0], ang_tol=args.skill_tol[1], **coasts)
        self.ordered_as = f"velocities, by GOLEM's step skill with a tolerance of {args.skill_tol[0]:g} m and {args.skill_tol[1]:g} rad"
        if coasts:
            self.ordered_as += " and the coasts measured in this test first: " + ", ".join(
                f"{k.removeprefix('lmg_coast_')} {v}" for k, v in coasts.items())
        self.dt = float(r.base.step_dt)
        self.every = round(1.0 / (golem_step.RATE_HZ * self.dt))
        self.late = LatePose(r)

    def start(self, offset):
        import torch
        self.k, self.command = 0, torch.zeros_like(offset)
        self.late.past[:] = self.r.pose()
        self.runs = [golem_step.StepRun(self.cfg, o, 0.0, p) for o, p in zip(offset.tolist(), self.late.read().tolist())]
        self.steps = [run.run() for run in self.runs]
        self.how: list[str | None] = [None] * len(self.runs)

    def step(self, gone):
        import torch
        self.late.keep(self.r.pose())
        if self.k % self.every == 0:
            poses, gone, now, commands = self.late.read().tolist(), gone.tolist(), self.k * self.dt, self.command.tolist()
            for i, steps in enumerate(self.steps):
                if self.how[i] is not None:
                    continue
                try:
                    if gone[i]:
                        raise StopIteration("fell")
                    commands[i] = next(steps) if self.k == 0 else steps.send((now, poses[i]))
                except StopIteration as end:
                    commands[i], self.how[i] = golem_step.ZERO, end.value
            self.command = self.command.new_tensor(commands)
        self.k += 1
        self.r.order(self.command)
        return torch.tensor([h is not None for h in self.how], device=self.command.device)

    def ended(self, i: int) -> str:
        return self.how[i] or "time up"


def single_goals(r, mover, args, seed: int, hands: str) -> tuple[dict[str, np.ndarray], list[str]]:
    """One goal per robot: (the rows of summary(), how each ended)."""
    import torch
    from evals.isaac import env as E
    from evals.isaac.agent_feedback import LIFTED_STEPS, _wrap

    dt, arm, n, device = float(r.base.step_dt), r.arm, r.base.num_envs, r.base.device
    arm.cfg.arm_goal_prob = 0.0
    r.reset(seed)

    def stand(seconds):
        for _ in range(round(seconds / dt)):
            r.orders.stand(r.ids)
            r.step()
    r.orders.stand(r.ids)
    stand(2.0)
    if hands == "goals":
        arm.cfg.arm_goal_prob, arm.cfg.rest_goal_prob, arm.level = 1.0, 0.0, 1  # as in agent_feedback
        E.resample_arm_goals_collision_free(r.base, r.ids)
        r.refresh()
        stand(3.0)
    early = r.fell.clone()  # fell before its goal: none of this test's

    offset = torch.tensor([g[3] for g in goal_list()], device=device).repeat(args.repeats, 1)
    start = r.pose()
    way = offset[:, :2].norm(dim=1)
    tol = torch.where(way > 0.0, (0.75 * way).clamp(max=args.tol[0]), args.tol[0])
    c, s = torch.cos(start[:, 2]), torch.sin(start[:, 2])
    goal = start + torch.stack([c * offset[:, 0] - s * offset[:, 1], s * offset[:, 0] + c * offset[:, 1], offset[:, 2]], dim=1)
    zeros = lambda fill=0.0: torch.full((n,), fill, device=device)  # noqa: E731
    r.estop[:] = False
    done, closed, fell, estop, stepped, step_rest = (torch.zeros(n, dtype=torch.bool, device=device) for _ in range(6))
    off = torch.zeros(n, 2, device=device)
    done_k, outside_k = zeros(-1.0), zeros(-1.0)
    row = {k: zeros(float("nan")) for k in ("pos", "pos_end", "yaw", "drift", "drift_yaw")}
    row["away"] = zeros()
    end, sums = torch.zeros(n, 3, device=device), {k: [zeros(), zeros()] for k in ("hand_stand", "hand_walk")}
    limit, rest = round(args.limit_s / dt), round(args.rest_s / dt)
    mover.start(offset)
    for k in range(limit + rest + 1):
        pose = r.pose()
        pos, yaw = (pose[:, :2] - goal[:, :2]).norm(dim=1), torch.rad2deg(_wrap(pose[:, 2] - goal[:, 2]).abs())
        on = ~closed & ~fell
        outside_k = torch.where(on & ~done & ((pos > tol) | (yaw > args.tol[1])), float(k), outside_k)
        row["away"] = torch.where(on & ~done, torch.maximum(row["away"], (pose[:, :2] - start[:, :2]).norm(dim=1)), row["away"])
        now_done = on & ~done & (mover.step(r.fell) | (k >= limit))
        for key, value in (("pos", pos), ("yaw", yaw)):
            row[key] = torch.where(now_done, value, row[key])
        done_k, end = torch.where(now_done, float(k), done_k), torch.where(now_done.unsqueeze(1), pose, end)
        done |= now_done
        over = on & done & (k >= done_k + rest)
        row["drift"] = torch.where(over, (pose[:, :2] - end[:, :2]).norm(dim=1), row["drift"])
        row["pos_end"] = torch.where(over, pos, row["pos_end"])
        row["drift_yaw"] = torch.where(over, torch.rad2deg(_wrap(pose[:, 2] - end[:, 2]).abs()), row["drift_yaw"])
        closed |= over
        if (closed | fell).all():
            break
        if hands == "goals":
            error = arm.errors()[0].mean(dim=1)
            walks = r.vel.command.norm(dim=1) >= r.base.cfg.zero_cmd_eps  # the gait clock's gate
            stands = done & (k >= done_k + rest - round(2.0 / dt))
            for key, which in (("hand_walk", on & ~done & walks), ("hand_stand", on & stands)):
                sums[key][0] += torch.where(which, error, 0.0)
                sums[key][1] += which.float()
        r.step()
        off = torch.where(r.lifted(), off + 1, torch.zeros_like(off))
        stepped |= on & ~done & (off >= LIFTED_STEPS).any(dim=1)
        step_rest |= on & done & (k >= done_k + rest - round(2.5 / dt)) & (off >= LIFTED_STEPS).any(dim=1)
        fell |= r.fell & ~closed
        estop |= r.estop & ~closed
    row.update({key: total / count for key, (total, count) in sums.items()})  # 0 / 0: nan
    row.update(tol=tol, done_s=done_k * dt, settled_s=torch.where((outside_k < done_k - 0.5), (outside_k + 1) * dt, float("nan")),
               fell=fell, estop=estop, stepped=stepped, step_rest=step_rest)
    keep = (~early).cpu().numpy()
    which = np.tile(np.arange(len(goal_list())), args.repeats)
    how = ["fell" if fell[i] else "time up" if done_k[i] >= limit else mover.ended(i) for i in range(n)]
    rows = {key: value.cpu().numpy()[keep] for key, value in row.items()}
    return {**rows, "goal": which[keep]}, [h for h, k in zip(how, keep) if k]


def main() -> None:
    import launch
    from evals.isaac import agent_feedback as AF

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint of a run that trained legs and arms.")
    parser.add_argument("--repeats", type=int, default=16, help="Robots per goal (44 goals).")
    parser.add_argument("--hands", choices=("rest", "goals", "both"), default="both")
    parser.add_argument("--limit_s", type=float, default=60.0, help="Time for a goal.")
    parser.add_argument("--rest_s", type=float, default=5.0, help="Standing after it.")
    parser.add_argument("--tol", type=float, nargs=2, default=(0.03, 5.0), metavar=("M", "DEG"), help="Arrived within these (and three quarters of the way).")
    parser.add_argument("--skill_tol", type=float, nargs=2, default=SKILL_TOL, metavar=("M", "RAD"),
                        help="The step skill's tolerance (policies given velocities).")
    parser.add_argument("--coasts", choices=("golem", "here"), default="golem",
                        help="The skill's measured coasts: GOLEM's, or measured in this test first (policies given velocities).")
    parser.add_argument("--imu_lag_ms", type=float, nargs=2, default=(24.0, 33.0))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="Output folder (default: logs/evals/<run>/physx/agent_<step>).")
    args, hydra_args = launch.start(parser, default_engine="physx")
    args.num_envs = args.repeats * len(goal_list())

    def body(r: AF.Rollout, report: dict, out: Path):
        mover = (Places if r.orders.places else Skill)(r, args)
        tag = "" if tuple(args.skill_tol) == SKILL_TOL or r.orders.places else f"_tol{100 * args.skill_tol[0]:g}cm"
        tag += "_coasts" if args.coasts == "here" and not r.orders.places else ""
        report.update(policy=f"{out.parent.parent.name} {out.name}", tol=list(args.tol), ordered_as=mover.ordered_as,
                      limit_s=args.limit_s, rest_s=args.rest_s, hands={})
        for hands in ("rest", "goals") if args.hands == "both" else (args.hands,):
            rows, how = single_goals(r, mover, args, args.seed + 3, hands)
            np.savez(out / f"small_steps{tag}_{hands}.npz", how=np.array(how), **rows)
            report["hands"][hands] = {"ended": {h: how.count(h) for h in sorted(set(how))}, "fell_before": args.num_envs - len(how),
                                      **tables(rows, rows["goal"], args.tol[1])}
        (out / f"small_steps{tag}.json").write_text(json.dumps(report, indent=2))
        (out / f"small_steps{tag}.md").write_text(markdown(report))
        print(markdown(report), flush=True)
        print(f"[small_steps] saved {out / f'small_steps{tag}.md'}", flush=True)

    AF.run(args, hydra_args, body)


if __name__ == "__main__":
    main()
