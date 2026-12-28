"""The marks of a policy trained for steps at the table (the port's train.py --waypoint --step_targets --long_stands --standing_costs), from the
numbers score_waypoints.py wrote for every robot, varied robots only:

    python -m evals.policy_tests.score_waypoints --out <base> BEST=m.npz,i.npz NEW=m.npz,i.npz
    python -m evals.policy_tests.score_steps --robots <base>_robots.json --new NEW [--against BEST] [--out <file.md>]

steps: the near walks, 5 to 35 cm; short ones: up to 10 cm. arms: the 10 s after the hands start to work, standing. A fall is a miss, a moved
pelvis, a lifted foot. Every mark has to hold in every simulator recorded; without both simulators there is no pass. Not here, because
waypoints.py's cases can't show it: walking by plain speeds, the way after a stop from a plain speed, both arms held far back."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from evals.policy_tests import waypoints as WP
from evals.policy_tests.score_waypoints import stat

SIMULATORS, SHORT_M, MOVED_CM = ("mujoco", "isaac"), 0.10, 10.0
# label, limit, "min" or "max"; "half": at most half of what --against has
MARKS = (("steps within 5 cm and .2 rad, %", 80.0, "min"), ("steps: 95 % of the misses, cm", 8.0, "max"), ("steps up to 10 cm within 5 cm and .2 rad, %", 75.0, "min"),
         ("arms move: robots moved over 10 cm, %", 100.0 * 4 / 120, "max"), ("arms move: a foot lifted for 0.10 s or longer, %", "half", "max"), ("arms move: turned, 95 %, rad", "half", "max"),
         ("walks to a target: falls, %", 1.0, "max"))


def numbers(c: dict, rows: dict) -> dict:
    """The marks' numbers of one policy in one simulator. rows: score_waypoints.one()'s dict per row of the cases."""
    g = lambda name: WP.GROUPS.index(name)  # noqa: E731
    have = np.array(sorted(i for i in map(int, rows) if c["set"][i] == WP.SETS.index("varied")), int)
    want = np.flatnonzero((c["set"] == WP.SETS.index("varied")) & np.isin(c["group"], [g("near"), g("hands")]))
    missing = np.setdiff1d(want, have)
    if len(missing):
        raise SystemExit(f"{len(missing)} of the {len(want)} rows of varied robots' steps and moving arms are not in the recording")
    get = lambda which, k: np.array([rows[str(i)][k] for i in which], float)  # noqa: E731
    near, hands = have[c["group"][have] == g("near")], have[c["group"][have] == g("hands")]
    good = (get(near, "miss") <= 5.0) & (get(near, "yaw") <= 0.2)
    short = np.hypot(*c["rel"][near, :2].T) <= SHORT_M
    stood = np.array([i for i in hands if not math.isnan(rows[str(i)]["place"])], int)  # who fell before the hands started counts as a fall below
    if not len(stood):
        raise SystemExit("no robot was still standing when the hands started")
    values = (100.0 * good.mean(), float(stat(get(near, "miss"), "p95")), 100.0 * good[short].mean(), 100.0 * (get(stood, "place") > MOVED_CM).mean(), float(get(stood, "step").mean()),
              float(stat(get(stood, "turned"), "p95")), float(get(have, "fell").mean()))
    return dict(zip([m[0] for m in MARKS], values)) | {"steps": len(near), "short steps": int(short.sum()), "arms": len(stood), "robots": len(have)}


def judge(new: dict, old: dict | None) -> list[tuple]:
    """(label, value, the other's, limit, whether it holds; None: nothing to compare with) per mark."""
    out = []
    for label, limit, way in MARKS:
        x, y = new[label], None if old is None else old[label]
        if limit == "half":
            limit = None if y is None or math.isinf(y) else 0.5 * y
        out.append((label, x, y, limit, None if limit is None else bool(x <= limit if way == "max" else x >= limit)))
    return out


def report(c: dict, robots: dict, name: str, against: str) -> tuple[str, bool]:
    f = lambda v: "-" if v is None else "never" if math.isinf(v) else f"{v:.2f}" if abs(v) < 1 else f"{v:.1f}"  # noqa: E731
    out, held = [f"# {name}: steps at the table, varied robots", ""], []
    for sim in SIMULATORS:
        if f"{name}|{sim}" not in robots:
            out += [f"**{sim}: not recorded.**", ""]
            held.append(False)
            continue
        new, old = (numbers(c, robots[k]) if k in robots else None for k in (f"{name}|{sim}", f"{against}|{sim}"))
        rows = judge(new, old)
        held += [ok is True for *_, ok in rows]
        out += [f"## {sim}: {new['steps']} steps, {new['short steps']} of them short, {new['arms']} robots with moving arms", "", f"| | {name} | {against} | limit | |", "|---|---|---|---|---|"]
        out += [f"| {label} | {f(x)} | {f(y)} | {f(limit)} | {'pass' if ok else 'nothing to compare with' if ok is None else '**NO**'} |" for label, x, y, limit, ok in rows] + [""]
    return "\n".join([*out, "All of these marks hold." if all(held) else "**Not all of these marks hold.**"]) + "\n", all(held)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robots", type=Path, required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--against", default="BEST")
    p.add_argument("--cases", type=Path, default=WP.FILE)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    robots = json.loads(a.robots.read_text())
    if not any(k.startswith(f"{a.new}|") for k in robots):
        raise SystemExit(f"{a.robots}: no {a.new}, only {sorted(robots)}")
    words, held = report(WP.load(a.cases), robots, a.new, a.against)
    if a.out:
        a.out.write_text(words)
    print(words)
    return 0 if held else 1


if __name__ == "__main__":
    sys.exit(main())
