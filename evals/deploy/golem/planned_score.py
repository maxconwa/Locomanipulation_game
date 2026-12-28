"""Score a run of the planned arm moves (run.sh with PART=planned): did the arms stay by the paths golem_ompl had checked?

    python -m evals.deploy.golem.planned_score --out <run.sh's output dir> [--gate evals/deploy/gate.yaml]

From measured.json (planned.py --measure: each move against its checked path) and the checks every GOLEM run shares (score.py's
stack_checks: engaged, no fault, no e-stop, one /lowcmd writer, no fall). The marks and their reasons are in gate.yaml, planned.
A move has two parts, both planned and both measured: to its start, and to its goal. The marks are for the path held fixed in the
world where the robot stood when it was planned; the same in the moving pelvis frame is shown beside it, not judged. Writes <out>/score.json and score.md as
score.py does; exit 0 when every check passes. INVALID (the gate: NOT RUN) when a cube was not in the planner's way."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root
from evals.deploy.golem import controllers  # noqa: E402
from evals.deploy.golem import score as S  # noqa: E402
from evals.deploy.golem.planned import DIRECT, MOVES  # noqa: E402

TOPPLE_S = 2.0   # s: a falling robot is not wandering
SCOPE = ("Covers the arm moves golem_skills plans, standing: to prep and staging, aimed looks, the carry before placing. NOT covered: the "
         "last approach to an object, the descent and the lift (golem_skills does not plan them), moves while walking, and contact.")


def judge(moves: list, finished: bool, wanted: int, guard_stops: int, m: dict) -> tuple[list, list]:
    """The checks and the reasons the run is invalid, for measured.json's moves, the number of parts wanted and gate.yaml's planned."""
    checks, invalid = [], []

    def check(name, bad, good):
        checks.append({"check": name, "pass": not bad, "detail": "; ".join(bad) or good})

    label = [f"{v['name']}, to its {v['role']}" + (" (the planner went straight past the cube)" if v.get("past_cube") else "") for v in moves]
    parts = sum(not v.get("past_cube") for v in moves)   # a go past the cube is one more, and judged, but for its cube
    check("every move run", [] if finished and parts == wanted else [f"{parts} of {wanted} parts, finished: {finished}"],
          f"{wanted} parts" + (f", and {len(moves) - parts} more past a cube" if len(moves) > parts else ""))
    goals = [(n, v) for n, v in zip(label, moves) if v["role"] == "goal"]
    check("every goal planned at once and reached", [
        f"{n}: " + ("no plan was asked for" if not v["plans"] else v["halt"] or (
            f"refused ({v['refusals'][0][:80]})" if v["refusals"] else "not reached") + (", then planned again" if v["again"] else ""))[:160]
        for n, v in goals if not v["plans"] or v["again"] or not v["ok"]], f"{len(goals)} goals")
    for key, mark, unit, scale, what in (("arm_off_m", "max_arm_off_m", "mm", 1e3, "arms by the checked path"),
                                         ("hand_off_m", "max_hand_off_m", "mm", 1e3, "hands by the checked path"),
                                         ("joint_off_rad", "max_joint_off_rad", "rad", 1.0, "joints by the checked path")):
        seen = [(v.get(key), n) for n, v in zip(label, moves) if v.get(key) is not None]
        most = max(seen, default=(float("nan"), "nothing measured"))
        bad = [f"{n}: {x * scale:.{0 if scale > 1 else 2}f} {unit}" for x, n in sorted(seen, reverse=True) if x > m[mark]]
        check(what, ([f"{len(bad)} of {len(seen)} over {m[mark] * scale:g} {unit}"] + bad if bad else [] if seen else ["nothing was measured"]),
              f"at most {most[0] * scale:.{0 if scale > 1 else 2}f} {unit} ({most[1]}), of {m[mark] * scale:g}")
    cubes = [(n, v) for n, v in goals if v["wants_cube"]]
    for n, v in cubes:
        why = ("no cube: the move without it had no path" if v["cube"] is None else
               None if v.get("path_room_m") is None else   # refused, which is judged above
               "the planner went straight" if v["how"].startswith(DIRECT) else
               f"its path comes within {1e3 * v['path_room_m']:.0f} mm of the cube" if v["path_room_m"] < m["min_path_cube_room_m"] else None)
        if why:
            invalid.append(f"{n}: {why}")
    check("no arm in the cube", [f"{n}: {1e3 * v['room_m']:.0f} mm" for n, v in cubes if v.get("room_m") is not None and v["room_m"] < m["min_cube_room_m"]]
          + [f"{n}: not measured" for n, v in cubes if v.get("room_m") is None], ", ".join(f"{1e3 * v['room_m']:.0f} mm" for _, v in cubes if v.get("room_m") is not None))
    if guard_stops is not None:   # None: the controller has no arm guard, which score() names
        check("no stop by the arm guard", [f"{guard_stops} stops"] if guard_stops > m["max_guard_stops"] else [], "none")
    return checks, invalid


def score(out_dir: str, gate: dict) -> dict:
    ev = json.load(open(os.path.join(out_dir, "events.json")))
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    _, t, pelvis, _, fell_t = S.stack_checks(out_dir, gate["golem"], ev["events"], ev.get("info", {}), check)
    path = os.path.join(out_dir, "measured.json")
    result = {"checks": checks, "moves": [], "invalid": [], "scope": SCOPE, "wandered": wandered(ev["events"], t, pelvis, fell_t)}
    if not os.path.isfile(path):
        check("every move run", False, "nothing was measured (see skills.log and measure.log)")
    else:
        seen = json.load(open(path))
        wanted = 2 * len(json.load(open(MOVES))["moves"])
        with open(os.path.join(out_dir, "launch.log"), errors="replace") as log:
            guard = controllers.guard_of(out_dir)
            stops = None if guard is None else sum(guard in line for line in log)
        more, result["invalid"] = judge(seen["moves"], seen["finished"], wanted, stops, gate["planned"])
        checks += more
        if stops is None and not controllers.left_out():
            result["not_checked"] = ["stops by the arm guard: this controller has none"]
        result["planned_moves"] = seen["moves"]
    result["left_out"], result["steps"] = controllers.left_out(), S.step_times(out_dir)
    result["valid"] = not result["invalid"]
    result["passed"] = result["valid"] and all(c["pass"] for c in checks)
    return result


def wandered(events: list, t, pelvis, fell_t) -> dict | None:
    """How far the pelvis got from where it stood at the first move, on the floor, until the last move, or TOPPLE_S before a fall: nothing asks
    the robot to walk. {"m": the furthest, "s": over how long}; None without the moves' marks. Reported, not judged."""
    at = {e["name"]: e.get("sim") for e in events}
    if at.get("moves_start") is None:
        return None
    end = min(v for v in (at.get("moves_end"), None if fell_t is None else fell_t - TOPPLE_S, float(t[-1])) if v is not None)
    seen = pelvis[(t >= at["moves_start"]) & (t < end), :2]
    return {"m": float(np.linalg.norm(seen - seen[0], axis=1).max()), "s": end - at["moves_start"]} if len(seen) else None


def markdown(result: dict, out_dir: str) -> str:
    """score.py's page, and a row per move."""
    lines = [S.markdown(result, out_dir), f"**{SCOPE}**", *(f"**Not checked: {n}.**" for n in result.get("not_checked", [])), "",
             *([f"Standing, the robot wandered at most {result['wandered']['m']:.2f} m in {result['wandered']['s']:.0f} s (reported, not judged).", ""] if result.get("wandered") else []),
             "Distances from the checked path: held fixed in the world (judged) / in the moving pelvis frame.", "",
             "| Planned move | arms off (mm) | hand off (mm) | joints off (rad) | torso turned (rad) | pelvis moved (mm, rad) | cube room: path, arms (mm) | plans | reached |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]

    def f(v, key, scale=1e3, digits=0):
        return "—" if v.get(key) is None else f"{v[key] * scale:.{digits}f}"
    for v in result.get("planned_moves", []):
        lines.append(f"| {v['name']}, to its {v['role']} | {f(v, 'arm_off_m')} / {f(v, 'arm_off_pelvis_m')} | {f(v, 'hand_off_m')} / {f(v, 'hand_off_pelvis_m')} | "
                     f"{f(v, 'joint_off_rad', 1, 2)} | {f(v, 'torso_turn_rad', 1, 2)} | {f(v, 'pelvis_moved_m')}, {f(v, 'pelvis_turned_rad', 1, 3)} | "
                     f"{f(v, 'path_room_m')}, {f(v, 'room_m')} | {v['plans']} ({v['how']}) | {'yes' if v['ok'] else '**no** ' + (v['halt'] or '')} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate", default=S.GATE)
    a = ap.parse_args()
    result = score(a.out, yaml.safe_load(open(a.gate)))
    with open(os.path.join(a.out, "score.json"), "w") as f:
        json.dump(result, f, indent=1, default=float)
    text = markdown(result, a.out)
    with open(os.path.join(a.out, "score.md"), "w") as f:
        f.write(text)
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
