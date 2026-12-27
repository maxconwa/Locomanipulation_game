"""Score a run of the planned arm moves (run.sh with PART=planned): did the arms stay by the paths golem_ompl had checked?

    python -m evals.deploy.golem.planned_score --out <run.sh's output dir> [--gate evals/deploy/gate.yaml]

From measured.json (planned.py --measure: each move against its checked path) and the checks every GOLEM run shares (score.py's
stack_checks: engaged, no fault, no e-stop, one /lowcmd writer, no fall). The marks and their reasons are in gate.yaml, planned.
A move has two parts, both planned and both measured: to its start, and to its goal. Writes <out>/score.json and score.md as
score.py does; exit 0 when every check passes. INVALID (the gate: NOT RUN) when a cube was not in the planner's way."""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root
from evals.deploy.golem import score as S  # noqa: E402

GUARD = "ARM GUARD: "   # marl_deploy_node's log line at each stop
DIRECT = "direct path"  # golem_ompl's message for a path that is a straight joint line


def judge(moves: list, finished: bool, wanted: int, guard_stops: int, m: dict) -> tuple[list, list]:
    """The checks and the reasons the run is invalid, for measured.json's moves, the number of parts wanted and gate.yaml's planned."""
    checks, invalid = [], []

    def check(name, bad, good):
        checks.append({"check": name, "pass": not bad, "detail": "; ".join(bad) or good})

    label = [f"{v['name']}, to its {v['role']}" for v in moves]
    check("every move run", [] if finished and len(moves) == wanted else [f"{len(moves)} of {wanted} parts, finished: {finished}"], f"{wanted} parts")
    goals = [(n, v) for n, v in zip(label, moves) if v["role"] == "goal"]
    check("every goal planned at once and reached", [
        f"{n}: " + (f"refused ({v['refusals'][0][:80]})" if v["refusals"] else "no plan was asked for" if not v["plans"] else
                    v["halt"] or "not reached")[:160] for n, v in goals if v["refusals"] or v["plans"] != 1 or not v["ok"]], f"{len(goals)} goals")
    for key, mark, unit, scale, what in (("arm_off_m", "max_arm_off_m", "mm", 1e3, "arms by the checked path"),
                                         ("hand_off_m", "max_hand_off_m", "mm", 1e3, "hands by the checked path"),
                                         ("joint_off_rad", "max_joint_off_rad", "rad", 1.0, "joints by the checked path")):
        seen = [(v[key], n) for n, v in zip(label, moves) if v[key] is not None]
        most = max(seen, default=(float("nan"), "nothing measured"))
        bad = [f"{n}: {x * scale:.{0 if scale > 1 else 2}f} {unit}" for x, n in sorted(seen, reverse=True) if x > m[mark]]
        check(what, ([f"{len(bad)} of {len(seen)} over {m[mark] * scale:g} {unit}"] + bad if bad else [] if seen else ["nothing was measured"]),
              f"at most {most[0] * scale:.{0 if scale > 1 else 2}f} {unit} ({most[1]}), of {m[mark] * scale:g}")
    cubes = [(n, v) for n, v in goals if v["wants_cube"]]
    for n, v in cubes:
        why = ("no cube: the move without it had no path" if v["cube"] is None else
               None if v["how"] is None or v["refusals"] else   # a refusal is judged above
               "the planner went straight" if v["how"].startswith(DIRECT) else
               f"its path comes within {1e3 * v['path_room_m']:.0f} mm of the cube" if v["path_room_m"] is not None and v["path_room_m"] < m["min_path_cube_room_m"] else None)
        if why:
            invalid.append(f"{n}: {why}")
    check("no arm in the cube", [f"{n}: {1e3 * v['room_m']:.0f} mm" for n, v in cubes if v["room_m"] is not None and v["room_m"] < m["min_cube_room_m"]]
          + [f"{n}: not measured" for n, v in cubes if v["room_m"] is None], ", ".join(f"{1e3 * v['room_m']:.0f} mm" for _, v in cubes if v["room_m"] is not None))
    check("no stop by the arm guard", [f"{guard_stops} stops"] if guard_stops > m["max_guard_stops"] else [], "none")
    return checks, invalid


def score(out_dir: str, gate: dict) -> dict:
    ev = json.load(open(os.path.join(out_dir, "events.json")))
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    S.stack_checks(out_dir, gate["golem"], ev["events"], ev.get("info", {}), check)
    path = os.path.join(out_dir, "measured.json")
    result = {"checks": checks, "moves": [], "invalid": []}
    if not os.path.isfile(path):
        check("every move run", False, "nothing was measured (see skills.log and measure.log)")
    else:
        seen = json.load(open(path))
        from evals.deploy.golem.planned import MOVES
        wanted = 2 * len(json.load(open(MOVES))["moves"])
        with open(os.path.join(out_dir, "launch.log"), errors="replace") as log:
            stops = sum(GUARD in line for line in log)
        more, result["invalid"] = judge(seen["moves"], seen["finished"], wanted, stops, gate["planned"])
        checks += more
        result["planned_moves"] = seen["moves"]
    result["valid"] = not result["invalid"]
    result["passed"] = result["valid"] and all(c["pass"] for c in checks)
    return result


def markdown(result: dict, out_dir: str) -> str:
    """score.py's page, and a row per move."""
    lines = [S.markdown(result, out_dir), "| Planned move | arms off (mm) | hand off (mm) | joints off (rad) | torso turned (rad) | cube room, path / arms (mm) | plans | reached |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]

    def f(v, scale, digits):
        return "—" if v is None else f"{v * scale:.{digits}f}"
    for v in result.get("planned_moves", []):
        lines.append(f"| {v['name']}, to its {v['role']} | {f(v['arm_off_m'], 1e3, 0)} | {f(v['hand_off_m'], 1e3, 0)} | {f(v['joint_off_rad'], 1, 2)} | "
                     f"{f(v['torso_turn_rad'], 1, 2)} | {f(v['path_room_m'], 1e3, 0)} / {f(v['room_m'], 1e3, 0)} | {v['plans']} ({v['how']}) | {'yes' if v['ok'] else '**no** ' + (v['halt'] or '')} |")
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
