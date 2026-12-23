"""One checkpoint of a run, by the rules fixed in docs/isaac_jax_parity.md ("Which checkpoints").

    python -m evals.policy_tests.pick --out <file.md> [--steps ...] -- <result_on.json> [<result_on.json> ...]

Each result is one checkpoint's on the selection cases, in both simulators with the learned arm correction on. Out: a share
of fallen robots 3 points or more above the best candidate's in either simulator. Then most of the marks Max has set, over
both simulators; ties: fewest falls, fewest trips, lowest mean of the scaled errors. A mark on falls, trips or the turn
error does not count here, also when it is set later."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

STEPS = (86400, 105600, 124800, 144000, 163200, 182400, 200016)
SELECTION = "2301ea349fc7b5db"   # cases_selection.npz: no policy is picked on the final cases
FALLS_OUT = 12   # 3 points of 400 robots
MARKS = ("walk.speed_error", "walk.direction", "reach.reached", "reach.end_error_mm", "reach_walk.error_mm", "moves.miss_cm")
SCALE = {"walk.speed_error": 0.15, "walk.direction": 0.20, "walk.turn_error": 0.15, "reach.end_error_mm": 40.0,
         "reach_walk.error_mm": 80.0, "moves.miss_cm": 25.0}


def candidate(result: list[dict]) -> dict:
    """What the rules look at, of one checkpoint's two results."""
    if sorted(r["simulator"] for r in result) != ["isaac", "mujoco"] or {r["correction"] for r in result} != {"on"}:
        raise SystemExit(f"{result[0]['policy']}: not one result per simulator with the correction on")
    scaled = [(1 - r["judged"][k]["value"] if k == "walk.direction" else r["judged"][k]["value"]) / s
              for r in result for k, s in SCALE.items()]
    return {"step": int(re.findall(r"\d+", Path(result[0]["policy"]).name)[-1]), "cases": result[0]["cases"],
            "falls": {r["simulator"]: r["falls"] for r in result}, "trips": {r["simulator"]: r["trips"] for r in result},
            "marks": sum(bool(r["judged"][k]["pass"]) for r in result for k in MARKS), "error": sum(scaled) / len(scaled)}


def check_complete(rows: list[dict], steps) -> None:
    """A candidate whose test crashed must not drop out unseen."""
    if sorted(r["step"] for r in rows) != sorted(steps):
        raise SystemExit(f"results of {sorted(r['step'] for r in rows)}, the candidates are {sorted(steps)}: no pick")
    if any(r["cases"] != SELECTION for r in rows):
        raise SystemExit(f"not all on the selection cases {SELECTION}: no pick")


def pick(rows: list[dict]) -> dict:
    """The rules: marks each row with "out", and returns the one picked."""
    if len({r["cases"] for r in rows}) != 1 or len({r["step"] for r in rows}) != len(rows):
        raise SystemExit("the candidates are not different checkpoints on the same cases")
    for r in rows:
        r["out"] = any(r["falls"][s] - min(x["falls"][s] for x in rows) >= FALLS_OUT for s in ("isaac", "mujoco"))
    left = [r for r in rows if not r["out"]]
    if not left:
        raise SystemExit("no candidate is within 3 points of the fewest falls in both simulators: the rules pick none")
    return min(left, key=lambda r: (-r["marks"], sum(r["falls"].values()), sum(r["trips"].values()), r["error"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, nargs="+", default=STEPS, help="Fewer when a run ended early: the same for both runs.")
    p.add_argument("results", type=Path, nargs="+")
    a = p.parse_args()
    rows = sorted((candidate(json.loads(f.read_text())) for f in a.results), key=lambda r: r["step"])
    check_complete(rows, a.steps)
    best = pick(rows)
    lines = [f"Picked: {best['step']} of {len(rows)} candidates, selection cases {best['cases']}", "",
             "| Checkpoint | Falls MuJoCo / Isaac | Trips MuJoCo / Isaac | Marks passed of 12 | Scaled error | |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['step']} | {r['falls']['mujoco']} / {r['falls']['isaac']} | {r['trips']['mujoco']} / {r['trips']['isaac']} | "
              f"{r['marks']} | {r['error']:.3f} | {'picked' if r is best else 'out: falls' if r['out'] else ''} |" for r in rows]
    a.out.write_text("\n".join(lines) + "\n")
    a.out.with_suffix(".step").write_text(f"{best['step']}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
