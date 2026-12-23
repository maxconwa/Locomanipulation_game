"""The policy tests' scores and marks, the same for both simulators (the recordings of mujoco.py and isaac.py).

    python -m evals.policy_tests.score --cases cases.npz --out <base> <recording.npz> [<recording.npz> ...]

A recording is refused when it is of another case file, misses a case or misses the safety-layer data. A fall: the pelvis
leaning over 0.8 rad or under 0.55 m; in Isaac also the episode's own end (the pelvis touching something), counted apart.
A trip: a reported joint angle, speed or motor torque past GOLEM's safety-layer limits, from 0.5 s on.

Marks (MARKS): Max's. A None is a mark Max has not set: the result is then never PASS."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from evals.common import legs_metrics as lm
from evals.policy_tests import cases as K

MARKS = {  # key: (limit, "max" or "min"), or None: not set yet
    "falls": None, "trips": None,
    "walk.speed_error": (0.15, "max"), "walk.direction": (0.80, "min"), "walk.turn_error": None,
    "reach.reached": (0.75, "min"), "reach.end_error_mm": (40.0, "max"),
    "reach_walk.error_mm": (80.0, "max"), "moves.miss_cm": (25.0, "max"),
}
FALL_TILT, FALL_HEIGHT = 0.8, 0.55
TRIP_FROM_S, STRIDE_S, ARRIVE_S, END_S, REST_S, SKIP_S = 0.5, 0.7, 2.0, 0.25, 0.5, 1.5
CAUSES = ("angle", "speed", "torque")


def quat_angle(a, b):
    return 2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1))


def heading(q):
    return np.arctan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))


def score(rec: dict, c: dict) -> dict:
    n, sim = len(c["test"]), str(rec["simulator"])
    if str(rec["cases"]) != K.digest(c):
        raise SystemExit(f"{sim}: recorded on other cases ({rec['cases']}, here {K.digest(c)})")
    if not np.array_equal(rec["case"], np.arange(n)):
        raise SystemExit(f"{sim}: a trial of {len(rec['case'])} cases, not all {n}")
    q = rec["pelvis"][..., 3:].astype(float)
    lean = np.arccos(np.clip(1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2), -1, 1))
    down = (lean > FALL_TILT) | (rec["pelvis"][..., 2] < FALL_HEIGHT)
    stop, fell, other_end = c["end"].copy(), np.zeros(n, bool), np.zeros(n, bool)
    for i in range(n):
        at = np.flatnonzero(down[i, :c["end"][i]])
        ended = int(rec["fell"][i]) if rec["fell"][i] >= 0 else c["end"][i]
        first = min(at[0] if len(at) else c["end"][i], ended)
        if first < c["end"][i]:
            stop[i], fell[i], other_end[i] = first, True, not len(at)
    trips, by = np.zeros(n, bool), {}
    for i in range(n):
        t = rec["trip"][i, :stop[i]]
        if not np.isfinite(t).all() or not np.isfinite(rec["wrist"][i, :stop[i]]).all():
            raise SystemExit(f"{sim}: case {i} has no safety-layer or hand data on some steps: not scored")
        over = t[int(TRIP_FROM_S / K.DT):] > (0.0, 1.0, 1.0)
        for k in np.flatnonzero(over.any(0)):
            joint = rec["trip_joint"][i, int(TRIP_FROM_S / K.DT):stop[i], k][over[:, k]]
            for x in np.unique(joint.astype(int)):
                key = f"{CAUSES[k]} {c['joints'][x]}"
                by[key] = by.get(key, 0) + 1
            trips[i] = True
    test = lambda name: np.flatnonzero(c["test"] == K.TESTS.index(name))  # noqa: E731
    out = {"simulator": sim, "policy": str(rec["policy"]), "correction": str(rec["correction"]), "commit": str(rec["commit"]),
           "cases": str(rec["cases"]), "colliders": str(rec["colliders"]), "shapes": str(rec["shapes"]),
           "falls": int(fell.sum()), "trips": int(trips.sum()), "trips_by": by,
           "falls_only_by_isaacs_rule": int(other_end.sum()),
           "falls_per_test": {k: int(fell[test(k)].sum()) for k in K.TESTS},
           "trips_per_test": {k: int(trips[test(k)].sum()) for k in K.TESTS},
           "fallen_cases": np.flatnonzero(fell).tolist(), "tripped_cases": np.flatnonzero(trips).tolist()}

    def tracking(which, skip=0.0):
        cmd, vel, mask = [], [], []
        for i in which:
            a, b = 0, int(stop[i])
            if b <= c["on"][i]:
                continue
            cmd.append(rec["seen"][i, a:b])
            vel.append(rec["vel"][i, a:b])
            mask.append(np.arange(a, b) >= c["on"][i] + int(skip / K.DT))
        return lm.command_tracking(cmd, vel, mask, int(round(STRIDE_S / K.DT)))
    for name in ("walk", "reach_walk"):
        t, late = tracking(test(name)), tracking(test(name), SKIP_S)
        speed = np.linalg.norm(c["command"][test(name), :2], axis=1)
        out[name] = {"speed_error": t["lin_err_mean"], "speed_error_p95": t["lin_err_p95"], "turn_error": t["ang_err_mean"],
                     "turn_error_p95": t["ang_err_p95"], "direction": t["cos_mean"], "turn_sense": t["turn_sense"],
                     "after_1.5s": {"speed_error": late["lin_err_mean"], "turn_error": late["ang_err_mean"], "direction": late["cos_mean"]},
                     "cases_in_direction": int((speed >= 0.1).sum())}
    d = rec["wrist"].astype(float) - rec["target"]
    pos, rot = np.linalg.norm(d[..., :3], axis=-1), quat_angle(rec["wrist"][..., 3:].astype(float), rec["target"][..., 3:].astype(float))
    held = int(1.0 / K.DT)
    for name in ("reach", "reach_walk"):
        which, reached, ends, during = test(name), [], [], []
        for i in which:
            g, e = int(c["goal_at"][i]), int(stop[i])
            inside = ((pos[i, g:e] < 0.05) & (rot[i, g:e] < math.radians(20))).all(-1).astype(int) if e > g else np.zeros(0, int)
            run = np.convolve(inside, np.ones(held, int), "valid").max() if len(inside) >= held else 0
            reached.append(run >= held and not fell[i])
            ends.append(np.full(2, np.nan) if fell[i] else pos[i, e - int(END_S / K.DT):e].mean(0) * 1000)
            late = pos[i, g + int(ARRIVE_S / K.DT):e]
            during.append(late * 1000 if len(late) else np.zeros((0, 2)))
        reached, ends, low = np.array(reached), np.array(ends), c["goal_drop"][which] > 1e-6
        share = lambda m: float(reached[m].mean()) if m.any() else float("nan")  # noqa: E731
        out.setdefault(name, {}).update(
            reached=float(reached.mean()), reached_needs_legs=share(low), reached_standing_height=share(~low),
            goals_needing_legs=int(low.sum()), end_error_mm=float(np.nanmedian(ends)), end_error_p90_mm=float(np.nanpercentile(ends, 90)),
            error_mm=float(np.median(np.concatenate(during))), error_p90_mm=float(np.percentile(np.concatenate(during), 90)))
    from evals.mujoco.legs.get_steps import DIRECTIONS
    miss, along, which = [], [], test("moves")
    for i in which:
        if fell[i]:
            miss.append(math.inf)
            along.append(math.nan)
            continue
        a, e = rec["pelvis"][i, int(c["on"][i]) - 1].astype(float), int(c["end"][i])
        rest = rec["pelvis"][i, e - int(REST_S / K.DT):e].astype(float)
        yaw = heading(a[3:])
        step = rest[:, :2].mean(0) - a[:2]
        got = np.array([math.cos(yaw) * step[0] + math.sin(yaw) * step[1], -math.sin(yaw) * step[0] + math.cos(yaw) * step[1]])
        asked = c["command"][i, :2] * (c["off"][i] - c["on"][i]) * K.DT
        miss.append(100 * float(np.linalg.norm(got - asked)))
        along.append(float(got @ asked / (asked @ asked)) if asked @ asked > 0 else math.nan)
    miss, along, short = np.array(miss), np.array(along), np.linalg.norm(c["command"][which, :2], axis=1) * (c["off"] - c["on"])[which] * K.DT

    def order(x, p):   # not np.percentile: a fall counts as an infinite miss
        return float(np.sort(x)[max(math.ceil(p * len(x)) - 1, 0)]) if len(x) else math.nan
    walks = (short > 0) & (short <= 0.35)
    names, way = list(DIRECTIONS), c["direction"][which]
    out["moves"] = {"miss_cm": order(miss, 0.5), "miss_p95_cm": order(miss, 0.95), "walks_up_to_35cm": int(walks.sum()),
                    "miss_p95_up_to_35cm": order(miss[walks], 0.95),
                    "travelled_over_asked": {d: float(np.nanmedian(along[way == k])) for k, d in enumerate(names)
                                             if "turn" not in d and np.isfinite(along[way == k]).any()}}
    judged = {}
    for key, mark in MARKS.items():
        v = out
        for part in key.split("."):
            v = v[part]
        ok = None if mark is None else bool(np.isfinite(v) and (v <= mark[0] if mark[1] == "max" else v >= mark[0]))
        judged[key] = {"value": v, "mark": mark, "pass": ok}
    out["judged"] = judged
    got = [j["pass"] for j in judged.values()]
    out["verdict"] = "FAIL" if False in got else "MARKS MISSING" if None in got else "PASS"
    return out


LABEL = {"falls": "Falls, of 400 robots", "trips": "Robots that would trip the safety layer, of 400",
         "walk.speed_error": "Walking: speed error (m/s)", "walk.direction": "Walking: direction match",
         "walk.turn_error": "Walking: turn error (rad/s)", "reach.reached": "Hands, standing: reached (5 cm, 20 deg, 1 s)",
         "reach.end_error_mm": "Hands, standing: median end error (mm)", "reach_walk.error_mm": "Hands, walking: median error (mm)",
         "moves.miss_cm": "Short moves: median miss (cm)"}


def markdown(results: list[dict]) -> str:
    fmt = lambda v: f"{v}" if isinstance(v, int) else f"{v:.3f}" if abs(v) < 2 else f"{v:.1f}"  # noqa: E731
    head = [f"{r['simulator']}, correction {r['correction']}" for r in results]
    lines = ["# Policy tests", "", *[f"- {h}: **{r['verdict']}** ({r['policy']}, code {r['commit']})" for h, r in zip(head, results)],
             f"- cases {results[0]['cases']}", "", "| | Mark | " + " | ".join(head) + " |", "|---|---|" + "---|" * len(results)]
    for key, label in LABEL.items():
        m = MARKS[key]
        cells = [fmt(r["judged"][key]["value"]) + {True: "", False: " **FAIL**", None: ""}[r["judged"][key]["pass"]] for r in results]
        lines.append(f"| {label} | {'not set' if m is None else ('at most ' if m[1] == 'max' else 'at least ') + fmt(m[0])} | " + " | ".join(cells) + " |")
    more = [("Falls: walking / reaching / reaching while walking / short moves", lambda r: " / ".join(str(v) for v in r["falls_per_test"].values())),
            ("Trips, the same four", lambda r: " / ".join(str(v) for v in r["trips_per_test"].values())),
            ("Trips by cause and joint", lambda r: ", ".join(f"{k} {v}" for k, v in sorted(r["trips_by"].items(), key=lambda x: -x[1])[:5]) or "none"),
            ("Reached, goals at standing height", lambda r: fmt(r["reach"]["reached_standing_height"])),
            ("Reached, goals that need the legs to crouch", lambda r: f"{fmt(r['reach']['reached_needs_legs'])} of {r['reach']['goals_needing_legs']}"),
            ("Reached while walking", lambda r: fmt(r["reach_walk"]["reached"])),
            ("Speed error / direction while reaching", lambda r: f"{fmt(r['reach_walk']['speed_error'])} / {fmt(r['reach_walk']['direction'])}"),
            ("Short moves up to 35 cm: 95 % miss less than (cm)", lambda r: fmt(r["moves"]["miss_p95_up_to_35cm"])),
            ("Travelled over asked", lambda r: ", ".join(f"{k} {v:.2f}" for k, v in r["moves"]["travelled_over_asked"].items())),
            ("Colliders", lambda r: f"{r['colliders']}, {r['shapes'].split(':')[0]}")]
    lines += ["", "| Not judged | " + " | ".join(head) + " |", "|---|" + "---|" * len(results)]
    lines += [f"| {label} | " + " | ".join(f(r) for r in results) + " |" for label, f in more]
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("recordings", type=Path, nargs="+")
    a = p.parse_args()
    c = K.load(a.cases)
    results = [score(K.load(r), c) for r in a.recordings]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(results, indent=1))
    a.out.with_suffix(".md").write_text(markdown(results))
    print(markdown(results))
    return 0 if all(r["verdict"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
