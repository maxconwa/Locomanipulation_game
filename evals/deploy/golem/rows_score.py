"""Score rows.py's rows of close arm goals: python -m evals.deploy.golem.rows_score --out <run.sh's output dir> [--gate evals/deploy/gate.yaml]

Beside the checks every GOLEM run shares (score.py's stack_checks), per row: every goal accepted; every goal but the last (or the one
canceled) ended "replaced by a newer goal"; the last one reached; the hand never stopped between goals; the arm node's threads and memory
did not grow; after a cancel the arms stopped. The wants are those of the session that built it (GOLEM #244). Two of the numbers below were
corrected after the first run, both against the same recording: a hand runs behind its goals (0.09 m there), so where it turns round is
taken from the hand, not from the goals; and a hand at rest is not still, the robot balances (0.01 to 0.05 m/s there), so after a cancel it
is compared with the same hand at rest before the row. Not a part of the gate."""
import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root
from evals.deploy.golem import controllers  # noqa: E402
from evals.deploy.golem import score as S  # noqa: E402

REPLACED = "replaced by a newer goal"
# m/s, over MOVE_S: a hand slower than this between two goals stands. The goals go at 0.29 m/s. Not counted: START_S after the row's start, and
# TURN_S around each moment the hand itself turns round, where it must slow down
STILL_MPS, MOVE_S, START_S, TURN_S, MOVING_M = 0.03, 0.2, 1.0, 0.25, 0.03
MORE_THREADS, MORE_MB = 2, 20.0          # from the row's first five seconds to its last five
OVER_REST_MPS, STOP_WITHIN_S, REST_S = 0.02, 0.5, 1.5   # after the cancel's sending, over the fastest of the hand's last REST_S before the row


def speeds(hands: np.ndarray, arm: str) -> np.ndarray:
    """(t, m/s) of a hand over MOVE_S, from rows.json's hands (t, left xyz, right xyz)."""
    xyz = hands[:, 1:4] if arm == "left" else hands[:, 4:7]
    t = hands[:, 0]
    back = np.searchsorted(t, t - MOVE_S)
    gone = t - t[back]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([t, np.where(gone > 0.5 * MOVE_S, np.linalg.norm(xyz - xyz[back], axis=1) / gone, np.nan)], 1)


def turning(hands: np.ndarray, arm: str) -> np.ndarray:
    """How long each sample is from the nearest moment the hand turns round along x (s)."""
    t, x = hands[:, 0], hands[:, 1 if arm == "left" else 4]
    way = x[np.minimum(np.arange(len(x)) + 5, len(x) - 1)] - x[np.maximum(np.arange(len(x)) - 5, 0)]   # over 0.4 s
    moving = np.flatnonzero(np.abs(way) > MOVING_M)   # a hand that stands and goes on the same way has not turned
    signs = np.sign(way[moving])
    k = np.flatnonzero(signs[1:] != signs[:-1])
    turns = 0.5 * (t[moving[k]] + t[moving[k + 1]])
    return np.abs(t[:, None] - turns[None]).min(1) if len(turns) else np.full(len(t), np.inf)


def judge(row: dict, hands: np.ndarray, reach_m: float) -> tuple[list, dict]:
    """([(what, ok, detail)], numbers) of a row."""
    out, goals = [], row["goals"]
    refused = [g["k"] for g in goals if not g["accepted"]]
    out.append(("every goal accepted", not refused, f"{len(goals) - len(refused)} of {len(goals)}"))
    others = [g for g in goals[:-1] if g["accepted"] and REPLACED not in (g["message"] or "")]
    out.append(("every goal but the last replaced", not others, f"{len(goals) - 1 - len(others)} of {len(goals) - 1}" + (
        f"; e.g. goal {others[0]['k']}: {others[0]['outcome']}, {(others[0]['message'] or 'no result')[:90]}" if others else "")))
    last, numbers = goals[-1], {"goals": len(goals)}
    seen = hands[(hands[:, 0] >= row["t0"]) & (hands[:, 0] <= row["t2"])]
    if row["canceled"]:
        after = [speeds(seen, a) for a in row["arms"]]
        late = [float(np.nanmax(v[v[:, 0] >= row["cancel_sent"] + STOP_WITHIN_S + MOVE_S, 1])) for v in after]
        before = hands[(hands[:, 0] >= row["t0"] - REST_S - MOVE_S) & (hands[:, 0] < row["t0"])]
        rest = [float(np.nanmax(speeds(before, a)[:, 1])) for a in row["arms"]]
        moved = max(float(np.linalg.norm(np.ptp(seen[seen[:, 0] >= row["cancel_sent"]][:, c], axis=0))) for c in ([slice(1, 4)] if row["arms"] == ["left"] else [slice(1, 4), slice(4, 7)]))
        out.append(("the arms stop after the cancel", all(v <= r + OVER_REST_MPS for v, r in zip(late, rest)), f"outcome {last['outcome']}, {(last['message'] or 'no result')[:80]}; at most {max(late):.3f} m/s from {STOP_WITHIN_S} s "
                    f"after it on, at rest before the row {max(rest):.3f}, {1e3 * moved:.0f} mm moved since it was sent"))
    else:
        took = None if last["answered"] is None else last["answered"] - last["sent"]
        out.append(("the last goal reached", last["outcome"] == S.REACHED, f"outcome {last['outcome']}, {(last['message'] or 'no result')[:110]}" + (f", after {took:.1f} s" if took else "")))
        # where the row was at each time: the goal sent last, and how far from the row's ends
        sent = np.array([g["sent"] for g in goals])
        x = np.array([g["x"] for g in goals])
        slowest, lag = [], []
        for arm in row["arms"]:
            v = speeds(seen, arm)
            keep = (v[:, 0] > row["t0"] + START_S) & (v[:, 0] < row["t1"]) & (turning(seen, arm) > TURN_S)
            slowest.append(float(np.nanmin(v[keep, 1])) if keep.any() else float("nan"))
            numbers[f"{arm}_still_share"] = float((v[keep, 1] < STILL_MPS).mean()) if keep.any() else None
            numbers[f"{arm}_speed_median"] = float(np.nanmedian(v[keep, 1])) if keep.any() else None
            hx = seen[:, 1] if arm == "left" else seen[:, 4]
            inside = (seen[:, 0] > row["t0"] + START_S) & (seen[:, 0] < row["t1"])
            lag.append(float(np.abs(hx[inside] - x[np.clip(np.searchsorted(sent, seen[inside, 0]) - 1, 0, len(x) - 1)]).max()))
            numbers[f"{arm}_travel_m"] = float(np.ptp(hx[inside]))
        numbers |= {"behind_m": max(lag), "slowest_mps": min(slowest)}
        out.append(("the hand does not stop between goals", min(slowest) >= STILL_MPS, f"slowest {min(slowest):.3f} m/s away from the turns (goals: 0.29)"))
        use = np.array(row["usage"], float)
        if len(use) >= 10:
            more = use[-5:, 1:].mean(0) - use[:5, 1:].mean(0)
            numbers |= {"threads": [float(use[:5, 1].mean()), float(use[-5:, 1].mean())], "mb": [float(use[:5, 2].mean()), float(use[-5:, 2].mean())]}
            out.append(("threads and memory do not grow", more[0] <= MORE_THREADS and more[1] <= MORE_MB,
                        f"threads {use[:5, 1].mean():.0f} to {use[-5:, 1].mean():.0f}, memory {use[:5, 2].mean():.0f} to {use[-5:, 2].mean():.0f} MB"))
        else:
            out.append(("threads and memory do not grow", False, "not measured"))
    return out, numbers


def score(out_dir: str, gate: dict) -> dict:
    ev = json.load(open(os.path.join(out_dir, "events.json")))
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
    S.stack_checks(out_dir, gate["golem"], ev["events"], ev.get("info", {}), check)
    path = os.path.join(out_dir, "rows.json")
    kept = json.load(open(path)) if os.path.isfile(path) else {"rows": [], "hands": []}
    ended = any(e["name"] == "rows_end" for e in ev["events"])
    check("every row run", ended and (kept["rows"] or os.environ.get("ROWS") == "none"), f"{len(kept['rows'])} rows" + ("" if ended else ", not to the end"))
    result = {"checks": checks, "moves": [], "invalid": [], "rows": {}, "left_out": controllers.left_out(), "steps": S.step_times(out_dir)}
    hands = np.array(kept["hands"], float).reshape(-1, 7)
    for row in kept["rows"]:
        if "t2" not in row:
            continue
        told, result["rows"][row["name"]] = judge(row, hands, kept["reach_m"])
        for what, ok, detail in told:
            check(f"{row['name']}: {what}", ok, detail)
    guard = controllers.guard_of(out_dir)
    if guard is not None:
        with open(os.path.join(out_dir, "launch.log"), errors="replace") as log:
            stops = [line for line in log if guard in line]
        check("no stop by the arm guard", not stops, f"{len(stops)} stops" if stops else "none")
    result["valid"], result["passed"] = True, all(c["pass"] for c in checks)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate", default=S.GATE)
    a = ap.parse_args()
    result = score(a.out, yaml.safe_load(open(a.gate)))
    with open(os.path.join(a.out, "score.json"), "w") as f:
        json.dump(result, f, indent=1, default=float)
    md = S.markdown(result, a.out) + "\n" + "\n".join(f"- {n}: " + ", ".join(f"{k} {v}" for k, v in r.items()) for n, r in result["rows"].items()) + "\n"
    open(os.path.join(a.out, "score.md"), "w").write(md)
    print(md)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
