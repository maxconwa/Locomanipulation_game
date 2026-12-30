"""Navigation in numbers: how far off a robot is after 5 to 10 m, a long turn, a move of 5 to 50 cm, a turn on the spot.

    python -m evals.policy_tests.navigation draw --run <run> --export <export> --out nav.npz --seed 1 [--lag_ms 24 33]
    ... then mujoco.py / isaac.py --cases nav.npz ...
    python -m evals.policy_tests.navigation score --cases nav.npz <recording.npz> ...

The case file is cases.py's (its robots and its layout, so both simulators read it as it is) with other commands and `kind`. Every command is
constant from `on` to `off` and zero after it; where the robot should end is speed times time in the frame it started in. Nothing tells the policy
how far it has come: this is the policy alone, without a planner above it."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from evals.policy_tests import cases as K

KINDS = ("long", "turning", "short", "spot")
SHARE = {"long": 100, "turning": 80, "short": 120, "spot": 100}      # of 400
WAYS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
SETTLE_S, STOP_S, LATE_S = 2.0, 3.0, 1.5
NAV2 = (0.3, 0.2, 0.5)      # what GOLEM's Nav2 asks of the H1-2 at most: m/s ahead, m/s sideways, rad/s


def draw(run: Path, export: Path, seed: int, lag_ms=None, nav2=False) -> dict:
    """nav2: only commands within NAV2's limits, long ways of 3 to 6 m at 60 to 100 % of them."""
    c = K.build(run, export, seed)
    n, r = len(c["test"]), np.random.default_rng([seed, 77])
    kind = np.repeat(np.arange(4), [SHARE[k] for k in KINDS])
    assert len(kind) == n
    command, hold, goal_at = np.zeros((n, 3)), np.zeros(n), np.full(n, -1)
    moves = np.flatnonzero(c["test"] == K.TESTS.index("moves"))      # their hand goals lie within standing reach
    for i in range(n):
        name, j = KINDS[kind[i]], i - int((kind < kind[i]).sum())
        way, sign = np.array(WAYS[j % 8], float), 1.0 if j % 2 else -1.0
        way /= np.linalg.norm(way)
        if name == "long":
            top = 1.0 / max(abs(way[0]) / NAV2[0], abs(way[1]) / NAV2[1])
            speed = top * r.uniform(0.6, 1.0) if nav2 else r.uniform(0.3, 0.5)
            command[i, :2], hold[i] = speed * way, (r.uniform(3.0, 6.0) if nav2 else r.uniform(5.0, 10.0)) / speed
        elif name == "turning":
            command[i, 2], hold[i] = sign * r.uniform(0.2, NAV2[2] if nav2 else 1.0), 8.0
            command[i, 0] = 0.3 if j % 4 >= 2 else 0.0
        elif name == "short":
            speed = r.uniform(0.1, min(0.3, 1.0 / max(abs(way[0]) / NAV2[0], abs(way[1]) / NAV2[1])) if nav2 else 0.3)
            command[i, :2], hold[i] = speed * way, r.uniform(0.05, 0.5) / speed
        else:
            rate = r.uniform(0.2, 0.5)
            command[i, 2], hold[i] = sign * rate, math.radians(r.uniform(5.0, 110.0)) / rate
        if name in ("short", "spot"):
            goal_at[i], k = 0, moves[i % len(moves)]
            for x in ("goal_pose", "goal_q", "goal_drop"):
                c[x][i] = c[x][k]
    steps = lambda s: np.round(np.asarray(s) / K.DT).astype(int)  # noqa: E731
    on = np.full(n, int(steps(SETTLE_S)))
    off = on + np.maximum(steps(hold), 1)
    c.update(test=np.where(kind < 2, K.TESTS.index("walk"), K.TESTS.index("moves")), command=command, on=on, off=off, end=off + int(steps(STOP_S)),
             goal_at=goal_at, direction=np.full(n, -1), push_from=np.full(n, -1), push_to=np.full(n, -1), kind=kind)
    if lag_ms:
        c["imu_lag_s"] = r.uniform(lag_ms[0] / 1e3, lag_ms[1] / 1e3, n)
    return {k: np.asarray(v) for k, v in c.items()}


def roll(q):
    """deg, of quaternions (..., 4), w first; minus: leaning to the left."""
    w, x, y, z = np.moveaxis(np.asarray(q, float), -1, 0)
    return np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))


def toes(feet):
    """deg between the feet (..., 2, 7), left and right: plus with the toes apart."""
    w, x, y, z = np.moveaxis(np.asarray(feet, float)[..., 3:], -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.degrees((yaw[..., 0] - yaw[..., 1] + math.pi) % (2 * math.pi) - math.pi)


def spread(x):
    return "not measured" if not len(x) or np.isnan(x).all() else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*np.percentile(x, [50, 2.5, 97.5]))


def heading(q):
    return np.unwrap(np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)))


def score(rec: dict, c: dict) -> dict:
    if str(rec["cases"]) != K.digest(c):
        raise SystemExit(f"recorded on other cases ({rec['cases']}, here {K.digest(c)})")
    fell, kind, T = rec["fell"] >= 0, c["kind"], (c["off"] - c["on"]) * K.DT
    rows = []
    for i in range(len(kind)):
        if fell[i]:
            rows.append(None)
            continue
        a, off, end = int(c["on"][i]) - 1, int(c["off"][i]), int(c["end"][i])
        p = rec["pelvis"][i, a:end].astype(float)
        yaw = heading(p[:, 3:])
        cos, sin = math.cos(yaw[0]), math.sin(yaw[0])
        local = lambda x: np.array([cos * x[0] + sin * x[1], -sin * x[0] + cos * x[1]])  # noqa: E731
        k, rest = off - a - 1, slice(-50, None)
        late = int(LATE_S / K.DT) if T[i] > 2 * LATE_S else 0
        rows.append({"at_off": local(p[k, :2] - p[0, :2]), "yaw_off": yaw[k] - yaw[0], "rest": local(p[rest, :2].mean(0) - p[0, :2]), "yaw_rest": yaw[rest].mean() - yaw[0],
                     "rate": (yaw[k] - yaw[late]) / max((k - late) * K.DT, K.DT)})
    out, med = {"falls": int(fell.sum()), "falls_by_kind": {k: int(fell[kind == j].sum()) for j, k in enumerate(KINDS)}}, lambda x: float(np.median(x)) if len(x) else math.nan
    pick = lambda name: [i for i in np.flatnonzero(kind == KINDS.index(name)) if rows[i]]  # noqa: E731
    speed, along, side, turn, way = [], [], [], [], []
    for i in pick("long"):
        v, d = np.linalg.norm(c["command"][i, :2]), c["command"][i, :2] / np.linalg.norm(c["command"][i, :2])
        got = rows[i]["at_off"]
        along.append(got @ d / (v * T[i])); side.append(abs(got[0] * d[1] - got[1] * d[0]) / (v * T[i])); turn.append(abs(math.degrees(rows[i]["yaw_off"])) / (v * T[i]))
        speed.append(abs(np.linalg.norm(got) / T[i] - v)); way.append(tuple(np.sign(np.round(d, 6)).astype(int)))
    out["long"] = {"share_of_way": med(along), "speed_error": med(speed), "sideways_cm_per_m": 100 * med(side), "sideways_cm_per_m_p90": 100 * float(np.percentile(side, 90)),
                   "heading_deg_per_m": med(turn), "share_by_way": {str(w): med([x for x, y in zip(along, way) if y == w]) for w in sorted(set(way))}}
    for name in ("left", "right"):
        s = 1 if name == "left" else -1
        out[f"turning_{name}"] = {"share": med([rows[i]["rate"] / c["command"][i, 2] for i in pick("turning") if c["command"][i, 2] * s > 0]),
                                  "lowest": float(min([rows[i]["rate"] / c["command"][i, 2] for i in pick("turning") if c["command"][i, 2] * s > 0], default=math.nan))}
    miss = np.array([np.linalg.norm(rows[i]["rest"] - c["command"][i, :2] * T[i]) for i in pick("short")]) * 100
    out["short"] = {"miss_cm": med(miss), "miss_cm_p90": float(np.percentile(miss, 90)), "heading_deg": med([abs(math.degrees(rows[i]["yaw_rest"])) for i in pick("short")]),
                    "share_of_way": med([rows[i]["rest"] @ c["command"][i, :2] / (c["command"][i, :2] @ c["command"][i, :2] * T[i]) for i in pick("short")])}
    for name in ("left", "right"):
        s = 1 if name == "left" else -1
        which = [i for i in pick("spot") if c["command"][i, 2] * s > 0]
        asked, got = np.array([c["command"][i, 2] * T[i] for i in which]), np.array([rows[i]["yaw_rest"] for i in which])
        out[f"spot_{name}"] = {"miss_deg": med(np.abs(np.degrees(got - asked))), "share": med(got / asked), "wrong_way": int((got * asked < 0).sum()), "of": len(which),
                               "drift_cm": 100 * med([np.linalg.norm(rows[i]["rest"]) for i in which])}
    out["spot_miss_deg"] = med([abs(math.degrees(rows[i]["yaw_rest"] - c["command"][i, 2] * T[i])) for i in pick("spot")])
    # how it stands: over half a second before the first command, and 2 s after the stop
    up = np.flatnonzero(~fell)
    before, after = (lambda i: slice(int(c["on"][i]) - 50, int(c["on"][i]))), (lambda i: slice(int(c["off"][i]) + 175, int(c["off"][i]) + 225))
    for name, when in (("before", before), ("after", after)):
        out[f"roll_{name}"] = spread([roll(rec["pelvis"][i, when(i), 3:]).mean() for i in up])
        out[f"toes_{name}"] = spread([toes(rec["feet"][i, when(i)]).mean() for i in up] if "feet" in rec else [])
    return out


ROWS = (("Falls, of 400", "falls", "{}"), ("Long ways: share of the way", "long.share_of_way", "{:.2f}"), ("Long ways: speed error (m/s)", "long.speed_error", "{:.3f}"),
        ("Long ways: off sideways, cm per m (90 %)", ("long.sideways_cm_per_m", "long.sideways_cm_per_m_p90"), "{:.1f} ({:.1f})"), ("Long ways: heading off, deg per m", "long.heading_deg_per_m", "{:.1f}"),
        ("Long turns: turned / asked, left / right", ("turning_left.share", "turning_right.share"), "{:.2f} / {:.2f}"),
        ("Moves of 5 to 50 cm: miss, cm (90 %)", ("short.miss_cm", "short.miss_cm_p90"), "{:.1f} ({:.1f})"), ("Moves of 5 to 50 cm: heading off, deg", "short.heading_deg", "{:.1f}"),
        ("Turns on the spot, 5 to 110 deg: miss, deg", "spot_miss_deg", "{:.1f}"), ("... turned / asked, left / right", ("spot_left.share", "spot_right.share"), "{:.2f} / {:.2f}"),
        ("... the wrong way, left / right", ("spot_left.wrong_way", "spot_right.wrong_way"), "{} / {}"), ("... drift, cm, left / right", ("spot_left.drift_cm", "spot_right.drift_cm"), "{:.1f} / {:.1f}"),
        ("Standing, never walked: pelvis roll, deg, minus = left, median [95 %]", "roll_before", "{}"), ("... 2 s after a stop", "roll_after", "{}"),
        ("Standing, never walked: angle between the feet, deg, plus = toes apart", "toes_before", "{}"), ("... 2 s after a stop", "toes_after", "{}"))


def table(results: list[dict], names: list[str]) -> str:
    def get(r, path):
        for k in path.split("."):
            r = r[k]
        return r
    lines = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, keys, form in ROWS:
        keys = (keys,) if isinstance(keys, str) else keys
        lines.append(f"| {label} | " + " | ".join(form.format(*(get(r, k) for k in keys)) for r in results) + " |")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    d = s.add_parser("draw")
    for x in ("--run", "--export", "--out"):
        d.add_argument(x, type=Path, required=True)
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--lag_ms", type=float, nargs=2)
    d.add_argument("--nav2", action="store_true", help="Only commands that GOLEM's Nav2 gives.")
    q = s.add_parser("score")
    q.add_argument("--cases", type=Path, required=True)
    q.add_argument("--json", type=Path)
    q.add_argument("recordings", type=Path, nargs="+")
    a = p.parse_args()
    if a.do == "draw":
        if a.out.exists():
            raise SystemExit(f"{a.out} exists")
        np.savez_compressed(a.out, **draw(a.run, a.export, a.seed, a.lag_ms, a.nav2))
        print(f"{a.out}: {K.digest(K.load(a.out))}")
        return 0
    c, results = K.load(a.cases), []
    for f in a.recordings:
        results.append(score(K.load(f), c))
    print(table(results, [f.stem if len({g.stem for g in a.recordings}) > 1 else f.parent.name for f in a.recordings]))
    if a.json:
        a.json.write_text(json.dumps(dict(zip([str(f) for f in a.recordings], results)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
