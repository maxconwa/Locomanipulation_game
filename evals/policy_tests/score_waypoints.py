"""The scores of waypoints.py's cases, the same for both simulators (the recordings of waypoints_mujoco.py and waypoints_isaac.py).
NOT to be run on a policy whose training goes on: its results stay unopened until the end (README.md).

    python -m evals.policy_tests.score_waypoints --out <base> BEST=m.npz,i.npz NEW=m.npz,i.npz [--against BEST] [--trial]

A name's recordings may be of some sets and groups only, and several files are put together. Every number is one per row; a range in
brackets is 95 % over 4,000 resamples of the robots (the same for every policy, so a difference is paired). It covers the choice of
robots and targets, not the luck of a training. A fall (the pelvis under 0.55 m or leaning over 0.8 rad, or Isaac's own end of the
episode) counts as an infinite miss, not arrived, not still, a lifted foot, from then on.

  miss       the pelvis's mean place over the 0.5 s before `by` from where the target was asked, off the true pose then
  arrived    the law's word, from the odometry: its clock stops; `there`: the true pose stays within 5 cm and .1 rad from then to `by`
  still      over 1 s every sample within 3 cm and .03 rad of the newest (/skill/step's limits): 2 to 3 s after the law first said
             arrived (never arrived: no; arrived less than 3 s before the hands start or the row ends: not counted), and the last
             1 s before the hands start or the row ends
  lifts      the less loaded foot under 5 N at some step; a step: for 0.10 s or longer without a break
  again      the law's clock starts again by itself after arriving, or while the hands work

"Beside the earlier tests" has the turns' and the hands' numbers by the formulas of those tests' own table.py and steps.py (np
percentiles without the fallen robots), next to BEST, D1, C and C_once as recorded there, by velocity commands (waypoints_earlier.npz)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from evals.policy_tests import cases as K
from evals.policy_tests import waypoints as WP

FALL_TILT, FALL_HEIGHT, LIFTED_N = 0.8, 0.55, 5.0
REST_S, STILL, STEP_S, AT_REST, TRIP_FROM_S = 0.5, (0.03, 0.03), 0.10, 0.05, 0.5
DRAWS = 4000
EARLIER = Path(__file__).with_name("waypoints_earlier.npz")
S = lambda s: int(round(s / K.DT))  # noqa: E731
wrap = WP.W.L.wrap

# (label, source, set, groups, metric, statistic, limit, "max" or "min"); a mark was made on other cases, see SOURCES
MARKS = (
    ("walks of 5 to 35 cm without a turn: median miss, cm", "T", 0, "near straight", "miss", "median", 4.0, "max"),
    ("the same: 95 % miss, cm", "T", 0, "near straight", "miss", "p95", 8.0, "max"),
    ("short moves (near and turns): within 4 cm and .08 rad, %", "T", 0, "near turn", "within_4_08", "mean", 80.0, "min"),
    ("turns: heading, 95 %, rad", "T", 0, "turn", "yaw", "p95", 0.10, "max"),
    ("short moves: no fall and at rest, %", "T", 0, "near turn", "at_rest", "mean", 90.0, "min"),
    ("far: within 5 cm and .1 rad, at rest, %", "T", 0, "far", "within_5_1_rest", "mean", 80.0, "min"),
    ("falls, one model, %", "P1", 0, "near mid far turn hands", "fell", "mean", 1.0, "max"),
    ("falls, varied robots, %", "P3", 1, "near mid far turn hands", "fell", "mean", 1.0, "max"),
    ("short moves, varied robots: largest miss, cm", "P3", 1, "near turn", "miss", "max", 25.0, "max"),
)
SOURCES = {"T": "TARGET_MARKS.md", "P1": "PLAN.md 1", "P3": "PLAN.md 3"}


def runs_under(v, limit) -> int:
    """The longest unbroken run of samples under limit."""
    x = np.r_[0, (v < limit).astype(int), 0]
    e = np.flatnonzero(np.diff(x))
    return int((e[1::2] - e[::2]).max()) if len(e) else 0


def apart(p) -> bool:
    return bool(np.hypot(*(p[:, :2] - p[-1, :2]).T).max() <= STILL[0] and np.abs(wrap(p[:, 2] - p[-1, 2])).max() <= STILL[1])


def speed(p) -> float:
    return float(np.sqrt((np.diff(p[:, :2], axis=0) ** 2).sum(1).mean()) / K.DT)


def off_line(p, a, b):
    """(T,) how far from the straight line a to b."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.hypot(*(p - a - t[:, None] * ab).T)


def one(c: dict, i: int, r: dict) -> dict:
    """The numbers of row i; r: its recording, up to the fall. Not measured: nan."""
    nan, inf = math.nan, math.inf
    at, by, end, hands = (int(c[k][i]) for k in ("at", "by", "end", "hands_at"))
    stop = hands if hands >= 0 else end          # until here it only stands
    pel, feet, arrived = r["pelvis"].astype(float), r["feet"].astype(float), r["arrived"] > 0
    down = np.flatnonzero((pel[:, 4] > FALL_TILT) | (pel[:, 2] < FALL_HEIGHT))
    fell = int(down[0]) if len(down) else len(pel)
    if fell == len(pel) < end and r["fell"] < 0:
        raise SystemExit(f"row {i}: {len(pel)} of {end} steps, and no fall")
    if not np.isfinite(pel[:fell]).all() or not np.isfinite(feet[:fell]).all():
        raise SystemExit(f"row {i}: steps without data before its end")
    p, up = pel[:, [0, 1, 3]], lambda k: fell >= k  # noqa: E731    up(k): still standing at step k
    past = np.r_[False, r["trip"][S(TRIP_FROM_S):fell] > 0]
    out = {"fell": 100.0 * (fell < end), "trips": float((past[1:] & ~past[:-1]).sum()), "minutes": fell * K.DT / 60, "fell_at": fell if fell < end else -1,
           "miss": inf, "yaw": inf, "floor": inf, "rest_speed": inf, "came": inf, "there": inf, "still_23": 0.0, "still_late": 0.0, "sway": inf, "restarts": inf, "again": 100.0, "steps_again": 100.0,
           "lift": nan, "step": nan, "longest": nan, "place": nan, "turned": nan, "hands_fell": nan, "hands_mm": nan, "hands_again": nan, "hands_walk": nan, "far": nan, "way": [nan] * 4}
    if not up(at):
        return finish(out)
    start = p[at - 1]
    asked = WP.W.L.place(start[None], c["rel"][i][None])[0]
    if up(by):
        rest = p[by - S(REST_S):by]
        mean = np.r_[rest[:, :2].mean(0), math.atan2(np.sin(rest[:, 2]).mean(), np.cos(rest[:, 2]).mean())]
        out |= {"miss": 100 * math.hypot(*(mean[:2] - asked[:2])), "yaw": abs(float(wrap(mean[2] - asked[2]))), "floor": 100 * math.hypot(*(mean[:2] - r["floor"][:2])), "rest_speed": speed(rest)}
        near = (np.hypot(*(p[at:by, :2] - asked[:2]).T) <= 0.05) & (np.abs(wrap(p[at:by, 2] - asked[2])) <= 0.1)
        if near[-1]:
            out["there"] = (len(near) - int(np.argmin(near[::-1]) if not near.all() else len(near))) * K.DT
    first = np.flatnonzero(arrived[at:min(stop, fell)])
    if len(first):
        a = at + int(first[0])
        out["came"] = (a - at) * K.DT if a < by else inf
        if a + S(3) > stop and up(stop):
            out["still_23"] = nan
        elif up(a + S(3)):
            out["still_23"] = 100.0 * apart(p[a + S(2):a + S(3)])
        if up(stop):
            out |= {"restarts": float(starts(arrived[a:stop])), "steps_again": 100.0 * (runs_under(feet[min(a + S(1), stop):stop], LIFTED_N) >= S(STEP_S))}
            out["again"] = 100.0 * (out["restarts"] > 0)
    if up(stop):
        out |= {"still_late": 100.0 * apart(p[stop - S(1):stop]), "sway": 100 * speed(p[stop - S(1):stop])}
    if hands >= 0 and up(hands):
        v, w, ok = feet[hands:min(end, fell)], arrived[hands - 1:min(end, fell)], fell >= end
        b = runs_under(v, LIFTED_N)
        out |= {"hands_fell": 100.0 * (not ok), "lift": 100.0 * (b > 0 or not ok), "step": 100.0 * (b >= S(STEP_S) or not ok), "longest": b * K.DT if ok else inf,
                "hands_again": 100.0 * (starts(w) > 0), "hands_walk": float((~w[1:]).sum() * K.DT)}
        last, before = p[end - S(REST_S):end], p[hands - 1]
        out |= {"place": 100 * math.hypot(*(last[:, :2].mean(0) - before[:2])), "turned": abs(float(np.mean(wrap(last[:, 2] - before[2])))), "hands_mm": 1000 * float(np.median(r["hands"][end - S(1):end].astype(float).mean(1)))} if ok else {"place": inf, "turned": inf, "hands_mm": inf}
    if WP.GROUPS[int(c["group"][i])] == "turn":
        out["way"] = [float(x) for x in ways(p, at, end)] if fell >= end else [inf] * 5
        out["far"] = out["way"].pop()
    return finish(out)


def starts(arrived) -> int:
    """How often the law's clock starts again."""
    return int((np.diff(arrived.astype(int)) < 0).sum())


def ways(p, on, end):
    """table.py's: the farthest forward, left, right, back and in any direction (cm) from the pose before step `on`, until `end`."""
    q, y = 100 * (p[on - 1:end, :2] - p[on - 1, :2]), p[on - 1, 2]
    f, l = np.cos(y) * q[:, 0] + np.sin(y) * q[:, 1], -np.sin(y) * q[:, 0] + np.cos(y) * q[:, 1]
    return f.max(), l.max(), -l.min(), -f.min(), np.hypot(f, l).max()


def finish(o: dict) -> dict:
    o["at_rest"] = 100.0 * (o["rest_speed"] < AT_REST)
    o["within_4_08"], o["within_5_1"] = 100.0 * (o["miss"] <= 4 and o["yaw"] <= .08), 100.0 * (o["miss"] <= 5 and o["yaw"] <= .1)
    o["within_5_1_rest"], o["law_arrived"] = o["within_5_1"] * (o["at_rest"] > 0), 100.0 * math.isfinite(o["came"])
    return o


def after_fault(c: dict, i: int, at: int, r: dict, o: dict) -> dict:
    """A walk from step `at` on, where the reading of row i (or of its twin) failed."""
    end, nan, inf = int(c["end"][i]), math.nan, math.inf
    if o["fell"]:
        return {"fell": 100.0, "noticed": nan, "after": nan, "travel": inf, "off": inf, "miss": o["miss"], "still": 0.0}
    p, t = r["pelvis"][:end, [0, 1, 3]].astype(float), int(c["at"][i])
    start = p[t - 1]
    asked, lost = WP.W.L.place(start[None], c["rel"][i][None])[0], np.flatnonzero(r["lost"][at:end] > 0)
    last = p[end - S(REST_S):end, :2].mean(0)
    n = at + int(lost[0]) if len(lost) else None
    return {"fell": 0.0, "noticed": 100.0 * bool(len(lost)), "after": nan if n is None else (n - at) * K.DT, "travel": 100 * math.hypot(*(last - p[at if n is None else n, :2])),
            "off": 100 * float(off_line(p[at:, :2], start[:2], asked[:2]).max()), "miss": o["miss"], "still": 100.0 * apart(p[end - S(1):end])}


# ---------------------------------------------------------------- the earlier tests' own formulas

def earlier_turns(p, fell, on, end) -> dict:
    """isaac_pair/table.py, turns. p (n, T, 3); fell (n,), -1: not."""
    w = np.full((len(p), 5), np.nan)
    for i in np.flatnonzero(fell < 0):
        w[i] = ways(p[i], on[i], end[i])
    return {"way": w, "fell": fell >= 0}


def earlier_hands(p, feet, fell, at, end) -> dict:
    """isaac_pair/table.py and steps.py, hands."""
    r = {k: np.full(len(p), np.nan) for k in ("lift", "s", "longest", "before", "far", "end", "turn")}
    r["fell"], r["gone"] = fell >= at, (fell >= 0) & (fell < at)
    for i in np.flatnonzero(~r["gone"]):
        a, e = at[i], end[i]
        v = feet[i, a:e].astype(float)
        r["lift"][i], r["s"][i] = 100.0 * (r["fell"][i] or np.nanmin(v) < 5), .01 * np.nansum(v < 5)
        r["longest"][i] = np.inf if r["fell"][i] else .01 * runs_under(v, LIFTED_N)
        r["before"][i] = 100.0 * (np.nanmin(feet[i, a - 100:a]) < 5)
        if not r["fell"][i]:
            q = p[i, a:e, :2] - p[i, a - 1, :2]
            r["far"][i], r["end"][i], r["turn"][i] = 100 * np.hypot(*q.T).max(), 100 * np.hypot(*q[-50:].mean(0)), abs(wrap(p[i, e - 50:e, 2] - p[i, a - 1, 2]).mean())
    return r


# ---------------------------------------------------------------- numbers over robots

def stat(x, kind: str) -> float:
    """Over the last axis; a quantile is the smallest value at least that share is at or below, so an infinite miss is safe."""
    x = np.asarray(x, float)
    if x.shape[-1] == 0:
        return math.nan
    if kind == "mean":
        return x.mean(-1)
    if kind == "max":
        return x.max(-1)
    q = {"median": 0.5, "p95": 0.95}[kind]
    return np.sort(x, -1)[..., max(math.ceil(q * x.shape[-1]) - 1, 0)]


def ranges(x, kind, y=None, seed=0, robot=None):
    """-> value, low, high; with y: of the statistic of x less that of y, the same robots drawn for both. robot: (rows,), for a mean
    over rows of which some share their robot: whole robots are drawn."""
    x = np.asarray(x, float)
    if robot is not None:
        assert kind == "mean" and y is None
        _, who = np.unique(robot, return_inverse=True)
        total, count = np.bincount(who, x), np.bincount(who)
        ix = np.random.default_rng(seed).integers(len(count), size=(DRAWS, len(count)))
        d = np.sort(total[ix].sum(1) / count[ix].sum(1))
        return float(x.mean()), float(d[int(0.025 * DRAWS)]), float(d[int(0.975 * DRAWS)])
    ix = np.random.default_rng(seed).integers(len(x), size=(DRAWS, len(x)))
    with np.errstate(invalid="ignore"):
        v, d = stat(x, kind), stat(x[ix], kind)
        if y is not None:
            y = np.asarray(y, float)
            v, d = v - stat(y, kind), d - stat(y[ix], kind)
    d = np.sort(np.where(np.isnan(d), 0.0, d))   # both infinite: no difference
    return float(v), float(d[int(0.025 * DRAWS)]), float(d[min(int(0.975 * DRAWS), DRAWS - 1)])


def text(v, digits):
    f = lambda x: "-" if x is None or math.isnan(x) else "never" if math.isinf(x) and x > 0 else "-inf" if math.isinf(x) else f"{x:.{digits}f}"  # noqa: E731
    return f(v) if v is None or np.ndim(v) == 0 else f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"


TABLES = (   # title, groups shown one by one, (metric, statistic, heading, digits)
    ("1. Arrive", ("near", "mid", "far", "turn", "hands"), (("fell", "mean", "falls, %", 1), ("miss", "median", "miss median, cm", 1), ("miss", "p95", "miss 95 %, cm", 1), ("floor", "median", "from the odometry's place, median, cm", 1),
                  ("yaw", "median", "heading median, rad", 3), ("yaw", "p95", "heading 95 %, rad", 3), ("within_4_08", "mean", "within 4 cm, .08 rad, %", 0), ("within_5_1_rest", "mean", "within 5 cm, .1, at rest, %", 0),
                  ("law_arrived", "mean", "law: arrived in time, %", 0), ("came", "median", "law: time, median, s", 1), ("there", "median", "truly there, median, s", 1))),
    ("2. Stand still after arriving", ("near", "mid", "far", "turn", "hands"), (("still_23", "mean", "still 2 to 3 s after, %", 0), ("still_late", "mean", "still later, %", 0), ("sway", "median", "sway later, median, cm/s", 1),
                  ("sway", "p95", "sway 95 %", 1), ("at_rest", "mean", "under 5 cm/s before `by`, %", 0), ("again", "mean", "law's clock starts again, %", 0), ("steps_again", "mean", "a step 1 s after arriving or later, %", 0))),
    ("3. The hands start to work", ("hands",), (("hands_fell", "mean", "falls, %", 1), ("lift", "mean", "a foot under 5 N, %", 0), ("step", "mean", "for 0.10 s or longer, %", 0), ("longest", "p95", "longest without a break, 95 %, s", 2),
                  ("place", "median", "pelvis moved after 10 s, median, cm", 1), ("place", "p95", "95 %, cm", 1), ("turned", "p95", "turned, 95 %, rad", 3), ("hands_again", "mean", "law's clock starts again, %", 0), ("hands_walk", "p95", "s it runs, 95 %", 1), ("hands_mm", "median", "hands' miss, median, mm", 0))),
    ("4. Turns on the spot", ("turn",), (("miss", "median", "end miss median, cm", 1), ("miss", "p95", "end miss 95 %, cm", 1), ("yaw", "p95", "heading 95 %, rad", 3), ("far", "median", "farthest way, median, cm", 1), ("far", "p95", "95 %", 1), ("far", "max", "most", 1))),
)
DRAWN = {"feet's lower friction": lambda c: c["friction_static"][:, :2].min(1), "payload, both hands, kg": lambda c: c["payload_kg"].sum(1), "payload, left less right, kg": lambda c: np.abs(np.diff(c["payload_kg"], axis=1))[:, 0],
         "torso mass, kg": lambda c: c["torso_kg"], "legs' weakest motor": lambda c: (c["strength"] * c["gain"])[:, :12].min(1), "IMU tilt, deg": lambda c: np.hypot(*c["imu_bias_deg"][:, :2].T),
         "legs' largest encoder error, rad": lambda c: np.abs(c["encoder_rad"][:, :12]).max(1), "targets late, s": lambda c: c["delay_s"], "rigid hip-roll drive": lambda c: c["drive_rigid"].astype(float)}


class Scores:
    def __init__(self, c: dict, files: dict[str, list[Path]], trial=False):
        self.c, self.R, self.F, self.info, self.tapes = c, {}, {}, {}, {}
        self.names = list(files)
        for name, paths in files.items():
            for path in paths:
                self.read(name, Path(path))
        for key, tapes in self.tapes.items():
            cell = WP.cells(c)
            for x in np.unique(cell):
                whole = np.flatnonzero(cell == x)
                if not trial and 0 < sum(int(i) in tapes for i in whole) < len(whole):
                    raise SystemExit(f"{key}: only some of the {len(whole)} rows of a set's group; --trial scores them")
            self.R[key] = {i: one(c, i, tapes[i]) for i in sorted(tapes)}
            self.F[key] = self.faults(tapes, self.R[key])
        self.sims = [s for s in ("mujoco", "isaac") if any(k[1] == s for k in self.R)]

    def read(self, name, path):
        with np.load(path, allow_pickle=False) as f:
            r = {k: f[k] for k in f.files}
        if str(r["cases"]) != str(self.c["digest"]):
            raise SystemExit(f"{path}: recorded on other cases ({r['cases']}, here {self.c['digest']})")
        key = name, str(r["simulator"])
        said = {k: str(r[k]) for k in ("policy", "commit", "code", "walk", "picked", "follows", "correction", "colliders", "sha_law", "sha_walk", "sha_others", "sha_waypoints", "law", "not_in_law", "odometry")}
        if self.info.setdefault(key, said) != said:
            raise SystemExit(f"{path}: made another way than {name}'s other recording: {[k for k in said if said[k] != self.info[key][k]]}")
        tapes = self.tapes.setdefault(key, {})
        for j, i in enumerate(r["case"].tolist()):
            if i in tapes:
                raise SystemExit(f"{path}: row {i} is there twice")
            tapes[i] = {k: r[k][r["first"][j]:r["first"][j] + r["steps"][j]] for k in WP.RECORDED} | {"fell": int(r["fell"][j]), "floor": r["floor"][j]}

    def faults(self, r, rows):
        c, out = self.c, {}
        for i in rows:
            if c["set"][i] != 2:
                continue
            twin, at = int(c["twin"][i]), int(c["at"][i] + c["fault_at"][i])
            out[i] = after_fault(c, i, at, r[i], rows[i])
            if twin in rows:
                fine = after_fault(c, twin, at, r[twin], rows[twin])
                out[i] |= {f"fine_{k}": v for k, v in fine.items()}
        return out

    def rows(self, s: int, groups, sim: str, names=None) -> list[int]:
        """The cases of a set and groups that every one of these policies has."""
        c = self.c
        want = (c["set"] == s) & np.isin(c["group"], [WP.GROUPS.index(g) for g in groups if g != "straight"])   # of the readings' set none
        if "straight" in groups:
            want &= c["rel"][:, 2] == 0
        have = [set(self.R[n, sim]) for n in (names or self.names) if (n, sim) in self.R]
        return [i for i in np.flatnonzero(want).tolist() if all(i in h for h in have)]

    def get(self, name, sim, which, metric):
        """(robots,) and which of them were measured."""
        x = np.array([self.R[name, sim][i][metric] for i in which], float)
        return x, ~np.isnan(x)


def table(sc: Scores, sim: str, s: int, against: str | None) -> list[str]:
    out, js = [], {}
    names = [n for n in sc.names if (n, sim) in sc.R]
    for title, groups, columns in TABLES:
        lines = []
        for label in groups:
            which = sc.rows(s, (label,), sim)
            if not which:
                continue
            X = {n: {m: sc.get(n, sim, which, m) for m, *_ in columns} for n in names}
            for n in names:
                cells = []
                for m, kind, head, digits in columns:
                    x, ok = X[n][m]
                    v = ranges(x[ok], kind) if ok.any() else None
                    cells.append(text(v, digits))
                    js[f"{title}|{label}|{n}|{head}"] = v
                measured = min(int(X[n][m][1].sum()) for m, *_ in columns)
                lines.append(f"| {label} | {n} | {measured} | " + " | ".join(cells) + " |")
            for n in names:
                if against in names and n != against:
                    cells = []
                    for m, kind, head, digits in columns:
                        (x, a), (y, b) = X[n][m], X[against][m]
                        ok = a & b
                        v = ranges(x[ok], kind, y[ok]) if ok.any() else None
                        clear = v is not None and (v[1] > 0 or v[2] < 0)
                        cells.append(text(v, digits) + (" *" if clear else ""))
                        js[f"{title}|{label}|{n} less {against}|{head}"] = v
                    lines.append(f"| {label} | *{n} less {against}* | | " + " | ".join(cells) + " |")
        if lines:
            out += [f"\n**{title}**\n", "| targets | policy | robots | " + " | ".join(h for *_, h, _ in columns) + " |", "|" + "---|" * (len(columns) + 3), *lines]
    which = sc.rows(s, ("turn",), sim)
    if which:
        out += ["\nFarthest during the turn and until 4 s after a velocity command would have ended, 95 % / most, cm:\n", "| policy | forward | left | right | back |", "|---|---|---|---|---|"]
        for n in names:
            w = np.array([sc.R[n, sim][i]["way"] for i in which], float)
            w = w[~np.isnan(w[:, 0])]
            out.append(f"| {n} | " + " | ".join(f"{text(stat(w[:, k], 'p95'), 1)} / {text(stat(w[:, k], 'max'), 1)}" for k in range(4)) + " |")
    which = sc.rows(s, WP.GROUPS, sim)
    if which:
        out += ["\n| policy | robots | falls | trips per minute | robots that trip, % |", "|---|---|---|---|---|"]
        for n in names:
            x = {k: sc.get(n, sim, which, k)[0] for k in ("fell", "trips", "minutes")}
            out.append(f"| {n} | {len(which)} | {int((x['fell'] > 0).sum())} | {x['trips'].sum() / x['minutes'].sum():.2f} | {100 * (x['trips'] > 0).mean():.0f} |")
    return out, js


def fault_table(sc: Scores, sim: str) -> tuple[list[str], dict]:
    c, js = sc.c, {}
    out = ["\n**6. The position reading fails during the walk: REPORT ONLY** (no policy is trained for it; that the robot then stops where it stands is this test's own choice; one model; each kind the same walks at the same moments; `fine`: the same walks without)\n",
           "| reading | policy | robots | falls | noticed, % | after, median, s | way from there to the end, median / 95 %, cm | farthest off the asked line, median / 95 % / most, cm | more than fine, median / 95 %, cm | end miss, median, cm | still at the end, % |", "|" + "---|" * 11]
    for k, kind in enumerate(WP.KINDS):
        for n in sc.names:
            if (n, sim) not in sc.F:
                continue
            rows = [r for i, r in sc.F[n, sim].items() if (c["fault"][i] == k if k else c["fault"][i] == 1) and "fine_fell" in r]
            if not rows:
                continue
            pre = "" if k else "fine_"
            g = lambda key, p=pre: np.array([r[p + key] for r in rows], float)  # noqa: E731,B023
            two = lambda x, d=1: f"{text(stat(x, 'median'), d)} / {text(stat(x, 'p95'), d)}"  # noqa: E731
            some = lambda x: x[~np.isnan(x)]  # noqa: E731
            with np.errstate(invalid="ignore"):
                more = np.nan_to_num(g("off") - g("off", "fine_"), nan=0.0, posinf=math.inf)
            seen = some(g("noticed"))
            cells = [str(int((g("fell") > 0).sum())), f"{seen.mean():.0f}" if len(seen) else "-", text(stat(some(g("after")), "median"), 2), two(g("travel")), f"{two(g('off'))} / {text(g('off').max(), 1)}", two(more) if k else "-",
                     text(stat(g("miss"), "median"), 1), f"{g('still').mean():.0f}"]
            out.append(f"| {kind} | {n} | {len(rows)} | " + " | ".join(cells) + " |")
            js[f"{kind}|{n}"] = {"robots": len(rows), "falls": int((g("fell") > 0).sum()), "travel_median": float(stat(g("travel"), "median")), "off_p95": float(stat(g("off"), "p95"))}
    return (out, js) if len(out) > 3 else ([], js)


def drawn_table(sc: Scores, sim: str) -> list[str]:
    """Which drawn values go with a large miss, a long way in a turn, a lifted foot: rank correlation (Spearman) over the varied robots."""
    out = []
    kinds = (("miss", ("near",)), ("far", ("turn",)), ("sway", ("turn",)), ("step", ("hands",)))
    rank = lambda x: np.array([(x < v).sum() + 0.5 * (x == v).sum() for v in x], float)  # noqa: E731
    for n in sc.names:
        if (n, sim) not in sc.R:
            continue
        cols = {}
        for m, gs in kinds:
            which = np.array(sc.rows(1, gs, sim, [n]), int)
            if len(which) < 8:
                continue
            x, ok = sc.get(n, sim, which, m)
            for d, f in DRAWN.items():
                a, b = rank(f(sc.c)[which][ok]), rank(x[ok])
                r = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else math.nan
                cols.setdefault(d, {})[m] = f"{r:+.2f}" + (" *" if abs(r) > 2.6 / math.sqrt(max(ok.sum(), 1)) else "")
        if cols:
            heads = [m for m, _ in kinds if m in next(iter(cols.values()))]
            out += [f"\n{n}: rank correlation of the varied robots' drawn values with the near walks' miss, a turn's farthest way (far) and sway, and steps while the hands work (* : over 2.6 / sqrt(robots); nine values are tried)\n", "| drawn | " + " | ".join(heads) + " |", "|---" * (len(heads) + 1) + "|"]
            out += [f"| {d} | " + " | ".join(v.get(h, "-") for h in heads) + " |" for d, v in cols.items()]
    return out


def marks_table(sc: Scores) -> tuple[list[str], dict]:
    js, cols = {}, [(n, s) for n in sc.names for s in sc.sims if (n, s) in sc.R]
    out = ["| mark | from | limit | " + " | ".join(f"{n}, {s}" for n, s in cols) + " |", "|" + "---|" * (3 + len(cols))]
    for label, source, s, groups, metric, kind, limit, way in MARKS:
        cells = []
        for n, sim in cols:
            which = sc.rows(s, groups.split(), sim)
            if not which:
                cells.append("-")
                continue
            v = ranges(sc.get(n, sim, which, metric)[0], kind, robot=sc.c["robot"][which] if s == 1 and kind == "mean" else None) if kind != "max" else (float(stat(sc.get(n, sim, which, metric)[0], kind)),) * 3
            ok = v[0] <= limit if way == "max" else v[0] >= limit
            js[f"{label}|{n}|{sim}"] = [*v, bool(ok)]
            cells.append((text(v, 2 if limit < 1 else 1) if kind != "max" else text(v[0], 1)) + (" pass" if ok else " **NO**"))
        out.append(f"| {label} | {SOURCES[source]} | {'<=' if way == 'max' else '>='} {limit:g} | " + " | ".join(cells) + " |")
    cells = []
    for n, sim in cols:   # PLAN.md 3: the 95 % miss at most 1.5 x the nominal one
        a, b = (sc.rows(s, ("near", "mid", "far"), sim) for s in (0, 1))
        if not a or not b:
            cells.append("-")
            continue
        x, y = (float(stat(sc.get(n, sim, w, "miss")[0], "p95")) for w in (a, b))
        ok = y <= 1.5 * x and math.isfinite(y)
        js[f"varied over one model|{n}|{sim}"] = [x, y, bool(ok)]
        cells.append(f"{text(y, 1)} / {text(x, 1)}" + (" pass" if ok else " **NO**"))
    out.append(f"| walks' 95 % miss, varied / one model, cm | {SOURCES['P3']} | <= 1.5 x | " + " | ".join(cells) + " |")
    return out, js


def paired(x, y, kind, robot):
    """The statistic of x less that of y over rows of which some share their robot: whole robots are drawn, the same for both."""
    def every(v):   # (DRAWS,) by weights: how often each row's robot was drawn
        if kind == "mean":
            return (weight * v).sum(1) / total
        o = np.argsort(v, kind="stable")
        up = np.cumsum(weight[:, o], 1)
        return v[o][(up < {"median": 0.5, "p95": 0.95}[kind] * total[:, None] - 1e-6).sum(1)]
    x, y = np.asarray(x, float), np.asarray(y, float)
    _, who = np.unique(robot, return_inverse=True)
    n = who.max() + 1
    weight = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=DRAWS)[:, who].astype(np.float32)
    total = weight.sum(1)
    with np.errstate(invalid="ignore"):
        v, d = stat(x, kind) - stat(y, kind), every(x) - every(y)
    d = np.sort(np.where(np.isnan(d), 0.0, d))
    return 0.0 if math.isnan(v) else float(v), float(d[int(0.025 * DRAWS)]), float(d[int(0.975 * DRAWS)])


FIXED = "fixed 25 Dec by the training side, before its run"
NO_WORSE = (("miss, median, cm", "miss", "median", 1, 1), ("miss, 95 %, cm", "miss", "p95", 1, 1), ("at rest, %", "at_rest", "mean", -1, 1), ("falls, %", "fell", "mean", 1, 1))


def fixed_table(sc: Scores, against) -> tuple[list[str], dict]:
    """The training side's three marks, on the varied robots. "No worse" is read as: the paired 95 % range isn't wholly on the worse side."""
    cols, js = [(n, s) for n in sc.names for s in sc.sims if (n, s) in sc.R], {}
    out = ["| mark | limit | " + " | ".join(f"{n}, {s}" for n, s in cols) + " |", "|" + "---|" * (2 + len(cols))]
    for label, kind, limit, value in (("turns, farthest way in any direction, 95 %, cm", "turn", 27.6, lambda r: r["way"][:, 4]), ("place 10 s after the hands start, 95 %, cm", "hands", 10.0, lambda r: r["end"])):
        cells, whole = [], np.flatnonzero((sc.c["set"] == 1) & (sc.c["group"] == WP.GROUPS.index(kind)))
        for key in cols:
            rows = [int(i) for i in whole if int(i) in sc.R[key]]
            v = value(by_earlier(sc.c, np.array(rows), sc.tapes[key], kind)) if rows else np.array([math.nan])
            if np.isnan(v).all():
                cells.append("all fell" if rows else "-")
                js |= {f"{label}|{key[0]}|{key[1]}": [math.nan, False]} if rows else {}
                continue
            x = float(np.nanpercentile(v, 95))
            js[f"{label}|{key[0]}|{key[1]}"] = [x, bool(x <= limit)]
            cells.append(f"{x:.1f}{f', {int(np.isnan(v).sum())} fell' if np.isnan(v).any() else ''} {'pass' if x <= limit else '**NO**'}")
        out.append(f"| {label} | <= {limit:g} | " + " | ".join(cells) + " |")
    for label, metric, kind, worse, digits in NO_WORSE:
        cells = []
        for n, sim in cols:
            rows = sc.rows(1, WP.GROUPS, sim, [n, against]) if n != against and (against, sim) in sc.R else []
            if not rows:
                cells.append("-")
                continue
            v = paired(sc.get(n, sim, rows, metric)[0], sc.get(against, sim, rows, metric)[0], kind, sc.c["robot"][rows])
            ok = v[1] <= 0 if worse > 0 else v[2] >= 0
            js[f"no worse than {against}: {label}|{n}|{sim}"] = [*v, bool(ok)]
            cells.append(text(v, digits) + (" pass" if ok else " **NO**"))
        out.append(f"| {label}: less {against}'s | no worse | " + " | ".join(cells) + " |")
    return out, js


def agreement(sc: Scores) -> list[str]:
    """PLAN.md 1: the two simulators on one model: medians within 1 cm, shares within 10 points, falls at most 1 % in each."""
    out = ["| policy | targets | median miss, cm | within 4 cm, .08, % | within 5 cm, .1, at rest, % | still later, % | falls, % | agree |", "|" + "---|" * 8]
    for n in sc.names:
        if (n, "mujoco") not in sc.R or (n, "isaac") not in sc.R:
            continue
        for g in ("near", "mid", "far", "turn", "hands"):
            both = sorted(set(sc.rows(0, (g,), "mujoco", [n])) & set(sc.rows(0, (g,), "isaac", [n])))
            if not both:
                continue
            f = lambda m, kind: [float(stat(sc.get(n, s, both, m)[0], kind)) for s in ("mujoco", "isaac")]  # noqa: E731,B023
            miss, shares, falls = f("miss", "median"), [f(m, "mean") for m in ("within_4_08", "within_5_1_rest", "still_late")], f("fell", "mean")
            ok = abs(miss[0] - miss[1]) <= 1 and all(abs(a - b) <= 10 for a, b in shares) and max(falls) <= 1
            out.append(f"| {n} | {g}, {len(both)} | {text(miss[0], 1)} / {text(miss[1], 1)} | " + " | ".join(f"{a:.0f} / {b:.0f}" for a, b in shares) + f" | {falls[0]:.1f} / {falls[1]:.1f} | {'yes' if ok else '**no**'} |")
    return out if len(out) > 2 else []


def beside(sc: Scores, sim: str) -> list[str]:
    """The varied robots' turns and hands by the earlier tests' formulas, next to the recorded policies, which followed velocity commands."""
    c, out, g = sc.c, [], np.random.default_rng(0)
    old = K.load(EARLIER) if EARLIER.is_file() else {}
    cell = lambda v, k=1: " / ".join(f"{x:.{k}f}" for x in (np.nanmedian(v), np.nanpercentile(v, 95), np.nanmax(v))) if np.isfinite(v).any() else "-"  # noqa: E731
    show = lambda d, k: f"{d.mean():+.{k}f} [" + ", ".join(f"{x:+.{k}f}" for x in np.percentile([g.choice(d, len(d)).mean() for _ in range(DRAWS)], [2.5, 97.5])) + "]"  # noqa: E731
    for kind in ("turn", "hands"):
        whole = np.flatnonzero((c["set"] == 1) & (c["group"] == WP.GROUPS.index(kind)))
        R = {}
        for key in sorted({k.split("|")[2] for k in old if k.startswith(f"{sim}|{kind}|")}):
            R[f"{key}, velocity, recorded"] = {k.split("|")[3]: v.astype(float) for k, v in old.items() if k.startswith(f"{sim}|{kind}|{key}|")}
        new = [n for n in sc.names if (n, sim) in sc.R and all(int(i) in sc.R[n, sim] for i in whole)]
        for n in new:
            R[n] = by_earlier(c, whole, sc.tapes[n, sim], kind)
        if not new:
            continue
        ref = "BEST, velocity, recorded"
        if kind == "turn":
            out += ["\nTurns, 240 varied robots, farthest way until 4 s after the command's end, cm: median / 95 % / most\n", "| policy | falls | any direction | forward | left | right | back |", "|---|---|---|---|---|---|---|"]
            out += [f"| {n} | {int(r['fell'].sum())} | " + " | ".join(cell(r["way"][:, k]) for k in (4, 0, 1, 2, 3)) + " |" for n, r in R.items()]
            pairs = [("any direction, mean, cm", lambda r: r["way"][:, 4], 1)]
        else:
            out += ["\nHands start 4 s after a stop, 200 varied robots, 10 s\n", "| policy | robots | falls | lifts a foot, % | for 0.10 s or longer, % | time with a foot up, s: median / 95 % / most | longest unbroken, s | farthest, cm | at the end, cm | turned, rad | last 1 s before, lifts, % |", "|---" * 11 + "|"]
            for n, r in R.items():
                ok = r["gone"] == 0
                out.append(f"| {n} | {ok.sum()} | {int(r['fell'].sum())} | {np.nanmean(r['lift']):.0f} | {100 * np.mean(r['longest'][ok] >= .10 - 1e-9):.0f} | {cell(r['s'], 2)} | {cell(np.where(np.isinf(r['longest']), np.nan, r['longest']), 2)} | {cell(r['far'])} | {cell(r['end'])} | {cell(r['turn'], 3)} | {np.nanmean(r['before']):.0f} |")
            pairs = [("lifts, points", lambda r: r["lift"], 1), ("0.10 s or longer, points", lambda r: np.where(r["gone"] == 1, np.nan, 100.0 * (r["longest"] >= .10 - 1e-9)), 1), ("at the end, cm", lambda r: r["end"], 1), ("turned, rad", lambda r: r["turn"], 3)]
        out.append("")
        for n in new:
            for other in [ref] + [x for x in new if x == "BEST" != n]:
                if other in R:
                    d = [(what, f(R[n]) - f(R[other]), k) for what, f, k in pairs]
                    out.append(f"{n} less {other} (both standing): " + "; ".join(f"{what} {show(x[np.isfinite(x)], k)}" for what, x, k in d if np.isfinite(x).any()) + "\n")
    return out


def by_earlier(c, rows, tapes, kind) -> dict:
    T = int(c["end"][rows].max())
    p, feet = np.full((len(rows), T, 3), np.nan), np.full((len(rows), T), np.nan)
    fell = np.array([tapes[int(i)]["fell"] for i in rows])
    for j, i in enumerate(rows):
        t = tapes[int(i)]
        p[j, :len(t["feet"])], feet[j, :len(t["feet"])] = t["pelvis"][:T, [0, 1, 3]], t["feet"][:T]
    return earlier_turns(p, fell, c["at"][rows], c["end"][rows]) if kind == "turn" else earlier_hands(p, feet, fell, c["hands_at"][rows], c["end"][rows])


def settings(info) -> str:
    return ("PICKED: " if info["picked"] == "True" else "") + ", ".join(f"{k} {v}" for k, v in json.loads(info["walk"]).items())


def report(sc: Scores, against, trial) -> tuple[str, dict]:
    js = {"tables": {}, "faults": {}}
    out = ["# Waypoints: " + ", ".join(sc.names) + (" (A TRIAL: a few robots, the numbers say nothing)" if trial else ""), "",
           f"Cases {sc.c['digest']}. Value [95 % over robots]; * : the range leaves out 0. The ranges cover the choice of robots and targets, not the luck of a training.", "",
           "| recording | the legs read | the law's settings | law | walk, others | code | colliders, correction |", "|---|---|---|---|---|---|---|"]
    for (n, s), i in sc.info.items():
        out.append(f"| {n}, {s} | {i['follows']} | {settings(i)} | {i['sha_law']} | {i['sha_walk']} {i['sha_others']} | {i['code'] or i['commit']} | {i['colliders']}, {i['correction']} |")
    out += [""] + [f"The law of {' and '.join(sorted({n for (n, _), i in sc.info.items() if i['law'] == law}))}: " + ", ".join(f"{k} {v}" for k, v in json.loads(law).items()) + "." for law in dict.fromkeys(i["law"] for i in sc.info.values())]
    out += [f"In the settings of {n} ({s}) and not in its law file: {i['not_in_law']}." for (n, s), i in sc.info.items() if i["not_in_law"]]
    for k in ("sha_law", "sha_walk", "sha_others", "walk", "sha_waypoints", "odometry", "colliders", "correction"):
        if len({i[k] for i in sc.info.values()}) > 1:
            out.append(f"\n**NOT THE SAME TEST: the recordings differ in {k}.**")
    m, js["marks"] = marks_table(sc)
    out += ["\n## Marks fixed earlier\n", "Made on other cases (target_cases.npz): TARGET_MARKS' limits applied to these. The marked test itself is get_targets.py.\n", *m]
    t, js["fixed"] = fixed_table(sc, against)
    out += [f"\n## Marks {FIXED}\n", "Varied robots. The first two by the earlier tests' formulas, without the fallen robots, which the falls count. Then all five groups, paired; "
            "how \"no worse\" is decided (not worse unless the paired 95 % range over robots lies wholly on the worse side) is this scorer's reading.\n", *t]
    a = agreement(sc)
    out += ["\n## Do the simulators agree? One model, MuJoCo / Isaac (PLAN.md 1)\n", *a] if a else []
    for sim in sc.sims:
        for s, title in ((0, "one robot model"), (1, "varied robots")):
            t, j = table(sc, sim, s, against)
            if t:
                out += [f"\n## {sim}, {title}", *t]
                js["tables"][f"{sim}|{WP.SETS[s]}"] = j
        t = beside(sc, sim)
        out += [f"\n## {sim}, beside the earlier tests", *t] if t else []
        t, js["faults"][sim] = fault_table(sc, sim)
        out += [f"\n## {sim}, bad readings", *t] if t else []
        t = drawn_table(sc, sim)
        out += [f"\n## {sim}, which draws go with it", *t] if t else []
    return "\n".join(out) + "\n", js


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", type=Path, default=WP.FILE)
    p.add_argument("--out", type=Path, required=True, help="<base>: <base>.md, .json (the tables) and _robots.json (every robot's numbers).")
    p.add_argument("--against", default="BEST")
    p.add_argument("--trial", action="store_true", help="Recordings of a few rows (--few).")
    p.add_argument("recordings", nargs="+", help="<name>=<recording.npz>[,<recording.npz>]")
    a = p.parse_args()
    files = {n: [Path(x) for x in v.split(",")] for n, v in (r.split("=", 1) for r in a.recordings)}
    sc = Scores(WP.load(a.cases), files, a.trial)
    words, js = report(sc, a.against, a.trial)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{a.out}.md").write_text(words)
    Path(f"{a.out}.json").write_text(json.dumps({"cases": str(sc.c["digest"]), "recordings": {f"{n}|{s}": i for (n, s), i in sc.info.items()}, **js}, indent=1))
    Path(f"{a.out}_robots.json").write_text(json.dumps({f"{n}|{s}": rows for (n, s), rows in sc.R.items()}))
    print(words)
    return 0


if __name__ == "__main__":
    sys.exit(main())
