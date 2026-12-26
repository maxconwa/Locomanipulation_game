"""The targets every policy is tested on (get_targets.py and Isaac's twin): python -m evals.common.target_cases <out.npz>

One row per robot, up to six targets one after the other. Each has its own fixed time, the same for every policy: 1.3 times the
law's generous nominal time plus 3 s, scored over the last half second. Groups: "steps", get_steps.py's 768 short moves as end
points, the move's speed as the limit; "goals", 2, 5 and 10 m, 8 bearings, any end heading; "paths", 6 to 10 legs of 1 m with
corners of 45 and 90 degrees; "follow", a point that moves on 0.3 m every second, three points ahead (0.30 m/s, as Nav2 replans)."""
import hashlib
import sys

import numpy as np

from evals.common.target_walk import L
from evals.mujoco.legs.get_steps import SPEEDS, command, moves_of

M, K, SETTLE_S = 6, 12, 4.0
GROUPS = ("steps", "goals", "paths", "follow")


def make(seed=1000):
    rows, r = [], np.random.default_rng([seed, 5])

    def row(group, targets):
        out = {"group": GROUPS.index(group), "targets": len(targets), "points": np.zeros((M, K, 2)), "end": np.zeros(M), "count": np.ones(M, int),
               "limits": np.tile([0.5, 1.0], (M, 1)), "clock": np.zeros(M), "seconds": np.zeros(M)}
        for i, (p, end, lim, clock) in enumerate(targets):
            p = np.asarray(p, float)
            out["points"][i], out["end"][i], out["count"][i], out["limits"][i], out["clock"][i] = np.r_[p, np.repeat(p[-1:], K - len(p), 0)], end, len(p), lim, clock
            left = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
            nominal = L.nominal(np.array([[*p[0], 0.0 if len(p) > 1 else end]]), np.array([lim]), left)[0] + 1.5 * len(p) * (len(p) > 1)
            out["seconds"][i] = np.ceil(1.3 * nominal + 3.0 + clock * len(p) * 0.3)
        rows.append(out)
    for e in range(128):
        moves = []
        for move in moves_of(e, 8, seed):
            x, y, w = command(move) * move[2]
            v, turn = SPEEDS[move[1]]
            moves.append(([[x, y]], w, (v, 0.5) if w == 0 else (0.3, turn), 0.0))
        row("steps", moves)
    for d in (2.0, 5.0, 10.0):
        for i in range(64):
            b = 2 * np.pi * (i % 8) / 8
            row("goals", [([[d * np.cos(b), d * np.sin(b)]], r.uniform(-np.pi, np.pi), (0.5, 1.0), 0.0)])

    def route(n, leg, share):
        heading = np.cumsum(np.r_[0.0, r.choice([0.0, np.pi / 4, -np.pi / 4, np.pi / 2, -np.pi / 2], n - 1, p=share)])
        return np.cumsum(leg * np.stack([np.cos(heading), np.sin(heading)], 1), 0), heading[-1]
    for i in range(96):
        p, end = route(int(r.integers(6, 11)), 1.0, (0.4, 0.15, 0.15, 0.15, 0.15))
        row("paths", [(p, end, (0.5, 1.0), 0.0)])
    for i in range(32):
        p, end = route(12, 0.3, (0.8, 0.1, 0.1, 0.0, 0.0))
        row("follow", [(p, end, (0.3, 0.5), 1.0)])
    return {**{k: np.stack([x[k] for x in rows]) for k in rows[0]}, "seed": np.array(seed)}


def digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


if __name__ == "__main__":
    c = make()
    np.savez_compressed(sys.argv[1], **c)
    print({g: int((c["group"] == i).sum()) for i, g in enumerate(GROUPS)}, "robots,", int(c["targets"].sum()), "targets, longest", (c["seconds"].sum(1)).max(), "s", digest(sys.argv[1]))
