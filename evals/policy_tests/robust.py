"""What an agent asks of the robot: a force on one hand, a load in one hand, walking with the arms anywhere.

    python -m evals.policy_tests.robust draw --run <run> --export <export> --out robust.npz --seed 1 [--lag_ms 24 33]
    ... then mujoco.py / isaac.py --cases robust.npz ...
    python -m evals.policy_tests.robust score --cases robust.npz <recording.npz> ...

Same layout as cases.py. force: standing, a goal held, FORCE_N on one hand for 5 s, any direction. load: 1 or 2 kg in one hand, standing and walking with a goal held.
arms: walking with pairs of goals as training draws them within standing reach, no force, no load. Every goal is one that an upright robot reaches."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from evals.policy_tests import cases as K

KINDS = ("force", "load_standing", "load_walking", "arms")
FORCE_N, HOLD_S, MOVED_M = 20.0, 5.0, 0.05


def draw(run: Path, export: Path, seed: int, lag_ms=None) -> dict:
    c = K.build(run, export, seed)
    n, r = len(c["test"]), np.random.default_rng([seed, 78])
    kind, at = np.repeat(np.arange(4), n // 4), lambda s: int(round(s / K.DT))
    easy = np.flatnonzero(c["test"] == K.TESTS.index("moves"))      # goals within standing reach
    pick = easy[np.arange(n) % len(easy)]
    pick = r.permutation(pick)
    for x in ("goal_pose", "goal_q", "goal_drop"):
        c[x] = c[x][pick].copy()
    command, walking = np.zeros((n, 3)), np.isin(kind, (2, 3))
    speed, way = r.uniform(0.15, 0.3, n), r.uniform(0, 2 * math.pi, n)
    command[:, 0], command[:, 1], command[:, 2] = speed * np.cos(way), np.clip(speed * np.sin(way), -0.2, 0.2), r.uniform(-0.3, 0.3, n)
    command[~walking] = 0.0
    on = np.full(n, at(2.0))
    goal_at = np.where(walking, on + at(1.0), on)
    end = goal_at + at(9.0)
    v = r.normal(size=(n, 3))
    v *= FORCE_N / np.linalg.norm(v, axis=1, keepdims=True)
    force = kind == 0
    kg, arm = np.zeros((n, 2)), r.integers(0, 2, n)
    loaded = np.isin(kind, (1, 2))
    kg[np.arange(n)[loaded], arm[loaded]] = np.where(np.arange(n)[loaded] % 2, 1.0, 2.0)
    c.update(kind=kind, test=np.where(walking, K.TESTS.index("reach_walk"), K.TESTS.index("reach")), command=command, on=on, off=end.copy(), end=end, goal_at=goal_at,
             direction=np.full(n, -1), payload_kg=kg, push_arm=arm, push_n=np.where(force[:, None], v, 0.0), push_from=np.where(force, goal_at + at(3.0), -1),
             push_to=np.where(force, goal_at + at(3.0 + HOLD_S), -1))
    if lag_ms:
        c["imu_lag_s"] = r.uniform(lag_ms[0] / 1e3, lag_ms[1] / 1e3, n)
    return {k: np.asarray(v) for k, v in c.items()}


def score(rec: dict, c: dict) -> dict:
    if str(rec["cases"]) != K.digest(c):
        raise SystemExit(f"recorded on other cases ({rec['cases']}, here {K.digest(c)})")
    out, miss = {}, np.linalg.norm(rec["wrist"][..., :3].astype(float) - rec["target"][..., :3], axis=-1) * 1000
    kg = c["payload_kg"].max(1)
    groups = {"force": c["kind"] == 0, "load_standing_1kg": (c["kind"] == 1) & (kg == 1), "load_standing_2kg": (c["kind"] == 1) & (kg == 2),
              "load_walking_1kg": (c["kind"] == 2) & (kg == 1), "load_walking_2kg": (c["kind"] == 2) & (kg == 2), "arms": c["kind"] == 3}
    for name, m in groups.items():
        walking, moved, hand, other, speed, turn = name in ("load_walking_1kg", "load_walking_2kg", "arms"), [], [], [], [], []
        for i in np.flatnonzero(m & (rec["fell"] < 0)):
            end = int(c["end"][i])
            a, b = (int(c["push_from"][i]) + 100, int(c["push_to"][i])) if name == "force" else (int(c["goal_at"][i]) + 300, end)
            e = np.median(miss[i, a:b], axis=0)
            hand.append(e[c["push_arm"][i]])
            other.append(e.max() if name == "arms" else e[1 - c["push_arm"][i]])
            first = int(c["push_from"][i]) if name == "force" else a
            p = rec["pelvis"][i, first - 1:b, :2].astype(float)
            moved.append(np.linalg.norm(p - p[0], axis=1).max())
            if walking:
                v = rec["vel"][i, a:b].astype(float).mean(0)
                speed.append(np.linalg.norm(v[:2] - c["command"][i, :2]))
                turn.append(abs(v[2] - c["command"][i, 2]))
        med = lambda x: float(np.median(x)) if len(x) else math.nan
        out[name] = {"cases": int(m.sum()), "falls": int((rec["fell"][m] >= 0).sum()), "hand_mm": med(hand), "hand_mm_p90": float(np.percentile(hand, 90)) if hand else math.nan,
                     "other_hand_mm": med(other), **({"speed_error": med(speed), "turn_error": med(turn)} if walking else {"stepped": int((np.array(moved) > MOVED_M).sum())})}
    return out


def table(results: list[dict], names: list[str]) -> str:
    lines = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    label = {"force": f"{FORCE_N:.0f} N on one hand, standing", "load_standing_1kg": "1 kg in one hand, standing", "load_standing_2kg": "2 kg in one hand, standing",
             "load_walking_1kg": "1 kg in one hand, walking", "load_walking_2kg": "2 kg in one hand, walking", "arms": "arms anywhere, walking"}
    for k, text in label.items():
        cells = []
        for r in results:
            x = r[k]
            cells.append(f"falls {x['falls']} of {x['cases']}, " + (f"moved over {100 * MOVED_M:.0f} cm {x['stepped']}, " if "stepped" in x else f"speed off {x['speed_error']:.3f} m/s, ")
                         + f"hand {x['hand_mm']:.0f} mm (90 % {x['hand_mm_p90']:.0f})")
        lines.append(f"| {text} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    d = s.add_parser("draw")
    for x in ("--run", "--export", "--out"):
        d.add_argument(x, type=Path, required=True)
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--lag_ms", type=float, nargs=2)
    q = s.add_parser("score")
    q.add_argument("--cases", type=Path, required=True)
    q.add_argument("--json", type=Path)
    q.add_argument("recordings", type=Path, nargs="+")
    a = p.parse_args()
    if a.do == "draw":
        if a.out.exists():
            raise SystemExit(f"{a.out} exists")
        np.savez_compressed(a.out, **draw(a.run, a.export, a.seed, a.lag_ms))
        print(f"{a.out}: {K.digest(K.load(a.out))}")
        return 0
    c = K.load(a.cases)
    results = [score(K.load(f), c) for f in a.recordings]
    names = [f.stem if len({g.stem for g in a.recordings}) > 1 else f.parent.name for f in a.recordings]
    print(table(results, names))
    if a.json:
        a.json.write_text(json.dumps(dict(zip([str(f) for f in a.recordings], results)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
