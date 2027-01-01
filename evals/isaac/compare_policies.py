"""One table of several policies from their PhysX tests: the rows are the measures, the columns the policies.

Reads, in <root>/<folder> of each column, what is there of: agent_feedback (arm_work*/), small_steps (steps/), steady_walks
(walks/, slow/), push_test (push_standing*/, push_walking/) and evaluate (normal/). What is missing is "-".

Bold: the best value, and those that can't be told from it, in a row where at least one other is worse by more than chance:
by over Z standard errors of the difference, over independent robots (a median's from resampling the robots). A column named
after "--aside" is shown, but neither marked nor compared. Rows whose files hold no error per robot are never marked.

Usage (no simulator, no graphics card):
    python -m evals.isaac.compare_policies --root logs/evals/compare_5070 --columns "seed43=seed43" "waypoint=waypoint_96000:zero"
        [--aside "BEST, own robot=best_own_robot"] [--stalls "seed43=<agent_feedback.json>"] [--out <file>.md]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

Z = 2.6  # two-sided 1 %
LIMITS = ("position", "velocity", "torque")


def load(*paths: Path) -> dict | None:
    """The first of these JSON files that is there."""
    return next((json.loads(p.read_text()) for p in paths if p.is_file()), None)


def share(k: float, n: int, text: str = "{:.1f} %"):
    """(text, value, standard error) of k of n robots in %; the error as for k + 1 of n + 2, so that 0 of n has one."""
    if not n:
        return None
    p = (k + 1) / (n + 2)
    return text.format(100.0 * k / n), 100.0 * k / n, 100.0 * math.sqrt(p * (1 - p) / (n + 2))


def median(x: np.ndarray, text: str = "{:.1f} / {:.1f}"):
    """(text with median and 95 %, the median, its standard error by resampling the robots)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return None
    draws = np.random.default_rng(0).choice(x, (400, len(x)))
    return text.format(np.median(x), np.quantile(x, 0.95)), float(np.median(x)), float(np.median(draws, axis=1).std())


def plain(text: str | None):
    return None if text is None else (text, None, None)


def column(root: Path, folder: str, stalls: Path | None) -> tuple[dict, set]:
    """(row name -> (text, value, standard error) or None, the corrections' gains its reports name)."""
    name, _, stand = folder.partition(":")
    at, out, gains = root / name, {}, set()

    def kept(report):
        if report is not None:
            gains.add((report.get("meta") or report).get("arms_correction"))
        return report

    # -- standing with hand goals
    d = kept(load(*(at / f / "agent_feedback.json" for f in (f"arm_work_1024_{stand}", "arm_work_1024", "arm_work"))))
    a = (d or {}).get("arm_work")
    if a:
        n = a["robots"]
        out["fell"] = share(round(a["fell_pct"] * n / 100), n, f"{{:.1f}} % of {n}")
        # goals of one robot are not independent: the error is that of n robots
        out["steps"] = share(a["goals_with_unordered_step_pct"] * n / 100, n)
        out["moved"] = plain("{median} / {p95}".format(**a["base_moved_per_goal_cm"]))
        out["turned"] = plain("{median} / {p95}".format(**a["turned_over_all_goals_deg"]))
        out["hand_arm_work"] = plain("{median} / {p95}".format(**a["hand_error_mm"]))
        out["limits"] = share(round(a["estop_pct"] * n / 100), n)
        past = a.get("past_limits") or {}
        if past:
            if "legs_pct" in past:
                out["leg_limits"] = share(round(past["legs_pct"] * n / 100), n)
                out["arm_limits"] = share(round(past["arms_pct"] * n / 100), n)
            out["which"] = plain(" / ".join(f"{past[c]['robots_pct']:g}" for c in LIMITS))
            hits = {}
            for c in LIMITS:
                for joint, k in past[c]["joints"].items():
                    joint = joint.removesuffix("_joint").removeprefix("left_").removeprefix("right_").replace("_", " ")
                    hits[joint] = hits.get(joint, 0) + k
            out["joints"] = plain(", ".join(sorted(hits, key=hits.get, reverse=True)[:3]))
    d = load(stalls) if stalls else None
    if d and "arm_work_stalls" in d:
        out["stalls"] = plain(f"{d['arm_work_stalls']['fell_pct']:.1f} %")

    # -- small steps
    for kind in ("", "_coasts"):
        d = kept(load(at / "steps" / f"small_steps{kind}.json"))
        for hands in ("rest", "goals"):
            file = at / "steps" / f"small_steps{kind}_{hands}.npz"
            if d is None or not file.is_file() or hands not in d["hands"]:
                continue
            z, before = dict(np.load(file)), d["hands"][hands]["fell_before"]
            far = np.isin(z["goal"], far_goals())
            up = ~z["fell"]
            there = far & up & (z["pos"] <= z["tol"]) & (z["yaw"] <= d["tol"][1])
            key = f"{hands}{kind}"
            out[f"arrive_{key}"] = share(there.sum(), int(far.sum()))
            out[f"off_{key}"] = median(100.0 * z["pos"][far & up])
            out[f"step_falls_{key}"] = share(z["fell"].sum() + before, len(up) + before, "{:.1f} %")
            if hands == "goals" and not kind:
                out["hand_stand"] = median(1000.0 * z["hand_stand"][up])
                out["hand_walk"] = median(1000.0 * z["hand_walk"][up])

    # -- held speeds
    d = kept(load(at / "walks" / "steady_walks.json"))
    if d:
        rows = d["hands"].get("rest") or {}
        for way in ("forward", "back", "sideways", "turning"):
            out[f"speed_{way}"] = plain(" / ".join(f"{v['speed']:.2f}" if v["speed"] is not None else "-"
                                                   for k, v in rows.items() if k.startswith(way)) or None)
        fell = robots = 0
        for hands in d["hands"]:
            z = dict(np.load(at / "walks" / f"steady_walks_{hands}.npz"))
            up, robots, fell = ~z["fell"], robots + len(z["fell"]), fell + int(z["fell"].sum())
            if hands == "rest":
                order = ordered()[z["order"]]
                out["speed_error"] = median(100.0 * np.abs(z["along"] / order - 1.0)[up])
            else:
                out["hand_steady"] = median(1000.0 * z["hand"][up])
        out["walk_falls"] = share(fell, robots)
    d = kept(load(at / "slow" / "slow_walks.json"))
    if d:
        rows = d["hands"].get("rest") or {}
        out["slow_steps"] = plain(" / ".join(f"{v['steps_pct']:.0f}" for v in rows.values()) or None)
        out["slow_speeds"] = plain(" / ".join("-" if v["speed"] is None else f"{v['speed']:.2f}" for v in rows.values()) or None)

    # -- pushes
    for mode in ("standing", "walking"):
        files = [at / f"push_{mode}_{stand}" / "push_test.json"] if stand and mode == "standing" else []
        d = kept(load(*files, at / f"push_{mode}" / "push_test.json"))
        for level in (d or {}).get("push_test", {}).get("levels", []):
            n = level["num_envs"]
            out[f"push_{mode}_{level['force_n']:.0f}"] = share(n - level["falls"], n)
            away = (level.get("survivors") or {}).get("end_away_cm")
            if away:
                out[f"away_{mode}_{level['force_n']:.0f}"] = plain("{} / {}".format(*away))

    # -- the normal tests
    d = kept(load(at / "normal" / "report.json"))
    if d:
        starts = d["gantry_stress"]["scenarios"].values()
        out["hoist"] = share(sum(s["falls"] for s in starts), sum(s["num_envs"] for s in starts))
        out["velocity"] = plain(f"{d['legs_arms_home']['lin_vel_err_walk_mean_mps']:.3f}")
        still, walk = d["arms_legs_still"], d["walk_and_arms"]["arms"]
        out["normal_hand_stand"] = plain(f"{still['end_pos_err_median_mm']:.1f} / {still['end_pos_err_mean_mm']:.1f}")
        out["normal_hand_walk"] = plain(f"{walk['end_pos_err_median_mm']:.1f} / {walk['end_pos_err_mean_mm']:.1f}")
        out["normal_falls"] = plain(f"{walk['falls'] + walk.get('pre_walk_falls', 0)} of {walk['goals']}"
                                    + ("" if "pre_walk_falls" in walk else " (without the walk before)"))
    return out, gains


def far_goals() -> list[int]:
    from evals.isaac.small_steps import goal_list
    return [i for i, g in enumerate(goal_list()) if math.hypot(*g[3][:2]) > 0.04]


def ordered() -> np.ndarray:
    from evals.isaac.steady_walks import order_list
    return np.array([o[1] for o in order_list()])


SLOW = "forward 0.05 / 0.07 / 0.10 / 0.15, sideways 0.10 m/s, turning 0.10 / 0.20 rad/s"
# (key, name, which way is better: -1 less, 1 more, 0 never marked)
ROWS = [
    ("**Standing, new hand goals**", None, 0),
    ("fell", "robots that fell in 40 s", -1), ("steps", "hand goals with a step nobody ordered", -1),
    ("moved", "base moved per goal, cm", 0), ("turned", "turned over all goals, deg", 0),
    ("leg_limits", "robots past a GOLEM limit, by a leg joint", -1), ("arm_limits", "... by an arm joint or the torso", 0),
    ("limits", "... by any joint", 0), ("which", "... by position / velocity / torque, %", 0),
    ("joints", "... mostly at", 0), ("stalls", "fell with stalls, for information", 0),
    ("**Hand error, mm**", None, 0),
    ("hand_arm_work", "standing (arm work)", 0), ("hand_stand", "standing (after small steps)", -1),
    ("hand_walk", "walking (small steps)", -1), ("hand_steady", "walking (held speeds)", -1),
    ("normal_hand_stand", "standing (normal test), median / mean", 0), ("normal_hand_walk", "walking (normal test), median / mean", 0),
    ("**Small steps of 5 cm and up**", None, 0),
    *((f"{key}_{hands}{kind}", f"{text}, hands {'at rest' if hands == 'rest' else 'on goals'}{', coasts measured here' if kind else ''}", better)
      for kind in ("", "_coasts") for hands in ("rest", "goals")
      for key, text, better in (("arrive", "arrive within 3 cm and 5 deg", 1), ("off", "off by, cm", -1),
                                ("step_falls", "robots that fell (all goals)", -1))),
    ("**Walking**", None, 0),
    ("speed_forward", "forward, ordered 0.20 / 0.30 / 0.50 m/s", 0), ("speed_back", "back, the same", 0),
    ("speed_sideways", "sideways, the same", 0), ("speed_turning", "turning, ordered 0.30 / 0.60 rad/s", 0),
    ("speed_error", "off the ordered speed, %", -1), ("walk_falls", "robots that fell", -1),
    ("slow_steps", f"slow orders ({SLOW}): take a step, %", 0), ("slow_speeds", "... speed reached", 0),
    ("velocity", "velocity error walking (normal test), m/s", 0),
    ("normal_falls", "falls walking with hand goals (normal test), goals", 0),
    ("**Pushes of 0.25 s and the hoist**", None, 0),
    *((f"{key}_{mode}_{f}", f"{text} {f} N, {mode}", better) for mode in ("standing", "walking") for f in (60, 140)
      for key, text, better in (("push", "stay up at" if f < 100 else "(counts, doesn't decide alone) stay up at", 1), ("away", "end away from their place, cm, after", 0))),
    ("hoist", "falls at the hoist start", -1),
]


def marked(cells: list, better: int) -> list[bool]:
    """Which cells to print bold (the module's rule). cells: (text, value, standard error) or None."""
    known = [i for i, c in enumerate(cells) if c and c[1] is not None]
    if not better or len(known) < 2:
        return [False] * len(cells)
    best = max(known, key=lambda i: better * cells[i][1])

    def worse(i):
        return better * (cells[best][1] - cells[i][1]) > Z * math.hypot(cells[best][2], cells[i][2])
    if not any(worse(i) for i in known):
        return [False] * len(cells)
    return [i in known and not worse(i) for i in range(len(cells))]


def table(columns: list[tuple[str, dict]], aside: list[tuple[str, dict]]) -> str:
    names = [n for n, _ in columns + aside]
    lines = ["| | " + " | ".join(names) + " |", "|---" + "|---:" * len(names) + "|"]
    for key, name, better in ROWS:
        if name is None:
            lines.append(f"| {key} |" + " |" * len(names))
            continue
        cells = [c.get(key) for _, c in columns]
        others = [c.get(key) for _, c in aside]
        if not any(cells + others):
            continue
        bold = marked(cells, better) + [False] * len(others)
        lines.append(f"| {name} | " + " | ".join("-" if c is None else f"**{c[0]}**" if b else c[0]
                                                 for c, b in zip(cells + others, bold)) + " |")
    empty = lambda i: lines[i].startswith("| **") and (i + 1 == len(lines) or lines[i + 1].startswith("| **"))  # noqa: E731
    return "\n".join(line for i, line in enumerate(lines) if not empty(i)) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("logs/evals/compare_5070"))
    parser.add_argument("--columns", nargs="+", required=True, help='"title=folder" or "title=folder:way to stand".')
    parser.add_argument("--aside", nargs="*", default=[], help="Columns shown, but neither marked nor compared.")
    parser.add_argument("--stalls", nargs="*", default=[], help='"title=agent_feedback.json" with arm_work_stalls.')
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    stalls = {k: Path(v) for k, v in (s.rsplit("=", 1) for s in args.stalls)}
    read, gains = {"columns": [], "aside": []}, {}
    for group in read:
        for text in getattr(args, group):
            title, folder = text.rsplit("=", 1)
            rows, gains[title] = column(args.root, folder, stalls.get(title))
            read[group].append((title, rows))
    out = table(read["columns"], read["aside"])
    out += ("\nTwo numbers are the median and the 95th percentile unless the row says otherwise. Bold: the best, and those that "
            "can't be told from it, where another is worse by more than chance (1 %). All in PhysX.\n")
    seen = set().union(*gains.values())
    if len(seen) > 1 or None in seen:
        out += f"\n**Not the same arm correction everywhere:** {', '.join(f'{k}: {sorted(map(str, v))}' for k, v in gains.items())}\n"
    elif seen:
        out += f"\nThe arms' learned correction: x {seen.pop():g}.\n"
    if args.out:
        args.out.write_text(out)
    print(out)


if __name__ == "__main__":
    main()
