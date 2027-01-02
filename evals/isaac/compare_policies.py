"""One table of several policies from their PhysX tests: the rows are the measures, the columns the policies.

Reads, in <root>/<folder> of each column, what is there of: agent_feedback (arm_work*/), small_steps (steps/), steady_walks
(walks/, slow/), follow_path (path/), push_test (push_standing*/, push_walking/) and evaluate (normal/). What is missing is "-".

The mark of a row is the best policy's result in the same test (Max, 2027-01-01), the better one where --mark names several
columns of it (on the robot it trained on, and on the others' one). Each policy is better, the same or worse: different by over
Z standard errors of the difference, over independent robots (a median's from resampling the robots). Rows whose files hold no
error per robot have no mark. A policy passes when it is worse in no row, but for those that don't decide alone (ALONE), and
better in at least one of GAINS. When Max takes a policy, its results are the next marks.

Usage (no simulator, no graphics card):
    python -m evals.isaac.compare_policies --root logs/evals/compare_5070 --columns "seed43=seed43" "waypoint=waypoint_96000:zero"
        --mark "BEST, new robot=best_new_robot" "BEST, own robot=best_own_robot"
        [--stalls "seed43=<agent_feedback.json>"] [--out <file>.md]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from evals.isaac.small_steps import GOLEM_TOL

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


def column(root: Path, folder: str, stalls: Path | None) -> tuple[dict, set, set]:
    """(row name -> (text, value, standard error) or None, the corrections' gains its reports name, how the arms started in them)."""
    name, _, stand = folder.partition(":")
    at, out, gains, starts = root / name, {}, set(), set()

    def kept(report):
        if report is not None:
            head = report.get("meta") or report
            gains.add(head.get("arms_correction"))
            starts.add(head.get("arms_start_radps2"))
        return report

    # -- standing with hand goals
    d = kept(load(*(at / f / "agent_feedback.json" for f in (f"arm_work_1024_{stand}", "arm_work_1024", "arm_work"))))
    a = (d or {}).get("arm_work")
    if a:
        n = a["robots"]
        out["fell"] = share(round(a["fell_pct"] * n / 100), n, f"{{:.1f}} % of {n}")
        # goals of one robot are not independent: the error is that of n robots
        out["steps"] = share(a["goals_with_unordered_step_pct"] * n / 100, n)
        out["rocks"] = share(a["rocking_over_1deg_pct"] * n / 100, n)  # as above: the error is that of n robots
        out["rocking"] = plain("{median} / {p95}".format(**a["rocking_deg"]))
        out["moved"] = plain("{median} / {p95}".format(**a["base_moved_per_goal_cm"]))
        out["turned"] = plain("{median} / {p95}".format(**a["turned_over_all_goals_deg"]))
        still = a.get("hand_error_standing")  # older files don't leave out the robots that stepped: no verdict
        out["hand_arm_work"] = ((f"{still['median']} / {still['p95']}", still["median"], still["median_se"]) if still else
                                plain("{median} / {p95} (steps not left out)".format(**a["hand_error_mm"])))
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
    if d and "arm_work_stalls" in d and starts <= {d.get("arms_start_radps2")}:  # the same arm start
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
            near = far & up & (z["pos"] <= GOLEM_TOL[0]) & (z["yaw"] <= GOLEM_TOL[1])
            out[f"arrive_golem_{key}"] = share(near.sum(), int(far.sum()))
            out[f"off_{key}"] = median(100.0 * z["pos"][far & up])
            out[f"step_falls_{key}"] = share(z["fell"].sum() + before, len(up) + before, "{:.1f} %")
            if hands == "goals" and not kind:
                if "step_rest" in z:
                    out["hand_stand"] = median(1000.0 * z["hand_stand"][up & ~z["step_rest"] & (z["how"] != "time up")])
                else:
                    older = median(1000.0 * z["hand_stand"][up])
                    out["hand_stand"] = older and plain(older[0] + " (steps not left out)")
                out["walk_hand_steps"] = median(1000.0 * z["hand_walk"][up])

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
                out["walk_hand_speeds"] = median(1000.0 * z["hand"][up])
        out["walk_falls"] = share(fell, robots)
    d = kept(load(at / "slow" / "slow_walks.json"))
    if d:
        rows = d["hands"].get("rest") or {}
        out["slow_steps"] = plain(" / ".join(f"{v['steps_pct']:.0f}" for v in rows.values()) or None)
        out["slow_speeds"] = plain(" / ".join("-" if v["speed"] is None else f"{v['speed']:.2f}" for v in rows.values()) or None)

    # -- the long path
    d = kept(load(at / "path" / "follow_path.json"))
    if d and "goals" in d["hands"]:
        z = dict(np.load(at / "path" / "follow_path_goals.npz"))
        up = ~z["fell"]
        out["path_falls"] = share(z["fell"].sum(), len(up))
        out["path_end"] = share((up & z["reached"]).sum(), len(up))
        for key, scale in (("off", 100.0), ("off_max", 100.0), ("heading", 1.0), ("pitch", 1.0), ("roll", 1.0)):
            out[f"path_{key}"] = median(scale * z[key][up], "{:.2f} / {:.2f}" if key in ("pitch", "roll") else "{:.1f} / {:.1f}")
        out["path_pace"] = plain(" / ".join(f"{np.median(z['pace'][up & (z['speed'] == v)]):.2f}" for v in np.unique(z["speed"])))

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
        hoists = d["gantry_stress"]["scenarios"].values()
        out["hoist"] = share(sum(s["falls"] for s in hoists), sum(s["num_envs"] for s in hoists))
        out["velocity"] = plain(f"{d['legs_arms_home']['lin_vel_err_walk_mean_mps']:.3f}")
        still, walk = d["arms_legs_still"], d["walk_and_arms"]["arms"]
        out["normal_hand_stand"] = plain(f"{still['end_pos_err_median_mm']:.1f} / {still['end_pos_err_mean_mm']:.1f}")
        out["walk_hand_normal"] = plain(f"{walk['end_pos_err_median_mm']:.1f} / {walk['end_pos_err_mean_mm']:.1f}")
        falls, n = walk["falls"] + walk.get("pre_walk_falls", 0), d["meta"]["num_envs"]  # several goals a robot: the robots' error
        out["normal_falls"] = (share(falls / walk["goals"] * n, n, f"{falls} of {walk['goals']}") if "pre_walk_falls" in walk else
                               plain(f"{falls} of {walk['goals']} (without the walk before)"))
    return out, gains, starts


def far_goals() -> list[int]:
    from evals.isaac.small_steps import goal_list
    return [i for i, g in enumerate(goal_list()) if math.hypot(*g[3][:2]) > 0.04]


def ordered() -> np.ndarray:
    from evals.isaac.steady_walks import order_list
    return np.array([o[1] for o in order_list()])


SLOW = "forward 0.05 / 0.07 / 0.10 / 0.15, sideways 0.10 m/s, turning 0.10 / 0.20 rad/s"
# (key, name, which way is better: -1 less, 1 more, 0 no mark)
ROWS = [
    ("**Standing, new hand goals**", None, 0),
    ("fell", "robots that fell in 40 s", -1), ("steps", "hand goals with a step nobody ordered", -1),
    ("rocks", "hand goals with more than 1 deg of rocking (pitch, last 2 s)", -1), ("rocking", "... rocking, deg", 0),
    ("moved", "base moved per goal, cm", 0), ("turned", "turned over all goals, deg", 0),
    ("leg_limits", "robots past a GOLEM limit, by a leg joint", -1), ("arm_limits", "... by an arm joint or the torso", 0),
    ("limits", "... by any joint", 0), ("which", "... by position / velocity / torque, %", 0),
    ("joints", "... mostly at", 0), ("stalls", "fell with stalls, for information", 0),
    ("**Hand error standing, mm**", None, 0),
    ("hand_arm_work", "at the end of each goal (arm work)", -1), ("hand_stand", "after small steps", -1),
    ("normal_hand_stand", "normal test, median / mean, steps not left out", 0),
    ("**Small steps of 5 cm and up**", None, 0),
    *((f"{key}_{hands}{kind}", f"{text}, hands {'at rest' if hands == 'rest' else 'on goals'}{', coasts measured here' if kind else ''}", better)
      for kind in ("", "_coasts") for hands in ("rest", "goals")
      for key, text, better in (("arrive_golem", "arrive within GOLEM's 8 cm and 0.15 rad", 1),
                                ("arrive", "arrive within 3 cm and 5 deg", 1), ("off", "off by, cm", -1),
                                ("step_falls", "robots that fell (all goals)", -1))),
    ("**Walking**", None, 0),
    ("speed_forward", "forward, ordered 0.20 / 0.30 / 0.50 m/s", 0), ("speed_back", "back, the same", 0),
    ("speed_sideways", "sideways, the same", 0), ("speed_turning", "turning, ordered 0.30 / 0.60 rad/s", 0),
    ("speed_error", "off the ordered speed, % (no mark)", 0), ("walk_falls", "robots that fell", -1),
    ("slow_steps", f"slow orders ({SLOW}): take a step, %", 0), ("slow_speeds", "... speed reached", 0),
    ("velocity", "velocity error walking (normal test), m/s", 0),
    ("normal_falls", "falls walking with hand goals (normal test), goals", -1),
    ("**A curved path of 5 m, hands on goals**", None, 0),
    ("path_falls", "robots that fell", -1), ("path_end", "get to its end", 1), ("path_off", "off the path, mean over the walk, cm", -1),
    ("path_off_max", "... at most, cm", 0), ("path_heading", "heading from the path's, mean, deg", -1),
    ("path_pitch", "rocking while walking, pitch, deg", -1), ("path_roll", "... roll, deg", -1),
    ("path_pace", "real speed, ordered 0.20 / 0.30 m/s", 0),
    ("**Pushes of 0.25 s and the hoist**", None, 0),
    *((f"{key}_{mode}_{f}", f"{text} {f} N, {mode}", better) for mode in ("standing", "walking") for f in (60, 140)
      for key, text, better in (("push", "stay up at" if f < 100 else "(counts, doesn't decide alone) stay up at", 1), ("away", "end away from their place, cm, after", 0))),
    ("hoist", "falls at the hoist start", -1),
]


ALONE = ("push_standing_140", "push_walking_140")
"""Count, but alone they rule no policy out."""
GAINS = ("fell", "steps", "arrive_", "off_", "hand_arm_work", "hand_stand", "path_off", "path_pitch", "path_roll")
WALKING_HANDS = (("walk_hand_steps", "small steps"), ("walk_hand_speeds", "held speeds"), ("walk_hand_normal", "normal test, median / mean"))
"""Never judged (Max, 2027-01-01): one line under the table."""
WISHES = ("falls in arm work at most 1 %; goals with an unordered step at most 1 %; hand error standing at most 8 / 25 mm; "
          "stay up at 60 N 99 %, at 140 N 95 % standing and 90 % walking; 95 % of the small steps within 8 cm and "
          "0.15 rad; a leg joint past a GOLEM limit in at most 1 % of the robots; no fall at the hoist")
"""Not marks: what would be good for block stacking (proposed 2027-01-01)."""


def best_mark(cells: list, better: int):
    """The better of the best policy's results (text, value, standard error), or None."""
    known = [c for c in cells if c and c[1] is not None]
    return max(known, key=lambda c: better * c[1]) if better and known else None


def verdict(cell, mark, better: int) -> str | None:
    """"better", "same" or "worse" than the mark, or None without one."""
    if mark is None or cell is None or cell[1] is None:
        return None
    gain = better * (cell[1] - mark[1])
    return "same" if abs(gain) <= Z * math.hypot(cell[2], mark[2]) else "better" if gain > 0 else "worse"


def table(columns: list[tuple[str, dict]], marks: list[tuple[str, dict]]) -> str:
    names = [n for n, _ in columns] + ["**mark**"] + [n for n, _ in marks]
    lines = ["| | " + " | ".join(names) + " |", "|---" + "|---:" * len(names) + "|"]
    found = {n: {"better": [], "same": [], "worse": [], None: []} for n, _ in columns}
    part = ""
    for key, name, better in ROWS:
        if name is None:
            part = key.strip("*")
            lines.append(f"| {key} |" + " |" * len(names))
            continue
        cells, best = [c.get(key) for _, c in columns], [c.get(key) for _, c in marks]
        if not any(cells + best):  # nobody has it yet: no row, but no policy passes without it
            for part_found in found.values() if better and "coasts" not in key else ():
                part_found[None].append((key, f"{part}: {name}"))
            continue
        mark = best_mark(best, better)
        texts = []
        for (title, _), cell in zip(columns, cells):
            said = verdict(cell, mark, better)
            if better and (said or "coasts" not in key):  # a policy that is given places has no coasts to measure
                found[title][said].append((key, f"{part}: {name}"))
            apart = f": {cell[1] - mark[1]:+.1f} ± {math.hypot(cell[2], mark[2]):.1f}" if said == "same" else ""
            texts.append("-" if cell is None else cell[0] + (f" ({said}{apart})" if said else ""))
        texts += ["-" if mark is None else f"**{mark[0]}**"] + ["-" if c is None else c[0] for c in best]
        lines.append(f"| {name} | " + " | ".join(texts) + " |")
    empty = lambda i: lines[i].startswith("| **") and (i + 1 == len(lines) or lines[i + 1].startswith("| **"))  # noqa: E731
    lines = [line for i, line in enumerate(lines) if not empty(i)] + [""]
    for title, said in found.items():
        stops = [name for key, name in said["worse"] if key not in ALONE]
        gains = [name for key, name in said["better"] if key.startswith(GAINS)]
        hard = [name for key, name in said["worse"] if key in ALONE]
        result = ("does not pass" if stops else "not decided: results missing" if said[None] or not any(said.values())
                  else "passes" if gains else "does not pass: clearly better in nothing that counts as a gain")
        lines.append(f"- **{title}: {result}.** Worse: {'; '.join(stops + hard) or 'nothing'}. Better: "
                     f"{'; '.join(name for _, name in said['better']) or 'nothing'}."
                     + (f" Without a result or a mark: {len(said[None])} rows, in {'; '.join(dict.fromkeys(name.split(':')[0] for _, name in said[None]))}."
                        if said[None] else ""))
    walking = ["{}: {}".format(title, ", ".join(f"{c[key][0]} ({text})" for key, text in WALKING_HANDS if c.get(key)))
               for title, c in columns + marks if any(c.get(key) for key, _ in WALKING_HANDS)]
    if walking:
        lines += ["", f"For information only, not judged: hand error while walking, mm. {'; '.join(walking)}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("logs/evals/compare_5070"))
    parser.add_argument("--columns", nargs="+", required=True, help='"title=folder" or "title=folder:way to stand".')
    parser.add_argument("--mark", nargs="+", required=True, help="The best policy's columns, the same way.")
    parser.add_argument("--stalls", nargs="*", default=[], help='"title=agent_feedback.json" with arm_work_stalls.')
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    stalls = {k: Path(v) for k, v in (s.rsplit("=", 1) for s in args.stalls)}
    read, gains, starts = {"columns": [], "mark": []}, {}, {}
    for group in read:
        for text in getattr(args, group):
            title, folder = text.rsplit("=", 1)
            rows, gains[title], starts[title] = column(args.root, folder, stalls.get(title))
            read[group].append((title, rows))
    if len(set().union(*starts.values())) > 1:
        raise SystemExit("[compare] these results ran with different starts of the arms (rad/s^2; None: up to 10, before 2027-01-01) "
                         f"and can't be compared: {', '.join(f'{k}: {sorted(map(str, v))}' for k, v in starts.items())}")
    out = table(read["columns"], read["mark"])
    out += ("\nTwo numbers are the median and the 95th percentile unless the row says otherwise; the median is judged. Mark: the best "
            "policy's result, the better one of its columns. Better and worse: by more than chance (1 % in each row, so in many rows one "
            "may be wrong). Same: not proven different, which is not equal; behind it the difference to the mark and its standard error. The deploy gate has its own marks. Hand error standing: only where no foot left the ground in the last "
            "2 s (small steps: 2.5 s, and the goal was reached or the step skill had ended). All in PhysX.\n" + f"\nA wish list, no marks: {WISHES}.\n")
    seen = set().union(*gains.values())
    if len(seen) > 1 or None in seen:
        out += f"\n**Not the same arm correction everywhere:** {', '.join(f'{k}: {sorted(map(str, v))}' for k, v in gains.items())}\n"
    elif seen:
        out += f"\nThe arms' learned correction: x {seen.pop():g}.\n"
    for start in set().union(*starts.values()):
        out += f"\nThe arms start {f'gently, with {start:g} rad/s^2, as in GOLEM' if start else 'with up to 10 rad/s^2: the rule before 2027-01-01, GOLEM starts with 3'}.\n"
    if args.out:
        args.out.write_text(out)
    print(out)


if __name__ == "__main__":
    main()
