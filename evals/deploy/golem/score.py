"""Score a GOLEM deploy run (evals/deploy/golem/run.sh's output): did the stack come up and engage, did the robot
stay up, did anything e-stop or fault, did only golem_safety write /lowcmd, and did it follow THE program's moves.

    python -m evals.deploy.golem.score --out <run.sh's output dir> [--gate evals/deploy/gate.yaml]

From the sim's own recording (sim.npz, 50 Hz: the pelvis's pose, the whole qpos; model.mjb for the joints' places)
the truth, not the robot's estimate: per program segment (events.json's marks, sim time), the pelvis velocity in its
yaw frame (central differences over 0.1 s) and yaw rate, resampled to 100 Hz; scored per move (its first second left
out) with the sport-mode tracking code (evals/common/legs_metrics.py): direction cos and turn sense, the gate's
criteria, plus linear and angular error and the feet's lift from the leg angles. Falls: the pelvis tilted past
fall_tilt_rad or under fall_height_m after the band's release. E-stops: golem_safety's estop_command_written or
estop diagnostic lines in launch.log. Faults: a "fault" node state. Arm goals (/grasp_frame_target, drive.py): a goal
is reached when the action ended it REACHED, or when both grasp frames were within arm_reach_m of their targets over
its feedback's last 0.5 s; a goal refused or never answered is not. The unsafe goals after them (goals.py): each must end
FAILED, stopped by the controller's arm guard or refused by it. The goals out of reach (goals.py) must get an answer that is not
REACHED. Leg commands: golem_safety must not report the lower input quiet (its stale.lower_seconds, 0.2 s) from the band's
release to the last goal: a robot that stands on commands that stopped falls. Writes <out>/score.json and score.md; exit 0 when
every check passes.

The harness's own validity (score.json "invalid", the report INVALID; the gate counts the run NOT RUN, not the
policy's FAIL): the program's commanded path, integrated from the pelvis's pose at the program's start, must keep
ROOM_M from the scene's nearest obstacle (GOLEM's scene.npz clearance map; run.sh backs the spawn into open floor);
and a move during which a robot geom touches the scene (contacts.json: robot-environment contacts, the floor not
counted) is INVALID, with the contact's time, and left out of "every move followed".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))  # the repo root
from evals.common import legs_metrics as lm  # noqa: E402
from evals.common import sportmode as S  # noqa: E402
from evals.deploy.golem import controllers  # noqa: E402

GATE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate.yaml")
LEG_NAMES = ["left_hip_yaw_joint", "left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint",
             "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_yaw_joint", "right_hip_pitch_joint",
             "right_hip_roll_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"]
SKIP_S = 1.0
REACHED = 1          # GraspFrameTarget.Result.REACHED
FAILED = 0           # GraspFrameTarget.Result.FAILED
STOPPED = ("arm guard: ", "arm planner: ")  # how the controller's messages start when it stopped or refused a goal at the body (the
                                            # second: until GOLEM #227, whose controller has no planner)
SETTLE_S = 2.0       # s after the last arm goal before the standing counts
LAST_S = 0.5         # s: the feedback window at a goal's end the reach is judged on
ROOM_M = 0.75        # m from the nearest obstacle along the program's path (GOLEM test_sim_stack's GOAL_CLEARANCE: the
                     # footprint's half diagonal + a 0.4 m margin)
PLAN_DT = 0.05       # s: the commanded path's integration step


def yaw_of(q):
    w, x, y, z = q.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rp_of(q):
    w, x, y, z = q.T
    return np.stack([np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                     np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))], 1)


def leg_qpos_addrs(model_path):
    """The 12 leg joints' places in the recorded qpos: from joint_qpos.json (run.sh asks the sim's own mujoco), else
    from model.mjb (needs this mujoco to read that version's file)."""
    names_file = os.path.join(os.path.dirname(model_path), "joint_qpos.json")
    if os.path.isfile(names_file):
        places = json.load(open(names_file))
        out = []
        for n in LEG_NAMES:
            hits = [v for k, v in places.items() if k.endswith(n)]
            if not hits:
                return None
            out.append(hits[0])
        return np.array(out)
    import mujoco
    m = mujoco.MjModel.from_binary_path(model_path)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(m.njnt)]
    out = []
    for n in LEG_NAMES:
        hits = [j for j, name in enumerate(names) if name.endswith(n)]
        if not hits:
            return None
        out.append(int(m.jnt_qposadr[hits[0]]))
    return np.array(out)


def contacts(out_dir: str) -> tuple[list, list]:
    """contacts.json's spans ([first t, last t, steps], sim time) and its first listed contacts ([t, robot geom, scene
    geom, distance]); both empty without the file."""
    path = os.path.join(out_dir, "contacts.json")
    if not os.path.isfile(path):
        return [], []
    c = json.load(open(path))
    return c.get("spans", []), c.get("first", [])


def planned_room(out_dir: str, segs: list, t_end: float, t: np.ndarray, pelvis: np.ndarray,
                 quat: np.ndarray) -> list[float]:
    """Per program segment the least room (m to the nearest obstacle, scene.npz's clearance) along its commanded path,
    the command integrated in the body frame from the pelvis's pose at the program's start; NaN off the map (or no
    map)."""
    path = os.path.join(out_dir, "scene.npz")
    if not os.path.isfile(path):
        return [math.nan] * len(segs)
    scene = np.load(path)
    clearance, origin, res = scene["clearance"], scene["origin"], float(scene["res"])
    t0 = segs[0]["sim"]
    x, y = float(np.interp(t0, t, pelvis[:, 0])), float(np.interp(t0, t, pelvis[:, 1]))
    yaw = float(np.interp(t0, t, np.unwrap(yaw_of(quat))))
    out = []
    for i, e in enumerate(segs):
        dur = (segs[i + 1]["sim"] if i + 1 < len(segs) else t_end) - e["sim"]
        vx, vy, wz = e.get("vx", 0.0), e.get("vy", 0.0), e.get("wz", 0.0)
        room = []
        for _ in range(max(int(math.ceil(dur / PLAN_DT)), 1)):
            row, col = int(math.floor((y - origin[1]) / res)), int(math.floor((x - origin[0]) / res))
            inside = 0 <= row < clearance.shape[0] and 0 <= col < clearance.shape[1]
            room.append(float(clearance[row, col]) if inside else math.nan)
            x += (vx * math.cos(yaw) - vy * math.sin(yaw)) * PLAN_DT
            y += (vx * math.sin(yaw) + vy * math.cos(yaw)) * PLAN_DT
            yaw += wz * PLAN_DT
        out.append(float(np.nanmin(room)) if np.isfinite(room).any() else math.nan)
    return out


def stack_checks(out_dir: str, g: dict, events: list, info: dict, check) -> tuple:
    """The checks every GOLEM run shares, through check(name, ok, detail): engaged, no fault, no e-stop, one /lowcmd writer, no
    fall. Returns the sim's recording, its t, pelvis and quat, and when the robot fell (s of sim time; None: it did not)."""
    released = next((e for e in events if e["name"] == "band_released"), None)
    check("engaged: the band released by the policy node", released is not None,
          f"at sim t {released['sim']:.1f} s" if released else "never (see launch.log)")
    states = [e.get("state", "") for e in events if e["name"] == "node_state"]
    faults = [s for s in states if "fault" in s]
    check("no controller fault", not faults, ", ".join(faults) or f"states: {' -> '.join(states)}")
    estops = []
    if os.path.isfile(os.path.join(out_dir, "launch.log")):
        for line in open(os.path.join(out_dir, "launch.log"), errors="replace"):
            if '"estop_command_written"' in line or "estop diagnostic" in line:
                estops.append(line.strip()[:200])
    check("no e-stop", not estops, f"{len(estops)} line(s); first: {estops[0]}" if estops else "none in launch.log")
    silent = quiet_legs(out_dir, events)
    check("the legs' commands never stopped", not silent, f"{len(silent)} time(s) (golem_safety's input_quiet), first at wall {silent[0]:.2f}"
          if silent else "no input_quiet for the lower body")
    times = tick_times(out_dir, g)
    if times is not None:
        late = [n for n, v in times.items() if v["over_share"] > g["max_tick_over_share"] or v["max_ms"] > g["max_tick_ms"]]
        check("control ticks in time", bool(times) and not late, "; ".join(
            f"{n}: {v['ticks']} ticks, median {v['median_ms']:.1f} ms, {100 * v['over_share']:.1f} % over {g['tick_over_ms']:g} ms, longest {v['max_ms']:.0f}"
            for n, v in times.items()) or "none was recorded")
    writers = info.get("lowcmd_writers") or []
    most = max((len(w[2]) for w in writers), default=0)
    check("one /lowcmd writer", 0 < most <= g["max_lowcmd_writers"],
          f"most at once: {most} ({sorted({n for w in writers for n in w[2]})})")

    sim = np.load(os.path.join(out_dir, "sim.npz"))
    t, pelvis, quat = sim["t"], sim["pelvis"], sim["quat"]
    upz = sim["upz"] if "upz" in sim else np.cos(np.linalg.norm(rp_of(quat), axis=1))
    after = t >= (released["sim"] if released else np.inf)
    fell_mask = after & ((upz < math.cos(g["fall_tilt_rad"])) | (pelvis[:, 2] < g["fall_height_m"]))
    fell_t = float(t[fell_mask][0]) if fell_mask.any() else None
    check("no fall after the release", fell_t is None, f"fell at sim t {fell_t:.1f} s" if fell_t else
          f"pelvis z min {pelvis[after, 2].min():.2f} m" if after.any() else "no samples after a release")
    return sim, t, pelvis, quat, fell_t


def quiet_legs(out_dir: str, events: list) -> list:
    """The wall times golem_safety reported the lower body's input quiet, from the band's release to the end of the drive."""
    wall = {e["name"]: e["wall"] for e in events}
    log = os.path.join(out_dir, "launch.log")
    if "band_released" not in wall or not os.path.isfile(log):
        return []
    times = [float(re.search(r"\[(\d+\.\d+)\]", line).group(1)) for line in open(log, errors="replace")
             if '"input_quiet"' in line and "lowcmd_lower_in" in line]
    return [w for w in times if wall["band_released"] <= w <= wall.get("end", math.inf)]


def tick_times(out_dir: str, g: dict) -> dict | None:
    """{what went on: {ticks, median_ms, over_share, max_ms}} of the control ticks that ran the policy; None for a run from before they
    were recorded, {} when none were though they should have been."""
    from evals.deploy.golem.record_plans.sitecustomize import TICK_STATES
    about, path = (os.path.join(out_dir, n) for n in ("lmg_evals.yaml", "ticks.npy"))
    if not os.path.isfile(about) or "\nticks: recorded" not in open(about).read():
        return None
    rows = np.load(path) if os.path.isfile(path) else np.zeros((0, 3))
    rows = rows[rows[:, 0] > 0.0]
    out = {}
    for k, name in enumerate(TICK_STATES):
        ms = 1e3 * rows[rows[:, 2] == k, 1]
        if len(ms):
            out[name] = {"ticks": len(ms), "median_ms": float(np.median(ms)), "over_share": float((ms > g["tick_over_ms"]).mean()), "max_ms": float(ms.max())}
    return out


def step_times(out_dir: str) -> dict:
    """The split stack's steps (record_plans/sitecustomize.py, STEPS) from the band's release on: {name: {steps, median_ms, p99_ms, max_ms,
    gap_median_ms, gap_p99_ms}}, a gap being from one step's start to the next one's. Reported, not judged."""
    wall = {e["name"]: e["wall"] for e in json.load(open(os.path.join(out_dir, "events.json")))["events"]}
    out = {}
    for path in sorted(p for p in os.listdir(out_dir) if re.fullmatch(r"ticks\.\w+\.npy", p)):
        rows = np.load(os.path.join(out_dir, path))
        rows = rows[(rows[:, 0] > wall.get("band_released", 0.0)) & (rows[:, 0] < wall.get("end", np.inf))]
        if len(rows) > 1:
            ms, gap = 1e3 * rows[:, 1], 1e3 * np.diff(rows[:, 0])
            out[path.split(".")[1]] = {"steps": len(rows), "median_ms": float(np.median(ms)), "p99_ms": float(np.percentile(ms, 99)), "max_ms": float(ms.max()),
                                       "gap_median_ms": float(np.median(gap)), "gap_p99_ms": float(np.percentile(gap, 99))}
    return out


def stood(events: list, t, pelvis, upz, fell_t) -> dict | None:
    """How the robot stood after the last arm goal, from SETTLE_S after it: {"s", "m": the furthest from where it was, "end_m", "tilt_deg":
    the most}; None for a run that did not stand or fell. Reported, not judged."""
    at = {e["name"]: e.get("sim") for e in events}
    if at.get("stood_after_arms") is None or fell_t is not None:
        return None
    seen = (t >= at["arms_end"] + SETTLE_S) & (t <= at["stood_after_arms"])
    if seen.sum() < 2:
        return None
    off = np.linalg.norm(pelvis[seen, :2] - pelvis[seen][0, :2], axis=1)
    return {"s": float(np.ptp(t[seen])), "m": float(off.max()), "end_m": float(off[-1]),
            "tilt_deg": None if upz is None else float(np.degrees(np.arccos(np.clip(upz[seen], -1, 1))).max())}


def extras(result: dict) -> list:
    """The page's lines for what was left out by name, and what is only reported."""
    lines = [f"**Left out: {n}.**" for n in result.get("left_out", [])]
    lines += [f"Steps, {n}: {v['steps']}, taking {v['median_ms']:.1f} ms median, {v['p99_ms']:.1f} (99 %), {v['max_ms']:.0f} longest; {v['gap_median_ms']:.1f} ms "
              f"apart (median), {v['gap_p99_ms']:.1f} (99 %)." for n, v in result.get("steps", {}).items()]
    if result.get("stood"):
        v = result["stood"]
        lines.append(f"Standing after the last arm goal ('prep'): at most {v['m']:.3f} m from where it was in {v['s']:.0f} s, {v['end_m']:.3f} m at the end, tilt at most "
                     f"{v['tilt_deg']:.1f} deg (reported, not judged).")
    lines += [f"Unsafe goal (reported): {n}" for n in result.get("unsafe_goals", [])]
    return [x for line in lines for x in (line, "")]


def score(out_dir: str, gate: dict) -> dict:
    g = gate["golem"]
    ev = json.load(open(os.path.join(out_dir, "events.json")))
    events, info = ev["events"], ev.get("info", {})
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    sim, t, pelvis, quat, fell_t = stack_checks(out_dir, g, events, info, check)

    # the program, at 100 Hz from its first segment to its end (or the fall)
    segs = [e for e in events if e["name"].startswith("segment:")]
    end_ev = next((e for e in events if e["name"] == "program_end"), None)
    result = {"checks": checks, "moves": [], "invalid": []}
    spans, listed = contacts(out_dir)
    if segs:
        t0, t1 = segs[0]["sim"], (end_ev["sim"] if end_ev else float(t[-1]))
        if fell_t is not None:
            t1 = min(t1, fell_t)
        grid = np.arange(t0, t1, S.DT)
        px = np.stack([np.interp(grid, t, pelvis[:, i]) for i in range(3)], 1)
        yaw = np.interp(grid, t, np.unwrap(yaw_of(quat)))
        h = int(round(0.05 / S.DT))
        vw = (np.roll(px, -h, 0) - np.roll(px, h, 0)) / (2 * h * S.DT)
        wz = (np.roll(yaw, -h) - np.roll(yaw, h)) / (2 * h * S.DT)
        c, s = np.cos(yaw), np.sin(yaw)
        vel = np.stack([c * vw[:, 0] + s * vw[:, 1], -s * vw[:, 0] + c * vw[:, 1], wz], 1)[h:-h]
        grid = grid[h:-h]
        cmd = np.zeros((len(grid), 3))
        seg_id = np.full(len(grid), -1)
        for i, e in enumerate(segs):
            m = grid >= e["sim"]
            cmd[m] = (e.get("vx", 0.0), e.get("vy", 0.0), e.get("wz", 0.0))
            seg_id[m] = i
        addrs = leg_qpos_addrs(os.path.join(out_dir, "model.mjb")) if "qpos" in sim else None
        q = (np.stack([np.interp(grid, t, sim["qpos"][:, a]) for a in addrs], 1) if addrs is not None else None)
        rp = np.stack([np.interp(grid, t, rp_of(quat)[:, i]) for i in range(2)], 1)
        step_mask = S.stepping(q) if q is not None else np.ones(len(grid), bool)
        moves, windows = {}, {}
        for i, e in enumerate(segs):
            if e.get("kind") != "move":
                continue
            in_seg = seg_id == i
            start = grid[in_seg][0] if in_seg.any() else None
            moves[e["name"][len("segment:"):]] = in_seg & (grid >= (start or 0) + SKIP_S)
            windows[e["name"][len("segment:"):]] = (e["sim"], segs[i + 1]["sim"] if i + 1 < len(segs) else t1)
        # the harness: room along the commanded path, and the moves the scene touched
        room = planned_room(out_dir, segs, t1, t, pelvis, quat)
        least = float(np.nanmin(room)) if np.isfinite(room).any() else math.nan
        result["room_m"] = least
        if not np.isfinite(least):
            result["invalid"].append("no scene map (scene.npz) over the program's path: its room is unknown")
        elif least < ROOM_M:
            where = segs[int(np.nanargmin(room))]["name"][len("segment:"):]
            result["invalid"].append(f"the program's path comes within {least:.2f} m of an obstacle (at {where}; "
                                     f"needs {ROOM_M} m): not open floor")
        stride = int(round(0.70 / S.DT))
        res = lm.score([cmd], [vel], [np.ones(len(grid), bool)], stride, subsets={k: [v] for k, v in moves.items()})
        result["overall"] = res["tracking_vs_lagged"]
        for name, m in moves.items():
            seg = next(e for e in segs if e["name"] == "segment:" + name)
            tr = res.get("subsets", {}).get(name, {})
            linear, turn = math.hypot(seg.get("vx", 0), seg.get("vy", 0)) > 0.1, abs(seg.get("wz", 0)) > 0.1
            cos, sense = tr.get("cos_v_mean", float("nan")), tr.get("turn_sign_agree", float("nan"))
            ok = (not linear or (np.isfinite(cos) and cos >= g["min_cos_v"])) and \
                 (not turn or (np.isfinite(sense) and sense >= g["min_turn_sense"]))
            w0, w1 = windows[name]
            hit = [sp for sp in spans if sp[0] < w1 and sp[1] >= w0]
            contact = None
            if hit:
                first_t = max(hit[0][0], w0)
                who = next((c[1:3] for c in listed if w0 <= c[0] < w1), None)
                contact = {"t": first_t, "into_move_s": first_t - w0, "geoms": who}
            result["moves"].append({"move": name, "cmd": [seg.get("vx", 0), seg.get("vy", 0), seg.get("wz", 0)],
                                    "seconds": float(m.sum() * S.DT), "cos_v": cos, "turn_sense": sense,
                                    "lin_err": tr.get("lin_err_mean"), "ang_err": tr.get("ang_err_mean"),
                                    "stepping_share": float(step_mask[m].mean()) if m.any() else float("nan"),
                                    "contact": contact, "invalid": contact is not None,
                                    "pass": bool(ok and m.any())})
            if contact is not None:
                result["invalid"].append(
                    f"{name}: the robot touched the scene {contact['into_move_s']:.2f} s into the move (sim t "
                    f"{contact['t']:.2f} s" + (f", {contact['geoms'][0]} on {contact['geoms'][1]}" if contact["geoms"]
                                               else "") + ")")
        # what arrived on /cmd_vel against what the driver meant (another publisher, e.g. Nav2's velocity_smoother,
        # would make the scores the driver's artifact)
        dn = os.path.join(out_dir, "drive.npz")
        if os.path.isfile(dn):
            got = np.load(dn)["cmds"]
            got = got[(got[:, 1] >= t0) & (got[:, 1] <= t1)]
            want = np.array([cmd[max(np.searchsorted(grid, x) - 1, 0)] for x in got[:, 1]]) if len(got) else got
            # a message within 0.1 s of a segment change may be either side of it
            near = np.array([min(abs(x - e["sim"]) for e in segs) < 0.1 for x in got[:, 1]]) if len(got) else []
            off = (np.abs(got[:, 2:5] - want).max(1) > 1e-3) & ~near if len(got) else np.array([])
            check("/cmd_vel carried only the program", len(got) > 0 and off.mean() <= 0.01,
                  f"{int(off.sum())} of {len(got)} messages off the program; publishers"
                  f" {info.get('cmd_vel_publishers')}")
        missing = [mv for mv in moves if not moves[mv].any()]
        valid = [mv for mv in result["moves"] if not mv["invalid"]]
        check("every move followed (cos v, turn sense)", all(mv["pass"] for mv in valid) and not missing,
              ", ".join(f"{mv['move']} cos {mv['cos_v']:.2f} sense {mv['turn_sense']:.2f}"
                        + (" INVALID (contact)" if mv["invalid"] else "") for mv in result["moves"])
              + (f"; never reached: {missing}" if missing else ""))
        if q is not None:
            result["feet"] = lm.foot_stats([q], [rp], [step_mask & (np.abs(cmd).sum(1) > 0)])
    else:
        check("every move followed (cos v, turn sense)", False, "the program never started")
    goals = [e for e in events if e["name"] == "arm_goal"]
    if any(e["name"] == "no_grasp_server" for e in events):
        check("arm goals reached", False, "no /grasp_frame_target server (see launch.log)")
    elif goals:
        data = np.load(os.path.join(out_dir, "lmg_evals.npz"))
        # drive.py's rows: feedback (t, goal, left m, left rad, right m, right rad); results (goal, t0, t1, outcome)
        fb, res = data["feedback"], data["results"]
        reached, details, unsafe, reported, far = [], [], [], [], []
        ended = {e["index"]: str(e.get("message", "")) for e in events if e["name"] == "arm_goal_result"}
        for i, goal in enumerate(goals):
            if goal.get("kind", "gate") == "way":
                continue
            row = res[res[:, 0] == i]
            outcome = int(row[0, 3]) if len(row) else -1
            mine = fb[fb[:, 1] == i] if len(fb) else fb
            last = mine[mine[:, 0] >= mine[-1, 0] - LAST_S] if len(mine) else mine
            if goal.get("kind") == "reported":
                reported.append(f"{goal['skill_goal']}: outcome {outcome}, {ended.get(i, 'no result')[:80]}")
                continue
            if goal.get("kind") == "out_of_reach":
                said = ended.get(i, "no result")
                far.append((outcome != REACHED and said != "no result", f"{goal['skill_goal']}: outcome {outcome}, {said[:80]}"))
                continue
            if goal.get("kind") == "unsafe":
                unsafe.append((outcome == FAILED and ended.get(i, "").startswith(STOPPED), f"{goal['skill_goal']}: outcome {outcome}, {ended.get(i, 'no result')[:80]}"))
                continue
            # each grasp frame's distance to its target (m), the worse arm, over the goal's last LAST_S of feedback
            err = float(np.max(last[:, [2, 4]])) if len(last) else float("nan")
            reached.append(outcome == REACHED or bool(np.isfinite(err) and err <= g["arm_reach_m"]))
            details.append(f"{i}: outcome {outcome}" + (f", {err * 1000:.0f} mm" if np.isfinite(err) else ""))
        result["arm_goals"] = details
        share = float(np.mean(reached))
        check("arm goals reached", share >= g["min_arm_reached"],
              f"{sum(reached)} of {len(reached)} ({'; '.join(details)})")
        if far:
            check("goals out of reach answered, not reached", all(ok for ok, _ in far), "; ".join(text for _, text in far))
        if unsafe and controllers.left_out():
            result["unsafe_goals"] = [text for _, text in unsafe] + reported
        elif unsafe:
            check("unsafe arm goals stopped or refused", all(ok for ok, _ in unsafe),
                  f"{sum(ok for ok, _ in unsafe)} of {len(unsafe)} ({'; '.join(text for _, text in unsafe)})"
                  + (f"; only reported: {'; '.join(reported)}" if reported else ""))
    result["stood"] = stood(events, t, pelvis, sim["upz"] if "upz" in sim else None, fell_t)
    result["left_out"] = controllers.left_out()
    result["steps"] = step_times(out_dir)
    result["valid"] = not result["invalid"]
    result["passed"] = result["valid"] and all(c["pass"] for c in checks)
    return result


def markdown(result: dict, out_dir: str) -> str:
    verdict = "PASS" if result["passed"] else "FAIL" if result.get("valid", True) else "INVALID (harness)"
    lines = [f"# GOLEM deploy run: {verdict}", "", f"Run: `{out_dir}`", ""]
    if result.get("invalid"):
        lines += ["The harness made this run invalid (not a judgement of the policy):", ""]
        lines += [f"- {r}" for r in result["invalid"]] + [""]
    if result.get("room_m") is not None:
        lines += [f"Least room along the program's commanded path: {result['room_m']:.2f} m (needs {ROOM_M} m).", ""]
    meta = os.path.join(out_dir, "lmg_evals.yaml")
    if os.path.isfile(meta):
        lines += ["```", open(meta).read().strip(), "```", ""]
    lines += extras(result)
    lines += ["| Check | Pass | Detail |", "| --- | --- | --- |"]
    lines += [f"| {c['check']} | {'yes' if c['pass'] else '**no**'} | {c['detail']} |" for c in result["checks"]]
    if result["moves"]:
        lines += ["", "| Move | cmd (vx, vy, wz) | s | cos v | turn sense | lin err | ang err | stepping | pass |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        f = lambda v: "—" if v is None or not np.isfinite(v) else f"{v:.3f}"  # noqa: E731
        for m in result["moves"]:
            ok = "INVALID" if m.get("invalid") else "yes" if m["pass"] else "**no**"
            lines.append(f"| {m['move']} | {', '.join(f'{c:+.2f}' for c in m['cmd'])} | {m['seconds']:.1f} |"
                         f" {f(m['cos_v'])} | {f(m['turn_sense'])} | {f(m['lin_err'])} | {f(m['ang_err'])} |"
                         f" {f(m['stepping_share'])} | {ok} |")
    if result.get("feet"):
        ft = result["feet"]
        lines += ["", f"Feet while commanded and stepping: clearance {ft['clearance_median_cm']:.1f} cm (sport mode"
                      f" 5.95), {ft['steps_per_s']:.2f} steps/s (2.78), knee swing {ft['knee_swing_median']:.2f} rad (0.40)."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate", default=GATE)
    a = ap.parse_args()
    result = score(a.out, yaml.safe_load(open(a.gate)))
    with open(os.path.join(a.out, "score.json"), "w") as f:
        json.dump(result, f, indent=1, default=float)
    md = markdown(result, a.out)
    with open(os.path.join(a.out, "score.md"), "w") as f:
        f.write(md)
    print(md)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
