"""Measure every kinematic clip's feasibility on the H1-2 and pass or fail it, with the reason.

Usage:
  python filter_clips.py <clip dir> <report.csv> [--workers N] [--no-trim] [--keep-at-limit] [--redo]

Runs MuJoCo forward kinematics (CPU) on each clip and writes one report row per
clip: whole-clip metrics, the chosen segment free of bad frames (`seg_start`,
`seg_end`, frames [start, end)), `passed` and `reason`. Frame rules mark single
frames bad (sitting, tilt, penetration, a non-foot body on the floor, joint-limit
violations, joint speed over the URDF limit or near golem_safety's estop speed, root
spikes, stairs); the clean segments, longest first, are tried against the clip rules
(duration, flight, airborne share, time at a joint limit) and the first
that passes is kept. With --no-trim the segment must be the whole clip. With
--keep-at-limit the time-at-limit rule only reports (select_clips clamps every clip's
joints into range either way).

"At a limit" is within `limit_margin_rad` of the retarget model's range (GMR's IK
clamps there, so saturation is expected) or of golem_safety's position-target range
(its joint table shrunk by 1 mm, `golem_h12`), per joint; the clip rule takes the
joint that spends the largest share of the segment there. Durations are
(frames - 1) / fps, the time from the first frame to the last, as h12_train's Clip.

Resumable: rows already in the report (or its `.partial` file from an interrupted
run) are kept and their clips not measured again, unless --redo.

Thresholds are the THRESHOLDS block below.
"""

import argparse
import csv
import multiprocessing as mp
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import h12kin

# Feasibility thresholds. The values marked GUESS are not calibrated on retargeted AMASS
# yet: check them against reports/filter_report.csv after the probe run (README).
THRESHOLDS = dict(
    min_duration_s=2.0,  # s, shortest useful segment; GUESS (SuperMimic samples 1-s windows)
    pelvis_z_min=0.70,  # m, lower = sitting, deep squat, kneeling (H1-2 stands at ~1.0)
    pelvis_z_max=1.30,  # m, higher = jumping or a retarget glitch; GUESS
    tilt_max_deg=35.0,  # deg, pelvis z axis from vertical (bending to the floor, lying)
    penetration_m=-0.08,  # m (loosened from -0.05 after the probe: GMR foot jitter reaches -9 cm in clean walks), a foot point lower than this is through the floor
    nonfoot_clearance_m=0.04,  # m, a non-ankle body (shins: knee end) lower than this touches the floor
    airborne_m=0.03,  # m, every point higher than this = no ground contact
    max_flight_s=0.35,  # s, longest airborne run; running flight is ~0.1-0.15 s
    max_airborne_frac=0.5,  # share of frames airborne; GUESS
    limit_margin_rad=np.deg2rad(1.0),  # rad, "at a limit" band inside each range
    max_at_limit_frac=0.5,  # share of the segment one joint may spend at a limit; GUESS
    limit_violation_rad=0.02,  # rad, a joint beyond its range by more is a bad frame
    joint_vel_ratio=1.0,  # |dq/dt| over the URDF velocity limit; above is a bad frame
    golem_vel_ratio=0.9,  # |dq/dt| over golem_safety's estop velocity; above is a bad frame
    root_speed_max=5.0,  # m/s, pelvis speed spike; GUESS (H1-2 commands stop at 1.5)
    root_acc_max=50.0,  # m/s^2, pelvis acceleration spike (retarget glitch); GUESS
    root_angvel_max=12.0,  # rad/s, pelvis angular speed spike; GUESS
    support_window_s=1.0,  # s, window of the running minimum foot height
    support_drift_m=0.07,  # m, |windowed minimum foot height| above = stairs, ramp, box
    dilate_s=0.25,  # s, bad frames grow by this on each side before trimming; GUESS
)

FRAME_RULES = (
    "low_pelvis",
    "high_pelvis",
    "tilt",
    "penetration",
    "nonfoot_contact",
    "limit_violation",
    "joint_vel",
    "golem_vel",
    "root_glitch",
    "support_drift",
)
COLUMNS = [
    "clip",
    "frames",
    "fps",
    "duration_s",
    "passed",
    "reason",
    "seg_start",
    "seg_end",
    "seg_duration_s",
    "pelvis_z_min",
    "pelvis_z_max",
    "tilt_max_deg",
    "foot_low_min",
    "foot_low_median",
    "nonfoot_low_min",
    "airborne_frac",
    "flight_max_s",
    "at_limit_max_frac",
    "worst_limit_joint",
    "limit_violation_max",
    "joint_vel_ratio_max",
    "worst_vel_joint",
    "golem_vel_ratio_max",
    "worst_golem_vel_joint",
    "root_speed_max",
    "root_acc_max",
    "root_angvel_max",
    "support_range",
] + [f"bad_{r}" for r in FRAME_RULES]

_H12 = None


def _h12():
    """Return this process's H12 model, loading it once."""
    global _H12
    if _H12 is None:
        _H12 = h12kin.H12()
    return _H12


def runs(mask):
    """Return [(start, end)] of the True runs of a boolean array, end exclusive."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def dilate(mask, n):
    """Return mask with each True grown by n frames on each side."""
    if n <= 0 or not mask.any():
        return mask
    out = mask.copy()
    for s, e in runs(mask):
        out[max(0, s - n) : e + n] = True
    return out


def running_min(x, n):
    """Return the centered running minimum of x over a window of n frames (clamped at the ends)."""
    half = max(n // 2, 0)
    idx = np.clip(np.arange(len(x))[:, None] + np.arange(-half, half + 1), 0, len(x) - 1)
    return x[idx].min(axis=1)


def frame_metrics(clip, h12, th=THRESHOLDS):
    """Return (per-frame arrays dict, per-frame bad masks dict) for a clip."""
    fps = clip["fps"]
    dt = 1.0 / fps
    q = h12.to_model_order(clip)
    pos, quat = clip["root_pos"], clip["root_quat"]
    foot, nonfoot, low = h12.clip_lowest(clip)
    lowest = low.min(axis=1)
    # Pelvis tilt: angle of the body z axis from world z; R[2,2] = 1 - 2(x^2 + y^2) for wxyz.
    r22 = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    tilt = np.degrees(np.arccos(np.clip(r22, -1.0, 1.0)))
    n = len(pos)
    if n > 1:
        vel = np.gradient(pos, dt, axis=0)
        acc = np.gradient(vel, dt, axis=0)
        qd = np.gradient(q, dt, axis=0)
    else:
        vel = acc = np.zeros_like(pos)
        qd = np.zeros_like(q)
    angvel = np.linalg.norm(h12kin.angular_velocity_world(quat, dt), axis=1)
    speed, accel = np.linalg.norm(vel, axis=1), np.linalg.norm(acc, axis=1)
    margin = th["limit_margin_rad"]
    at_limit = (
        (q < h12.lower + margin)
        | (q > h12.upper - margin)
        | (q < h12.golem_lower + margin)
        | (q > h12.golem_upper - margin)
    )
    violation = np.maximum(h12.lower - q, q - h12.upper).clip(min=0.0)
    vel_ratio = np.abs(qd) / h12.vel_limit
    golem_vel_ratio = np.abs(qd) / h12.golem_vel_estop
    support = running_min(foot, max(1, int(round(th["support_window_s"] * fps))))
    per = dict(
        pelvis_z=pos[:, 2],
        tilt=tilt,
        foot=foot,
        nonfoot=nonfoot,
        lowest=lowest,
        speed=speed,
        accel=accel,
        angvel=angvel,
        at_limit=at_limit,
        violation=violation,
        vel_ratio=vel_ratio,
        golem_vel_ratio=golem_vel_ratio,
        support=support,
        airborne=lowest > th["airborne_m"],
    )
    bad = dict(
        low_pelvis=pos[:, 2] < th["pelvis_z_min"],
        high_pelvis=pos[:, 2] > th["pelvis_z_max"],
        tilt=tilt > th["tilt_max_deg"],
        penetration=foot < th["penetration_m"],
        nonfoot_contact=nonfoot < th["nonfoot_clearance_m"],
        limit_violation=violation.max(axis=1) > th["limit_violation_rad"],
        joint_vel=vel_ratio.max(axis=1) > th["joint_vel_ratio"],
        golem_vel=golem_vel_ratio.max(axis=1) > th["golem_vel_ratio"],
        root_glitch=(speed > th["root_speed_max"]) | (accel > th["root_acc_max"]) | (angvel > th["root_angvel_max"]),
        support_drift=np.abs(support) > th["support_drift_m"],
    )
    return per, bad


def clip_rules(per, s, e, fps, th=THRESHOLDS, keep_at_limit=False):
    """Return the first clip-rule failure of frames [s, e) as a string, or ''."""
    if (e - s - 1) / fps < th["min_duration_s"]:
        return "too_short"
    air = per["airborne"][s:e]
    flight = max((b - a for a, b in runs(air)), default=0) / fps
    if flight > th["max_flight_s"]:
        return "flight"
    if air.mean() > th["max_airborne_frac"]:
        return "airborne"
    if not keep_at_limit and per["at_limit"][s:e].mean(axis=0).max() > th["max_at_limit_frac"]:
        return "at_limit"
    return ""


def worst(values, names):
    """Return (max of values (T, N), the joint name holding it, or '' when the max is 0)."""
    top = float(values.max()) if values.size else 0.0
    return top, (names[int(values.max(axis=0).argmax())] if top > 0.0 else "")


def evaluate(clip, h12, trim=True, th=THRESHOLDS, keep_at_limit=False):
    """Return the report row (without the clip path) for a loaded clip.

    The clean segments are tried longest first; the first that passes the clip rules
    is the clip's segment. When none passes, the row names the longest segment and
    its failure, or the frame rule that removed the most frames when no segment is
    long enough.
    """
    fps = clip["fps"]
    n = len(clip["root_pos"])
    per, bad = frame_metrics(clip, h12, th)
    any_bad = np.zeros(n, bool)
    for m in bad.values():
        any_bad |= m
    if trim:
        good = ~dilate(any_bad, int(round(th["dilate_s"] * fps)))
        segs = sorted(runs(good), key=lambda r: (r[0] - r[1], r[0]))
    else:
        segs = [(0, n)] if not any_bad.any() else []
    seg, reason = None, ""
    for a, b in segs:
        r = clip_rules(per, a, b, fps, th, keep_at_limit)
        if r == "":
            seg, reason = (a, b), ""
            break
        if seg is None:
            seg, reason = (a, b), r
    s, e = (int(seg[0]), int(seg[1])) if seg else (0, 0)
    if e <= s or reason == "too_short":
        # Name the frame rule that removed the most frames as the cause.
        counts = {k: int(v.sum()) for k, v in bad.items()}
        top = max(counts, key=counts.get)
        reason = top if counts[top] > 0 else "too_short"
        if (n - 1) / fps < th["min_duration_s"]:
            reason = "too_short"
    air = per["airborne"]
    names = h12.joint_names
    at_limit_frac, limit_joint = worst(per["at_limit"].mean(axis=0, keepdims=True), names)
    vel_max, vel_joint = worst(per["vel_ratio"], names)
    golem_max, golem_joint = worst(per["golem_vel_ratio"], names)
    row = dict(
        frames=n,
        fps=round(fps, 4),
        duration_s=round((n - 1) / fps, 3),
        passed=int(reason == ""),
        reason=reason,
        seg_start=s,
        seg_end=e,
        seg_duration_s=round(max(e - s - 1, 0) / fps, 3),
        pelvis_z_min=per["pelvis_z"].min(),
        pelvis_z_max=per["pelvis_z"].max(),
        tilt_max_deg=per["tilt"].max(),
        foot_low_min=per["foot"].min(),
        foot_low_median=float(np.median(per["foot"])),
        nonfoot_low_min=per["nonfoot"].min(),
        airborne_frac=air.mean(),
        flight_max_s=max((b - a for a, b in runs(air)), default=0) / fps,
        at_limit_max_frac=at_limit_frac,
        worst_limit_joint=limit_joint,
        limit_violation_max=per["violation"].max(),
        joint_vel_ratio_max=vel_max,
        worst_vel_joint=vel_joint,
        golem_vel_ratio_max=golem_max,
        worst_golem_vel_joint=golem_joint,
        root_speed_max=per["speed"].max(),
        root_acc_max=per["accel"].max(),
        root_angvel_max=per["angvel"].max(),
        support_range=per["support"].max() - per["support"].min(),
    )
    for k, v in bad.items():
        row[f"bad_{k}"] = v.mean()
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}


def evaluate_path(args):
    """Evaluate one clip file; return its row with `clip` set (reason `load_error` on failure)."""
    path, rel, trim, keep_at_limit = args
    h12 = _h12()  # outside the try: a model that does not load stops the stage
    try:
        row = evaluate(h12kin.load_clip(path), h12, trim, keep_at_limit=keep_at_limit)
    except Exception as e:  # one unreadable clip must not stop the batch
        print(f"filter_clips: {path}: {type(e).__name__}: {e}", file=sys.stderr)
        row = {"passed": 0, "reason": "load_error"}
    row["clip"] = rel
    return row


def read_report(path, require_columns=False):
    """Return {clip: row} from a report CSV, or {} when it does not exist.

    With require_columns, a report written with other columns (an older version of
    this script) also gives {}, so its clips are measured again.
    """
    path = pathlib.Path(path)
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = {r["clip"]: r for r in reader}
        if require_columns and reader.fieldnames != COLUMNS:
            print(f"filter_clips: {path} has other columns; measuring its clips again", file=sys.stderr)
            return {}
    return rows


def write_report(path, rows):
    """Write rows to a report CSV atomically, sorted by clip."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["clip"]):
            w.writerow(r)
    os.replace(tmp, path)


def main(argv=None):
    """Measure every clip under the directory and write the report."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips")
    ap.add_argument("report")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--no-trim", action="store_true")
    ap.add_argument(
        "--keep-at-limit", action="store_true", help="report time at joint limits without failing clips on it"
    )
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args(argv)
    h12kin.H12()  # load the model (and its limits) here first, so a missing file stops the stage
    root, report = pathlib.Path(a.clips), pathlib.Path(a.report)
    partial = report.with_name(report.name + ".partial")
    done = {} if a.redo else {**read_report(report, True), **read_report(partial, True)}
    files = sorted(p for p in root.rglob("*.npz") if p.is_file() and not p.name.startswith("."))
    present = {str(p.relative_to(root)) for p in files}
    done = {k: v for k, v in done.items() if k in present}
    jobs = [
        (p, str(p.relative_to(root)), not a.no_trim, a.keep_at_limit)
        for p in files
        if str(p.relative_to(root)) not in done
    ]
    rows = list(done.values())
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(partial, "a", newline="") as pf, mp.Pool(a.workers, maxtasksperchild=500) as pool:
        w = csv.DictWriter(pf, fieldnames=COLUMNS, extrasaction="ignore")
        if pf.tell() == 0:
            w.writeheader()
        for row in pool.imap_unordered(evaluate_path, jobs, chunksize=4):
            rows.append(row)
            w.writerow(row)
            pf.flush()
    write_report(report, rows)
    partial.unlink(missing_ok=True)
    passed = [r for r in rows if str(r["passed"]) == "1"]
    reasons = {}
    for r in rows:
        if str(r["passed"]) != "1":
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    hours = sum(float(r["seg_duration_s"]) for r in passed) / 3600
    print(
        f"filter_clips: {len(rows)} clips ({len(jobs)} measured now), {len(passed)} pass "
        f"({hours:.2f} h kept); failures: "
        + (", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])) or "none")
    )
    print(f"filter_clips: report {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
