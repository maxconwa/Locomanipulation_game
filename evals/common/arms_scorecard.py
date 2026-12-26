"""The arms scorecard, whatever ran it (Isaac or MuJoCo): arm goals held in a row, and the scoring of the recorded
wrists.

Per goal (GOAL_S) and wrist, over the hold (the goal's last HOLD_S, after the reach):
  error      the position error at the goal's end (mean of its last END_S) and its mean over the hold; the rotation
             error at the end; the time until the wrist is first within REACH_POS; reached: both wrists held inside a
             tolerance for REACH_HOLD_S at any time in the goal (REACH_TOLS: 5 cm / 20 deg, 5 mm / 5 deg, 1 mm /
             5 deg; and the env's own flag)
  vibration  the fast shake: the wrist's position less its moving average over SMOOTH_S (motion above ~1 / SMOOTH_S
             Hz), RMS over the hold, mm; and the arm joints' speed, RMS over the hold, rad/s
  wobble     the slow sway: the moving-averaged position with the hold's straight-line drift removed, RMS (mm) and its
             largest peak-to-peak along one axis (mm)
  variance   within a hold, the position error's sd over time (mm); across holds, the sd and p90 of the end error
Falls: a goal during which the env reset counts as not reached in every reached share (the shares are of all goals)
and is left out of the error, time, vibration and wobble statistics; fall_rate is the share of goals with one.
Units: the json's numbers are in m, rad and rad/s (end_error_m, end_rot_error_rad, mean, per_arm); the rows in mm
and deg, as their labels say. Reference: the base controller alone (zero arms actions) under the same conditions;
targets: the success criteria, end error <= 4 mm and <= 5 deg.
"""

from __future__ import annotations

import math

import numpy as np

from . import legs_metrics as lm
from .scorecard import Row, num

GOAL_S = 4.0      # s per arm goal: the shortest a training goal lasts
HOLD_S = 2.0      # s: the goal's last part, scored as the hold
END_S = 0.25      # s: the end error's averaging window
SMOOTH_S = 0.1    # s: the moving average that splits vibration (faster) from wobble (slower)
REACH_POS = 0.05  # m: the time-to-reach threshold
REACH_TOLS = {"5cm_20deg": (0.05, 0.35), "5mm_5deg": (0.005, math.radians(5.0)), "1mm_5deg": (0.001, math.radians(5.0)),
              "15mm_0p1rad": (0.015, 0.1)}  # 15 mm / 0.1 rad: lmg_deploy's GoalJudge tolerance (held 1 s here, 0.5 s there)
SETTLE_TOL = (0.015, 0.1)  # m, rad: the settle time's band (both wrists inside it from then to the goal's end)
REACH_HOLD_S = 1.0
TARGET_END_MM, TARGET_END_DEG = 4.0, 5.0  # the success criteria
WALK_LEAD_S = 1.0  # s a walking goal's velocity command is held before the goal is drawn (two command time constants)


def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    """Centred moving average over n samples along axis 0, the ends over what is there."""
    kernel = np.ones(n)
    total = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 0, x)
    count = np.convolve(np.ones(len(x)), kernel, mode="same").reshape((-1,) + (1,) * (x.ndim - 1))
    return total / count


def hold_metrics(err: np.ndarray, pos: np.ndarray, qd: np.ndarray, dt: float) -> dict:
    """One wrist's hold: err (T,) m, pos (T, 3) m, qd (T, 7) rad/s, at dt. Returns its scores (m, rad/s)."""
    smooth = moving_average(pos, max(1, int(round(SMOOTH_S / dt))))
    shake = pos - smooth
    t = np.arange(len(pos), dtype=float)
    slope, offset = np.polyfit(t, smooth, 1)
    sway = smooth - (np.outer(t, slope) + offset)
    return {"hold_error": float(err.mean()), "hold_error_std": float(err.std()),
            "vibration_rms": float(np.sqrt((shake ** 2).sum(1).mean())), "joint_speed_rms": float(np.sqrt((qd ** 2).mean())),
            "wobble_rms": float(np.sqrt((sway ** 2).sum(1).mean())), "wobble_p2p": float((sway.max(0) - sway.min(0)).max())}


def _stats(x: np.ndarray) -> dict:
    """mean, median and p90 of x (NaN when empty)."""
    if x.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "p90": float("nan")}
    return {"mean": float(x.mean()), "median": float(np.median(x)), "p90": float(np.percentile(x, 90))}


def compute(err: np.ndarray, rot_t: np.ndarray, pos: np.ndarray, qd: np.ndarray, fell: np.ndarray, dt: float,
            env_reached: np.ndarray | None = None) -> dict:
    """err, rot_t (N, goals, steps, 2): each wrist's position (m) and rotation (rad) error; pos (N, goals, steps, 2,
    3) world wrist positions; qd (N, goals, steps, 14) arm joint speeds (left arm first); fell (N, goals) bool: the
    env reset during the goal; env_reached (N, goals) the env's own reached flag, if it has one. The module docstring
    says how a fall counts."""
    N, G, steps = err.shape[:3]
    hold, end = int(round(HOLD_S / dt)), int(round(END_S / dt))
    half = qd.shape[-1] // 2
    per = {k: np.zeros((N, G, 2)) for k in
           ("end_error", "hold_error", "hold_error_std", "vibration_rms", "joint_speed_rms", "wobble_rms", "wobble_p2p")}
    reach_t = np.full((N, G, 2), np.nan)
    for e in range(N):
        for g in range(G):
            for a in range(2):
                joints = slice(0, half) if a == 0 else slice(half, None)
                for key, value in hold_metrics(err[e, g, -hold:, a], pos[e, g, -hold:, a], qd[e, g, -hold:, joints], dt).items():
                    per[key][e, g, a] = value
                per["end_error"][e, g, a] = err[e, g, -end:, a].mean()
                within = np.nonzero(err[e, g, :, a] < REACH_POS)[0]
                if len(within):
                    reach_t[e, g, a] = (within[0] + 1) * dt
    keep = ~fell
    held = int(round(REACH_HOLD_S / dt))
    reached_at = {}
    for name, (pos_tol, rot_tol) in REACH_TOLS.items():
        inside = ((err < pos_tol) & (rot_t < rot_tol)).all(axis=-1)
        run = np.apply_along_axis(lambda v: np.convolve(v, np.ones(held), mode="valid").max(), 2, inside.astype(float))
        reached_at[name] = (run >= held) & keep
    # the settle time: from the goal's start until both wrists stay inside SETTLE_TOL to its end (NaN: not settled)
    inside = ((err < SETTLE_TOL[0]) & (rot_t < SETTLE_TOL[1])).all(axis=-1)
    settle_t = np.full((N, G), np.nan)
    for e in range(N):
        for g in range(G):
            if inside[e, g, -1]:
                out = np.nonzero(~inside[e, g])[0]
                settle_t[e, g] = (out[-1] + 1) * dt if len(out) else 0.0
    settle_t = settle_t[keep]
    rot_end = rot_t[:, :, -end:].mean(2)[keep]
    per = {k: v[keep] for k, v in per.items()}
    reach_t = reach_t[keep]

    def mean(x):
        return float(x.mean()) if x.size else float("nan")
    return {"num_envs": N, "goals": G, "holds": int(keep.sum() * 2), "goals_with_reset": int(fell.sum()),
            "fall_rate": float(fell.mean()), "policy_dt": dt,
            "reached": float(reached_at["5cm_20deg"].mean()),
            "env_reached": float((env_reached & keep).mean()) if env_reached is not None else None,
            "reached_at": {name: float(v.mean()) for name, v in reached_at.items()},
            "mean": {**{k: mean(v) for k, v in per.items()}, "end_rot_error": mean(rot_end)},
            "per_arm": {k: [mean(v[..., 0]), mean(v[..., 1])] for k, v in per.items()},
            "end_error_m": _stats(per["end_error"]), "end_rot_error_rad": _stats(rot_end),
            "end_error_std": float(per["end_error"].std()) if keep.any() else float("nan"),
            "end_error_p90": _stats(per["end_error"])["p90"],
            "reach_share": mean(np.isfinite(reach_t).astype(float)),
            # every goal's flag at each tolerance (env-major; a goal with a fall: False): the per-goal records
            "per_goal_reached": {name: v.ravel().tolist() for name, v in reached_at.items()},
            "time_to_reach_median": float(np.nanmedian(reach_t)) if np.isfinite(reach_t).any() else float("nan"),
            "settle_tol": list(SETTLE_TOL), "settled_share": mean(np.isfinite(settle_t).astype(float)),
            "time_to_settle_median": float(np.nanmedian(settle_t)) if np.isfinite(settle_t).any() else float("nan"),
            "time_to_settle_p90": float(np.nanpercentile(settle_t, 90)) if np.isfinite(settle_t).any() else float("nan")}


def legs_tracking(cmd: np.ndarray, vel: np.ndarray, fell: np.ndarray, dt: float, gait_period: float) -> dict:
    """The legs during the arm goals: cmd, vel (N, goals, steps, 3), the velocity command as the policy sees it
    (low-passed) and the pelvis velocity in the yaw frame with the yaw rate (vx, vy, wz), per policy step. Each goal's
    two series are averaged over one stride (gait_period); the error's xy norm (m/s) and yaw-rate magnitude (rad/s),
    mean and p95 over every step of the goals without a fall (legs_metrics.command_tracking)."""
    keep = ~fell
    out = lm.command_tracking(list(cmd[keep]), list(vel[keep]), [np.ones(cmd.shape[2], bool)] * int(keep.sum()),
                              max(1, int(round(gait_period / dt))))
    out["seconds"] = float(keep.sum() * cmd.shape[2] * dt)
    return out


def _tol(res: dict) -> str:
    t = res.get("reach_tol")
    return f"({1000 * t[0]:.0f} mm / {math.degrees(t[1]):.0f} deg, held {REACH_HOLD_S:g} s)" if t else "(held 1 s)"


def _rows_of(res: dict, ref: dict | None, sec: str, prefix: str = "") -> list[Row]:
    m, r = res.get("mean", {}), (ref or {}).get("mean", {})
    at, rr = res.get("reached_at", {}), (ref or {}).get("reached_at", {})
    med, rmed = res.get("end_error_m", {}), (ref or {}).get("end_error_m", {})

    def ref_of(v, scale=1.0):
        return None if ref is None else num(v) * scale
    mm, deg = 1000.0, 180.0 / math.pi
    rows = [
        Row(sec, prefix + "fall_rate", "Fall rate: goals with a fall, share", num(res.get("fall_rate")),
            ref_of((ref or {}).get("fall_rate"))),
        Row(sec, prefix + "reached", "Reached 5 cm / 20 deg held 1 s, share of all goals", num(at.get("5cm_20deg")),
            ref_of(rr.get("5cm_20deg"))),
        Row(sec, prefix + "reached_5mm_5deg", "Reached 5 mm / 5 deg held 1 s, share of all goals",
            num(at.get("5mm_5deg")), ref_of(rr.get("5mm_5deg"))),
        Row(sec, prefix + "reached_1mm_5deg", "Reached 1 mm / 5 deg held 1 s, share of all goals",
            num(at.get("1mm_5deg")), ref_of(rr.get("1mm_5deg"))),
        Row(sec, prefix + "env_reached", "Reached at the env's own tolerance " + _tol(res) + ", share of all goals",
            num(res.get("env_reached")), ref_of((ref or {}).get("env_reached"))),
        Row(sec, prefix + "end_error_mm", "Position error at the goal's end, mean (mm)", num(m.get("end_error")) * mm,
            ref_of(r.get("end_error"), mm), TARGET_END_MM, "le", 2),
        Row(sec, prefix + "end_error_median_mm", "Position error at the goal's end, median (mm)",
            num(med.get("median")) * mm, ref_of(rmed.get("median"), mm), digits=2),
        Row(sec, prefix + "end_rot_error_deg", "Rotation error at the goal's end, mean (deg)",
            num(m.get("end_rot_error")) * deg, ref_of(r.get("end_rot_error"), deg), TARGET_END_DEG, "le", 2),
        Row(sec, prefix + "hold_error_mm", "Position error over the hold, mean (mm)", num(m.get("hold_error")) * mm,
            ref_of(r.get("hold_error"), mm), digits=2),
        Row(sec, prefix + "time_to_reach_s", "Time to within 5 cm, median (s)", num(res.get("time_to_reach_median")),
            ref_of((ref or {}).get("time_to_reach_median")), digits=2),
        Row(sec, prefix + "vibration_mm", "Vibration: wrist shake above ~10 Hz, RMS (mm)",
            num(m.get("vibration_rms")) * mm, ref_of(r.get("vibration_rms"), mm), digits=2),
        Row(sec, prefix + "joint_speed_rms", "Vibration: arm joint speed in the hold, RMS (rad/s)",
            num(m.get("joint_speed_rms")), ref_of(r.get("joint_speed_rms"))),
        Row(sec, prefix + "wobble_mm", "Wobble: slow sway, drift removed, RMS (mm)", num(m.get("wobble_rms")) * mm,
            ref_of(r.get("wobble_rms"), mm), digits=2),
        Row(sec, prefix + "wobble_p2p_mm", "Wobble: largest peak-to-peak (mm)", num(m.get("wobble_p2p")) * mm,
            ref_of(r.get("wobble_p2p"), mm), digits=2),
        Row(sec, prefix + "hold_error_std_mm", "Variance: error sd within a hold (mm)", num(m.get("hold_error_std")) * mm,
            ref_of(r.get("hold_error_std"), mm), digits=2),
        Row(sec, prefix + "end_error_p90_mm", "Variance: end error p90 across holds (mm)",
            num(res.get("end_error_p90")) * mm, ref_of((ref or {}).get("end_error_p90"), mm), digits=2),
        Row(sec, prefix + "goals_with_reset", "Goals with a fall", num(res.get("goals_with_reset")), digits=0),
    ]
    legs, rlegs = res.get("legs_tracking"), (ref or {}).get("legs_tracking") or {}
    if legs:
        rows += [Row(sec, prefix + "legs_lin_err", "Legs: linear velocity error vs the command the policy sees, mean (m/s)",
                     num(legs.get("lin_err_mean")), ref_of(rlegs.get("lin_err_mean"))),
                 Row(sec, prefix + "legs_ang_err", "Legs: angular velocity error vs the command the policy sees, mean (rad/s)",
                     num(legs.get("ang_err_mean")), ref_of(rlegs.get("ang_err_mean")))]
    return rows


def _standing(res: dict) -> str:
    if not res.get("other_policy"):
        return "Standing goals (pelvis pinned)"
    level = res.get("level")
    return ("Standing goals" + (f", on the stance frame at goal level {level}" if level else "")
            + " (the legs policy balancing)")


def rows(res: dict, ref: dict | None = None) -> list[Row]:
    """Rows of compute()'s result (or an older scorecard json); ref: the reference's result under the same
    conditions. With res["level"] the standing goals are named by that curriculum level; a phase's
    "legs_tracking" (legs_tracking()) adds the legs' velocity errors."""
    out = _rows_of(res, ref, _standing(res))
    if "walk" in res:
        out += _rows_of(dict(res["walk"], reach_tol=res.get("reach_tol")), (ref or {}).get("walk"),
                        "Goals while the legs walk (riding on the stance frame)", "walk.")
    if res.get("policy_std_mean") is not None:
        out.append(Row("Policy", "policy_std_mean", "Arms policy action std (exploration noise)",
                       num(res.get("policy_std_mean"))))
    return out


def header(res: dict, ref_path: str | None) -> str:
    kind = ("zero arms actions (the base controller alone)" if res.get("ik_only") else
            "sampled actions" if res.get("stochastic") else "mean actions")
    other = res.get("other_policy")
    lines = [f"# Arms scorecard ({res.get('backend', 'isaac')}): {res.get('run')} @ {res.get('step')}", "",
             f"{res['num_envs']} envs x {res['goals']} arm goals of {GOAL_S:g} s; hold = the last {HOLD_S:g} s; {kind};"
             f" {res['goals_with_reset']} standing goals with a fall.",
             f"Legs: {other if other else 'none, the pelvis pinned'}.",
             f"Reference: {'the base controller alone under the same conditions (' + ref_path + ')' if ref_path else 'none (no IK-only scorecard under these conditions yet)'}."]
    if (res.get("conditions") or {}).get("walk") == "training_with_stands":
        lines.append("Walking phase: the velocity commands as training draws them, stands (the zero command) included.")
    if res.get("code_commit"):
        lines.append(f"Code {res['code_commit']}, conditions {res.get('conditions_hash')}.")
    return "\n".join(lines)


def footer(res: dict) -> str:
    mm = lambda v: f"{1000 * v:.1f}"  # noqa: E731
    p = res.get("per_arm", {})
    lines = ["A goal with a fall counts as not reached in every reached share (shares of all goals) and is left out of"
             " the errors, times, vibration, wobble and variance."]
    if p:
        lines.append(f"Per wrist (left / right): end error {mm(p['end_error'][0])} / {mm(p['end_error'][1])} mm,"
                     f" vibration {mm(p['vibration_rms'][0])} / {mm(p['vibration_rms'][1])} mm, wobble"
                     f" {mm(p['wobble_rms'][0])} / {mm(p['wobble_rms'][1])} mm.")
    lines += ["", f"Run overrides: `{' '.join(res.get('overrides', [])) or '(none)'}`"]
    return "\n".join(lines)


PLOT_KEYS = ["end_error_mm", "end_error_median_mm", "end_rot_error_deg", "hold_error_mm", "reached_5mm_5deg",
             "reached_1mm_5deg", "reached", "fall_rate", "time_to_reach_s", "vibration_mm", "wobble_mm",
             "hold_error_std_mm", "end_error_p90_mm", "goals_with_reset", "policy_std_mean"]
TRAIN_PANELS = [("Metrics/arm_targets/goal_position_error", "Training: goal position error (m)"),
                ("Metrics/arm_targets/goal_orientation_error", "Training: goal rotation error (rad)"),
                ("Reward / Total reward (mean)", "Total reward per episode"),
                ("Episode / Total timesteps (mean)", "Episode length (steps)"),
                ("Policy / Standard deviation (arms)", "Arms policy action std")]
