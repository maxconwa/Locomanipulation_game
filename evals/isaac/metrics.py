"""Pure-NumPy metric trackers and Markdown/JSON reporting for PhysX evaluations.

Zero simulator imports so every metric and edge case can be unit-tested on CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _safe_mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if x.size > 0 else float("nan")


def _safe_median(x: np.ndarray) -> float:
    return float(np.median(x)) if x.size > 0 else float("nan")


def _safe_p95(x: np.ndarray) -> float:
    return float(np.percentile(x, 95)) if x.size > 0 else float("nan")


def _fmt(v: float | None, spec: str = ".3f", suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:{spec}}{suffix}"


# ---------------------------------------------------------------------------
# 1. Lower-body velocity command tracking
# ---------------------------------------------------------------------------

class LowerBodyTracker:
    """Tracks stride-averaged velocity tracking error, direction, turn sense, standing speed, falls, and e-stops."""

    def __init__(
        self,
        num_envs: int,
        dt: float,
        stride_s: float = 0.7,
        settle_s: float = 1.0,
        stand_eps: float = 0.03,
    ):
        self.n = num_envs
        self.dt = float(dt)
        self.win = max(1, int(round(stride_s / dt)))
        self.settle_steps = int(round(settle_s / dt))
        self.stand_eps = float(stand_eps)

        self._cmd_buf = np.zeros((num_envs, self.win, 3), dtype=np.float64)
        self._vel_buf = np.zeros((num_envs, self.win, 3), dtype=np.float64)
        self._age = np.zeros(num_envs, dtype=np.int64)
        self._fell_ever = np.zeros(num_envs, dtype=bool)
        self._estop_ever = np.zeros(num_envs, dtype=bool)
        self._estop_legs_ever = np.zeros(num_envs, dtype=bool)
        self._estop_arms_ever = np.zeros(num_envs, dtype=bool)
        self._total_falls = 0

        self._lin_err: list[np.ndarray] = []
        self._lin_err_walk: list[np.ndarray] = []
        self._ang_err: list[np.ndarray] = []
        self._stand_speed: list[np.ndarray] = []
        self._dir_cos: list[np.ndarray] = []
        self._turn_ok: list[np.ndarray] = []

    def new_segment(self) -> None:
        """Clear stride buffers and restart settle counter at a command change (preserves fall/estop history)."""
        self._age[:] = 0
        self._cmd_buf[:] = 0.0
        self._vel_buf[:] = 0.0

    def step(
        self,
        cmd_b: np.ndarray,            # (N, 3) commanded (vx, vy, wz) seen by policy
        meas_vel_b: np.ndarray,       # (N, 3) measured body-frame (vx, vy, wz)
        fell: np.ndarray,             # (N,) bool terminated this step
        estop: np.ndarray,            # (N,) bool GOLEM e-stop tripped this step
        estop_legs: np.ndarray | None = None,
        estop_arms: np.ndarray | None = None,
        reset_mask: np.ndarray | None = None,
    ) -> None:
        cmd_b = np.asarray(cmd_b, dtype=np.float64)
        meas_vel_b = np.asarray(meas_vel_b, dtype=np.float64)
        fell = np.asarray(fell, dtype=bool)
        estop = np.asarray(estop, dtype=bool)

        self._fell_ever |= fell
        self._total_falls += int(fell.sum())
        self._estop_ever |= estop
        if estop_legs is not None:
            self._estop_legs_ever |= np.asarray(estop_legs, dtype=bool)
        if estop_arms is not None:
            self._estop_arms_ever |= np.asarray(estop_arms, dtype=bool)

        # Shift stride ring buffer
        self._cmd_buf[:, :-1, :] = self._cmd_buf[:, 1:, :]
        self._vel_buf[:, :-1, :] = self._vel_buf[:, 1:, :]
        self._cmd_buf[:, -1, :] = cmd_b
        self._vel_buf[:, -1, :] = meas_vel_b
        self._age += 1

        ready = (self._age >= max(self.win, self.settle_steps)) & ~fell
        if np.any(ready):
            c_mean = self._cmd_buf[ready].mean(axis=1)   # (M, 3)
            v_mean = self._vel_buf[ready].mean(axis=1)   # (M, 3)

            lin_e = np.linalg.norm(v_mean[:, :2] - c_mean[:, :2], axis=1)
            ang_e = np.abs(v_mean[:, 2] - c_mean[:, 2])
            self._lin_err.append(lin_e)
            self._ang_err.append(ang_e)

            c_lin_norm = np.linalg.norm(c_mean[:, :2], axis=1)
            c_all_norm = np.linalg.norm(c_mean, axis=1)

            moving = c_lin_norm >= 0.05
            if np.any(moving):
                self._lin_err_walk.append(lin_e[moving])

            stand = c_all_norm < self.stand_eps
            if np.any(stand):
                self._stand_speed.append(np.linalg.norm(v_mean[stand, :2], axis=1))

            dir_mask = c_lin_norm >= 0.08
            if np.any(dir_mask):
                v_xy = v_mean[dir_mask, :2]
                c_xy = c_mean[dir_mask, :2]
                v_n = np.linalg.norm(v_xy, axis=1)
                c_n = np.linalg.norm(c_xy, axis=1)
                cos = np.where(v_n > 1e-4, np.sum(v_xy * c_xy, axis=1) / np.maximum(v_n * c_n, 1e-8), 0.0)
                self._dir_cos.append(np.clip(cos, -1.0, 1.0))

            turn_mask = np.abs(c_mean[:, 2]) >= 0.15
            if np.any(turn_mask):
                ok = (np.sign(v_mean[turn_mask, 2]) == np.sign(c_mean[turn_mask, 2])).astype(np.float64)
                self._turn_ok.append(ok)

        cleared = fell if reset_mask is None else (fell | np.asarray(reset_mask, dtype=bool))
        if np.any(cleared):
            self._age[cleared] = 0
            self._cmd_buf[cleared] = 0.0
            self._vel_buf[cleared] = 0.0

    def summary(self) -> dict:
        cat = lambda xs: np.concatenate(xs) if xs else np.empty(0, dtype=np.float64)  # noqa: E731
        lin = cat(self._lin_err)
        lin_w = cat(self._lin_err_walk)
        ang = cat(self._ang_err)
        stand = cat(self._stand_speed)
        cos = cat(self._dir_cos)
        turn = cat(self._turn_ok)
        return {
            "num_envs": self.n,
            "samples": int(lin.size),
            "lin_vel_err_mean_mps": _safe_mean(lin),
            "lin_vel_err_median_mps": _safe_median(lin),
            "lin_vel_err_walk_mean_mps": _safe_mean(lin_w),
            "ang_vel_err_mean_rads": _safe_mean(ang),
            "ang_vel_err_median_rads": _safe_median(ang),
            "direction_cos": _safe_mean(cos),
            "turn_sense": _safe_mean(turn),
            "stand_speed_mps": _safe_mean(stand),
            "falls": int(self._total_falls),
            "fall_rate": float(self._fell_ever.mean()),
            "estop_rate": float(self._estop_ever.mean()),
            "estop_legs_rate": float(self._estop_legs_ever.mean()),
            "estop_arms_rate": float(self._estop_arms_ever.mean()),
        }


# ---------------------------------------------------------------------------
# 2. Upper-body end-effector goal tracking (standing & walking)
# ---------------------------------------------------------------------------

@dataclass
class GoalRecord:
    fell: bool
    estop: bool
    estop_arms: bool
    estop_legs: bool
    needs_legs: bool
    z_offset_m: float
    end_pos_err_mm: float          # mean across L/R wrists over final end_window_s
    end_pos_max_mm: float          # max(L, R) over final end_window_s
    end_rot_err_deg: float         # mean across L/R wrists over final end_window_s
    reached_50mm_20deg: bool
    reached_15mm_01rad: bool
    reached_5mm_5deg: bool
    time_to_15mm_s: float          # NaN if never reached
    jitter_mm: float               # RMS step-to-step error change over final end_window_s
    crouch_height_err_cm: float    # |pelvis_z - (stance_h + z_offset)| * 100 for needs_legs, else NaN


class ArmGoalTracker:
    """Tracks per-goal end-effector position/orientation accuracy, reach rates, settle time, jitter, and crouch."""

    def __init__(
        self,
        num_envs: int,
        dt: float,
        hold_s: float = 0.5,
        end_window_s: float = 0.5,
        stance_height: float = 0.9798,
    ):
        self.n = num_envs
        self.dt = float(dt)
        self.hold_steps = max(1, int(round(hold_s / dt)))
        self.end_steps = max(1, int(round(end_window_s / dt)))
        self.stance_height = float(stance_height)
        self.records: list[GoalRecord] = []
        self._reset_window_buffers()

    def _reset_window_buffers(self) -> None:
        n = self.n
        self._step = 0
        self._active = np.zeros(n, dtype=bool)
        self._needs_legs = np.zeros(n, dtype=bool)
        self._z_offset = np.zeros(n, dtype=np.float64)
        self._fell = np.zeros(n, dtype=bool)
        self._estop = np.zeros(n, dtype=bool)
        self._estop_arms = np.zeros(n, dtype=bool)
        self._estop_legs = np.zeros(n, dtype=bool)

        self._h50 = np.zeros(n, dtype=np.int64)
        self._h15 = np.zeros(n, dtype=np.int64)
        self._h5 = np.zeros(n, dtype=np.int64)
        self._r50 = np.zeros(n, dtype=bool)
        self._r15 = np.zeros(n, dtype=bool)
        self._r5 = np.zeros(n, dtype=bool)
        self._t15 = np.full(n, np.nan, dtype=np.float64)

        self._pos_hist: list[np.ndarray] = []     # each (N, 2) m
        self._rot_hist: list[np.ndarray] = []     # each (N, 2) rad
        self._pz_hist: list[np.ndarray] = []      # each (N,) m

    def start_goals(
        self,
        active: np.ndarray,
        needs_legs: np.ndarray,
        z_offset_m: np.ndarray,
    ) -> None:
        """Begin a new synchronized goal window across all envs."""
        self._reset_window_buffers()
        self._active = np.asarray(active, dtype=bool).copy()
        self._needs_legs = np.asarray(needs_legs, dtype=bool).copy()
        self._z_offset = np.asarray(z_offset_m, dtype=np.float64).copy()

    def step(
        self,
        pos_err_m: np.ndarray,     # (N, 2) L/R wrist position error in meters
        rot_err_rad: np.ndarray,   # (N, 2) L/R wrist rotation error in radians
        pelvis_z_m: np.ndarray,    # (N,) pelvis height above ground in meters
        fell: np.ndarray,          # (N,) bool
        estop: np.ndarray,         # (N,) bool
        estop_arms: np.ndarray | None = None,
        estop_legs: np.ndarray | None = None,
    ) -> None:
        pos_err_m = np.asarray(pos_err_m, dtype=np.float64)
        rot_err_rad = np.asarray(rot_err_rad, dtype=np.float64)
        pelvis_z_m = np.asarray(pelvis_z_m, dtype=np.float64)
        fell = np.asarray(fell, dtype=bool)
        estop = np.asarray(estop, dtype=bool)

        self._fell |= fell
        self._estop |= estop
        self._estop_arms |= estop if estop_arms is None else np.asarray(estop_arms, dtype=bool)
        if estop_legs is not None:
            self._estop_legs |= np.asarray(estop_legs, dtype=bool)
        self._step += 1

        alive = self._active & ~self._fell
        max_p = np.max(pos_err_m, axis=1)
        max_r = np.max(rot_err_rad, axis=1)

        in50 = alive & (max_p <= 0.050) & (max_r <= math.radians(20.0))
        in15 = alive & (max_p <= 0.015) & (max_r <= 0.1)
        in5 = alive & (max_p <= 0.005) & (max_r <= math.radians(5.0))

        self._h50 = np.where(in50, self._h50 + 1, 0)
        self._h15 = np.where(in15, self._h15 + 1, 0)
        self._h5 = np.where(in5, self._h5 + 1, 0)

        self._r50 |= self._h50 >= self.hold_steps
        newly15 = (self._h15 >= self.hold_steps) & ~self._r15
        self._r15 |= newly15
        self._t15[newly15] = self._step * self.dt
        self._r5 |= self._h5 >= self.hold_steps

        self._pos_hist.append(pos_err_m.copy())
        self._rot_hist.append(rot_err_rad.copy())
        self._pz_hist.append(pelvis_z_m.copy())

    def finish_goals(self) -> None:
        """Finalize the current goal window and append GoalRecords for every active env."""
        if not self._pos_hist:
            return
        pos_tail = np.stack(self._pos_hist[-self.end_steps:], axis=0)   # (T, N, 2)
        rot_tail = np.stack(self._rot_hist[-self.end_steps:], axis=0)   # (T, N, 2)
        pz_tail = np.stack(self._pz_hist[-self.end_steps:], axis=0)     # (T, N)

        for i in range(self.n):
            if not self._active[i]:
                continue
            fell = bool(self._fell[i])
            if fell:
                end_pos_mm = float("nan")
                end_max_mm = float("nan")
                end_rot_deg = float("nan")
                jitter_mm = float("nan")
                crouch_cm = float("nan")
            else:
                p_mm = pos_tail[:, i, :] * 1000.0
                r_deg = np.degrees(rot_tail[:, i, :])
                end_pos_mm = float(p_mm.mean())
                end_max_mm = float(p_mm.max(axis=1).mean())
                end_rot_deg = float(r_deg.mean())
                jitter_mm = float(np.sqrt(np.mean(np.diff(p_mm, axis=0) ** 2))) if p_mm.shape[0] > 1 else 0.0
                if self._needs_legs[i]:
                    target_z = self.stance_height + float(self._z_offset[i])
                    crouch_cm = float(abs(pz_tail[:, i].mean() - target_z) * 100.0)
                else:
                    crouch_cm = float("nan")

            self.records.append(
                GoalRecord(
                    fell=fell,
                    estop=bool(self._estop[i]),
                    estop_arms=bool(self._estop_arms[i]),
                    estop_legs=bool(self._estop_legs[i]),
                    needs_legs=bool(self._needs_legs[i]),
                    z_offset_m=float(self._z_offset[i]),
                    end_pos_err_mm=end_pos_mm,
                    end_pos_max_mm=end_max_mm,
                    end_rot_err_deg=end_rot_deg,
                    reached_50mm_20deg=(False if fell else bool(self._r50[i])),
                    reached_15mm_01rad=(False if fell else bool(self._r15[i])),
                    reached_5mm_5deg=(False if fell else bool(self._r5[i])),
                    time_to_15mm_s=(float("nan") if fell else float(self._t15[i])),
                    jitter_mm=jitter_mm,
                    crouch_height_err_cm=crouch_cm,
                )
            )

    @staticmethod
    def _aggregate(recs: list[GoalRecord]) -> dict:
        n = len(recs)
        if n == 0:
            return {"goals": 0}
        ok = [r for r in recs if not r.fell]
        pos_mm = np.array([r.end_pos_err_mm for r in ok], dtype=np.float64)
        max_mm = np.array([r.end_pos_max_mm for r in ok], dtype=np.float64)
        rot_deg = np.array([r.end_rot_err_deg for r in ok], dtype=np.float64)
        jit_mm = np.array([r.jitter_mm for r in ok], dtype=np.float64)
        t15 = np.array([r.time_to_15mm_s for r in ok if not math.isnan(r.time_to_15mm_s)], dtype=np.float64)
        crouch = np.array([r.crouch_height_err_cm for r in ok if not math.isnan(r.crouch_height_err_cm)], dtype=np.float64)
        return {
            "goals": n,
            "falls": sum(int(r.fell) for r in recs),
            "fall_rate": sum(int(r.fell) for r in recs) / n,
            "estop_rate": sum(int(r.estop) for r in recs) / n,
            "estop_arms_rate": sum(int(r.estop_arms) for r in recs) / n,
            "estop_legs_rate": sum(int(r.estop_legs) for r in recs) / n,
            "end_pos_err_mean_mm": _safe_mean(pos_mm),
            "end_pos_err_median_mm": _safe_median(pos_mm),
            "end_pos_max_mean_mm": _safe_mean(max_mm),
            "end_rot_err_mean_deg": _safe_mean(rot_deg),
            "end_rot_err_median_deg": _safe_median(rot_deg),
            "reached_50mm_20deg": sum(int(r.reached_50mm_20deg) for r in recs) / n,
            "reached_15mm_01rad": sum(int(r.reached_15mm_01rad) for r in recs) / n,
            "reached_5mm_5deg": sum(int(r.reached_5mm_5deg) for r in recs) / n,
            "time_to_15mm_mean_s": _safe_mean(t15),
            "jitter_mean_mm": _safe_mean(jit_mm),
            "crouch_height_err_mean_cm": _safe_mean(crouch),
        }

    def summary(self) -> dict:
        out = self._aggregate(self.records)
        in_reach = [r for r in self.records if not r.needs_legs]
        crouch = [r for r in self.records if r.needs_legs]
        out["in_reach"] = self._aggregate(in_reach)
        out["crouch"] = self._aggregate(crouch)
        return out


# ---------------------------------------------------------------------------
# 3. Gantry release stress test
# ---------------------------------------------------------------------------

class GantryStressTracker:
    """Tracks falls, e-stops (from first foot contact), post-release tilt/height/drift, and peak foot load."""

    def __init__(
        self,
        num_envs: int,
        dt: float,
        stance_height: float = 0.9798,
        settle_after_release_s: float = 2.0,
        contact_threshold_n: float = 20.0,
        max_pitch_deg: float = 5.0,
        max_roll_deg: float = 5.0,
    ):
        self.n = num_envs
        self.dt = float(dt)
        self.stance_height = float(stance_height)
        self.settle_after_s = float(settle_after_release_s)
        self.contact_n = float(contact_threshold_n)
        self.max_pitch_deg = float(max_pitch_deg)
        self.max_roll_deg = float(max_roll_deg)

        self._fell = np.zeros(num_envs, dtype=bool)
        self._ever_contact = np.zeros(num_envs, dtype=bool)
        self._estop_after_contact = np.zeros(num_envs, dtype=bool)
        self._estop_legs = np.zeros(num_envs, dtype=bool)
        self._estop_arms = np.zeros(num_envs, dtype=bool)

        self._released = np.zeros(num_envs, dtype=bool)
        self._t_since_release = np.zeros(num_envs, dtype=np.float64)
        self._release_xy = np.zeros((num_envs, 2), dtype=np.float64)
        self._max_drift_m = np.zeros(num_envs, dtype=np.float64)
        self._peak_foot_n = np.zeros(num_envs, dtype=np.float64)

        self._pitch_deg: list[np.ndarray] = []
        self._roll_deg: list[np.ndarray] = []
        self._height_err_cm: list[np.ndarray] = []
        self._tilt_sum_deg = np.zeros((2, num_envs))  # signed pitch and roll over the settled stance, per robot
        self._tilt_steps = np.zeros(num_envs)

    def step(
        self,
        support_share: np.ndarray,     # (N,) gantry weight share in [0, 1]
        pelvis_pos_rel: np.ndarray,    # (N, 3) pelvis (x, y, z_above_ground)
        roll_rad: np.ndarray,          # (N,)
        pitch_rad: np.ndarray,         # (N,)
        foot_force_z_n: np.ndarray,    # (N, 2) normal z force per foot (N)
        fell: np.ndarray,              # (N,) bool
        estop: np.ndarray,             # (N,) bool
        estop_legs: np.ndarray | None = None,
        estop_arms: np.ndarray | None = None,
    ) -> None:
        support_share = np.asarray(support_share, dtype=np.float64)
        pelvis_pos_rel = np.asarray(pelvis_pos_rel, dtype=np.float64)
        roll_rad = np.asarray(roll_rad, dtype=np.float64)
        pitch_rad = np.asarray(pitch_rad, dtype=np.float64)
        foot_force_z_n = np.asarray(foot_force_z_n, dtype=np.float64)
        fell = np.asarray(fell, dtype=bool)
        estop = np.asarray(estop, dtype=bool)

        total_foot_n = np.sum(np.maximum(foot_force_z_n, 0.0), axis=1)
        self._ever_contact |= total_foot_n >= self.contact_n
        self._peak_foot_n = np.maximum(self._peak_foot_n, np.max(foot_force_z_n, axis=1))

        alive_before = ~self._fell
        self._fell |= fell
        gated_estop = alive_before & self._ever_contact
        self._estop_after_contact |= gated_estop & estop
        if estop_legs is not None:
            self._estop_legs |= gated_estop & np.asarray(estop_legs, dtype=bool)
        if estop_arms is not None:
            self._estop_arms |= gated_estop & np.asarray(estop_arms, dtype=bool)

        newly_released = (~self._released) & (support_share <= 1e-6)
        if np.any(newly_released):
            self._released[newly_released] = True
            self._release_xy[newly_released] = pelvis_pos_rel[newly_released, :2]

        free_alive = self._released & ~self._fell
        self._t_since_release[free_alive] += self.dt
        if np.any(free_alive):
            drift = np.linalg.norm(pelvis_pos_rel[free_alive, :2] - self._release_xy[free_alive], axis=1)
            self._max_drift_m[free_alive] = np.maximum(self._max_drift_m[free_alive], drift)

        settled = free_alive & (self._t_since_release >= self.settle_after_s)
        if np.any(settled):
            self._tilt_sum_deg[:, settled] += np.degrees(np.stack([pitch_rad[settled], roll_rad[settled]]))
            self._tilt_steps[settled] += 1
            self._pitch_deg.append(np.abs(np.degrees(pitch_rad[settled])))
            self._roll_deg.append(np.abs(np.degrees(roll_rad[settled])))
            self._height_err_cm.append(np.abs(pelvis_pos_rel[settled, 2] - self.stance_height) * 100.0)

    def summary(self) -> dict:
        cat = lambda xs: np.concatenate(xs) if xs else np.empty(0, dtype=np.float64)  # noqa: E731
        pitch = cat(self._pitch_deg)
        roll = cat(self._roll_deg)
        herr = cat(self._height_err_cm)

        stood = (self._tilt_steps > 0) & ~self._fell
        lean = np.abs(self._tilt_sum_deg[:, stood] / self._tilt_steps[stood]).max(axis=1) if stood.any() else (float("nan"),) * 2

        fall_rate = float(self._fell.mean())
        estop_rate = float(self._estop_after_contact.mean())
        pitch_p95 = _safe_p95(pitch)
        roll_p95 = _safe_p95(roll)
        passed = (
            fall_rate == 0.0
            and estop_rate == 0.0
            and not math.isnan(pitch_p95)
            and pitch_p95 <= self.max_pitch_deg
            and roll_p95 <= self.max_roll_deg
        )
        return {
            "num_envs": self.n,
            "passed": bool(passed),
            "falls": int(self._fell.sum()),
            "fall_rate": fall_rate,
            "estop_rate": estop_rate,
            "estop_legs_rate": float(self._estop_legs.mean()),
            "estop_arms_rate": float(self._estop_arms.mean()),
            "stance_pitch_max_deg": float(lean[0]),  # the robot that leans the most, by its mean over the stance
            "stance_roll_max_deg": float(lean[1]),
            "pitch_mean_deg": _safe_mean(pitch),
            "pitch_p95_deg": pitch_p95,
            "roll_mean_deg": _safe_mean(roll),
            "roll_p95_deg": roll_p95,
            "height_err_mean_cm": _safe_mean(herr),
            "drift_p95_cm": _safe_p95(self._max_drift_m * 100.0),
            "peak_foot_force_p95_n": _safe_p95(self._peak_foot_n),
        }


# ---------------------------------------------------------------------------
# 4. Escalating random-direction push recovery test (10 N steps, 95% survival)
# ---------------------------------------------------------------------------

class PushLevelTracker:
    """Tracks survival, GOLEM e-stops, peak tilt, max displacement, and directional survival for one force level."""

    def __init__(
        self,
        num_envs: int,
        force_n: float,
        rel_angles_rad: np.ndarray,    # (N,) push direction relative to robot heading at push onset [-pi, pi]
        start_xy: np.ndarray,          # (N, 2) pelvis xy at push onset
        valid_mask: np.ndarray | None = None,  # (N,) bool: exclude envs that fell/reset during pre-push settle
    ):
        self.n = num_envs
        self.force_n = float(force_n)
        self.rel_angles = np.arctan2(np.sin(rel_angles_rad), np.cos(rel_angles_rad))
        self._start_xy = np.asarray(start_xy, dtype=np.float64).copy()
        self._valid = np.ones(num_envs, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool).copy()

        self._fell = np.zeros(num_envs, dtype=bool)
        self._estop = np.zeros(num_envs, dtype=bool)
        self._max_tilt_deg = np.zeros(num_envs, dtype=np.float64)
        self._max_disp_m = np.zeros(num_envs, dtype=np.float64)

    def step(
        self,
        pelvis_xy: np.ndarray,       # (N, 2)
        roll_rad: np.ndarray,        # (N,)
        pitch_rad: np.ndarray,       # (N,)
        fell: np.ndarray,            # (N,) bool
        estop: np.ndarray,           # (N,) bool
    ) -> None:
        pelvis_xy = np.asarray(pelvis_xy, dtype=np.float64)
        roll_rad = np.asarray(roll_rad, dtype=np.float64)
        pitch_rad = np.asarray(pitch_rad, dtype=np.float64)
        fell = np.asarray(fell, dtype=bool)
        estop = np.asarray(estop, dtype=bool)

        alive_before = ~self._fell
        self._fell |= fell
        self._estop |= alive_before & estop

        alive = ~self._fell
        if np.any(alive):
            tilt = np.degrees(np.hypot(roll_rad[alive], pitch_rad[alive]))
            disp = np.linalg.norm(pelvis_xy[alive] - self._start_xy[alive], axis=1)
            self._max_tilt_deg[alive] = np.maximum(self._max_tilt_deg[alive], tilt)
            self._max_disp_m[alive] = np.maximum(self._max_disp_m[alive], disp)

    def summary(self, min_survival: float = 0.95) -> dict:
        v = self._valid
        n_valid = int(v.sum())
        pre_push_falls = int((~v).sum())
        survived = (~self._fell) & v
        survival_rate = float(survived.sum() / n_valid) if n_valid > 0 else float("nan")
        clean_survival_rate = float((survived & ~self._estop).sum() / n_valid) if n_valid > 0 else float("nan")
        a = self.rel_angles
        quads = {
            "forward": v & (np.abs(a) < (math.pi / 4.0)),
            "left": v & (a >= math.pi / 4.0) & (a < 3.0 * math.pi / 4.0),
            "right": v & (a <= -math.pi / 4.0) & (a > -3.0 * math.pi / 4.0),
            "back": v & (np.abs(a) >= (3.0 * math.pi / 4.0)),
        }
        dir_survival = {k: (float((~self._fell[m]).mean()) if np.any(m) else float("nan")) for k, m in quads.items()}
        valid_dirs = {k: val for k, val in dir_survival.items() if not math.isnan(val)}
        weakest_dir = min(valid_dirs, key=valid_dirs.get) if valid_dirs else None
        return {
            "force_n": self.force_n,
            "num_envs": n_valid,
            "total_envs": self.n,
            "pre_push_falls": pre_push_falls,
            "passed": bool(n_valid > 0 and survival_rate >= min_survival),
            "falls": int((self._fell & v).sum()),
            "survival_rate": survival_rate,
            "clean_survival_rate": clean_survival_rate,
            "estop_rate": float((self._estop & v).sum() / n_valid) if n_valid > 0 else float("nan"),
            "peak_tilt_p95_deg": _safe_p95(self._max_tilt_deg[survived]),
            "max_disp_p95_cm": _safe_p95(self._max_disp_m[survived] * 100.0),
            "dir_survival": dir_survival,
            "weakest_dir": weakest_dir,
        }


def summarize_push_sweep(
    levels: list[dict],
    *,
    min_survival: float = 0.95,
    force_step_n: float = 10.0,
    push_s: float = 0.25,
    mode: str = "standing",
) -> dict:
    """Summarize an ascending force sweep and find the max force surviving >= min_survival."""
    passing = [lv["force_n"] for lv in levels if lv["survival_rate"] >= min_survival]
    clean_passing = [lv["force_n"] for lv in levels if lv["clean_survival_rate"] >= min_survival]
    return {
        "mode": mode,
        "min_survival": float(min_survival),
        "force_step_n": float(force_step_n),
        "push_s": float(push_s),
        "max_survivable_force_n": max(passing) if passing else 0.0,
        "max_clean_force_n": max(clean_passing) if clean_passing else 0.0,
        "levels": levels,
    }


# ---------------------------------------------------------------------------
# 5. Markdown report formatting
# ---------------------------------------------------------------------------

def format_markdown(report: dict) -> str:
    """Format a combined PhysX evaluation report dict into concise Markdown tables."""
    meta = report.get("meta", {})
    gm = meta.get("golem_margin")
    gm_s = f"  |  **GOLEM margin:** `{gm:g}x`" if gm is not None else ""
    lvl = meta.get("arm_eval_level")
    lvl_s = f"  |  **Arm level:** `{lvl}`" if lvl is not None else ""
    lines = [
        "# PhysX Evaluation Report",
        "",
        f"- **Task:** `{meta.get('task', '?')}`  |  **Engine:** `{meta.get('engine', 'physx')}`  |  **Seed:** `{meta.get('seed', '?')}`{gm_s}{lvl_s}",
    ]
    if meta.get("legs_checkpoint"):
        lines.append(f"- **Legs checkpoint:** `{meta['legs_checkpoint']}`")
    if meta.get("arms_checkpoint"):
        lines.append(f"- **Arms checkpoint:** `{meta['arms_checkpoint']}`")
    if meta.get("arms_correction") is not None:
        lines.append(f"- **The arms' learned correction:** x {meta['arms_correction']:g}")
    if meta.get("overrides"):
        lines.append(f"- **Overrides:** `{' '.join(meta['overrides'])}`")
    if meta.get("orders"):
        lines.append(f"- **The legs' orders:** {meta['orders']}")
    if meta.get("reward_share") is not None:
        lines.append(f"- **Reward share:** `{meta['reward_share']}`")
    wc = meta.get("wall_clock_s")
    if isinstance(wc, dict) and wc:
        parts = [f"{k}: {v:.1f} s" for k, v in wc.items() if k != "total"]
        tot = wc.get("total")
        tot_s = f"**{tot:.1f} s** " if tot is not None else ""
        lines.append(f"- **Wall-clock time:** {tot_s}" + (f"({', '.join(parts)})" if parts else ""))
    lines.append("")

    # Gantry release stress test
    gantry = report.get("gantry_stress")
    if gantry:
        overall = "PASS" if gantry.get("passed") else "FAIL"
        lines += [
            f"## 1. Gantry Release Stress Test — **{overall}**",
            "",
            "| Scenario | Verdict | Falls | E-Stop | Pitch p95 (°) | Roll p95 (°) | Height Err (cm) | Drift p95 (cm) | Peak Foot (N) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, s in gantry.get("scenarios", {}).items():
            v = "PASS" if s.get("passed") else "FAIL"
            lines.append(
                f"| `{name}` | **{v}** | {s['falls']}/{s['num_envs']} ({100*s['fall_rate']:.0f}%) | "
                f"{100*s['estop_rate']:.1f}% | {_fmt(s['pitch_p95_deg'], '.2f')} | {_fmt(s['roll_p95_deg'], '.2f')} | "
                f"{_fmt(s['height_err_mean_cm'], '.2f')} | {_fmt(s['drift_p95_cm'], '.1f')} | "
                f"{_fmt(s['peak_foot_force_p95_n'], '.0f')} |"
            )
        lines.append("")

    # Lower-body tracking: Arms at Home vs. Arms Moving
    legs_home = report.get("legs_arms_home")
    legs_move = (report.get("walk_and_arms") or {}).get("legs")
    if legs_home or legs_move:
        lines += [
            "## 2. Lower-Body Command Following (Arms at Home vs. Arms Moving)",
            "",
            "| Metric | Arms at Home | Arms Moving | Δ (Moving − Home) |",
            "|---|---:|---:|---:|",
        ]
        rows = [
            ("Linear vel error (mean, m/s)", "lin_vel_err_mean_mps", ".3f", ""),
            ("Linear vel error while walking (m/s)", "lin_vel_err_walk_mean_mps", ".3f", ""),
            ("Angular vel error (mean, rad/s)", "ang_vel_err_mean_rads", ".3f", ""),
            ("Direction cosine", "direction_cos", ".3f", ""),
            ("Turn sense", "turn_sense", ".3f", ""),
            ("Standing speed (m/s)", "stand_speed_mps", ".3f", ""),
            ("Fall rate (per env)", "fall_rate", ".1%", ""),
            ("GOLEM e-stop rate (legs, per env)", "estop_legs_rate", ".1%", ""),
        ]
        for label, key, spec, sfx in rows:
            a = legs_home.get(key, legs_home.get("estop_rate") if key == "estop_legs_rate" else None) if legs_home else None
            b = legs_move.get(key, legs_move.get("estop_rate") if key == "estop_legs_rate" else None) if legs_move else None
            delta = (b - a) if (a is not None and b is not None and not (math.isnan(a) or math.isnan(b))) else None
            dspec = "+" + spec if not spec.startswith("+") else spec
            lines.append(f"| {label} | {_fmt(a, spec, sfx)} | {_fmt(b, spec, sfx)} | {_fmt(delta, dspec, sfx)} |")
        lines.append("")

    # Upper-body EE tracking: Legs Still vs. Legs Walking
    arms_still = report.get("arms_legs_still")
    arms_walk = (report.get("walk_and_arms") or {}).get("arms")
    if arms_still or arms_walk:
        lines += [
            "## 3. Upper-Body End-Effector Tracking (Legs Still vs. Legs Walking)",
            "",
            "| Metric | Legs Still | Legs Walking | Δ (Walking − Still) |",
            "|---|---:|---:|---:|",
        ]
        rows = [
            ("EE pos error mean (mm)", "end_pos_err_mean_mm", ".1f"),
            ("EE pos error median (mm)", "end_pos_err_median_mm", ".1f"),
            ("EE rot error mean (°)", "end_rot_err_mean_deg", ".2f"),
            ("EE rot error median (°)", "end_rot_err_median_deg", ".2f"),
            ("Reached ≤ 50 mm / 20° (0.5 s)", "reached_50mm_20deg", ".1%"),
            ("Reached ≤ 15 mm / 0.1 rad (0.5 s)", "reached_15mm_01rad", ".1%"),
            ("Reached ≤ 5 mm / 5° (0.5 s)", "reached_5mm_5deg", ".1%"),
            ("Time to 15 mm (s)", "time_to_15mm_mean_s", ".2f"),
            ("Settled jitter (mm RMS)", "jitter_mean_mm", ".2f"),
            ("Crouch height error (cm)", "crouch_height_err_mean_cm", ".2f"),
            ("Fall rate (per goal)", "fall_rate", ".1%"),
            ("GOLEM e-stop rate (arms, per goal)", "estop_arms_rate", ".1%"),
        ]
        for label, key, spec in rows:
            a = arms_still.get(key, arms_still.get("estop_rate") if key == "estop_arms_rate" else None) if arms_still else None
            b = arms_walk.get(key, arms_walk.get("estop_rate") if key == "estop_arms_rate" else None) if arms_walk else None
            delta = (b - a) if (a is not None and b is not None and not (math.isnan(a) or math.isnan(b))) else None
            dspec = "+" + spec if not spec.startswith("+") else spec
            lines.append(f"| {label} | {_fmt(a, spec)} | {_fmt(b, spec)} | {_fmt(delta, dspec)} |")

        # Split by in-reach vs crouch if both exist
        for title, block in (("Legs Still", arms_still), ("Legs Walking", arms_walk)):
            if not block:
                continue
            ir, cr = block.get("in_reach") or {}, block.get("crouch") or {}
            if ir.get("goals", 0) > 0 and cr.get("goals", 0) > 0:
                lines += [
                    "",
                    f"**{title} split:** "
                    f"in-reach ({ir['goals']} goals): {_fmt(ir['end_pos_err_mean_mm'], '.1f')} mm / "
                    f"{_fmt(ir['reached_15mm_01rad'], '.1%')} @15mm  |  "
                    f"crouch ({cr['goals']} goals): {_fmt(cr['end_pos_err_mean_mm'], '.1f')} mm / "
                    f"{_fmt(cr['reached_15mm_01rad'], '.1%')} @15mm / "
                    f"pelvis err {_fmt(cr['crouch_height_err_mean_cm'], '.2f')} cm",
                ]
        lines.append("")

    # Push recovery sweep
    push = report.get("push_test")
    if push:
        pct = 100.0 * push.get("min_survival", 0.95)
        lines += [
            f"## 4. Random-Direction Push Recovery Test (`{push.get('mode', 'standing')}`, {push.get('push_s', 0.25):g} s pulse)",
            "",
            f"- **Max force with ≥ {pct:.0f}% survival:** **{push.get('max_survivable_force_n', 0.0):.0f} N** "
            f"(no-estop ≥ {pct:.0f}%: **{push.get('max_clean_force_n', 0.0):.0f} N**, step `{push.get('force_step_n', 10.0):g} N`)",
            "",
            "| Force (N) | Status | Survival | Falls | E-Stop | Fwd / Back / Left / Right | Tilt p95 (°) | Disp p95 (cm) |",
            "|---:|---|---:|---:|---:|---|---:|---:|",
        ]
        for lv in push.get("levels", []):
            st = "PASS" if lv.get("passed") else "FAIL"
            ds = lv.get("dir_survival") or {}
            quad_str = " / ".join(_fmt(ds.get(k), ".0%") for k in ("forward", "back", "left", "right"))
            lines.append(
                f"| {lv['force_n']:.0f} | **{st}** | {100*lv['survival_rate']:.2f}% | "
                f"{lv['falls']}/{lv['num_envs']} | {100*lv['estop_rate']:.2f}% | {quad_str} | "
                f"{_fmt(lv.get('peak_tilt_p95_deg'), '.1f')} | {_fmt(lv.get('max_disp_p95_cm'), '.1f')} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
