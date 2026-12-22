"""The arms controllers the hand tests compare, on one set of legs:

    policy            the export's arms as trained (its arm_residual_scales)
    ik                the base controller alone: the residual's scale 0
    ik_prediction     IKPlusPrediction, no learning: the base controller led by what the robot itself measures. The goal
                      rides with the pelvis, so the hand is late by the pelvis's motion over the arm's delay, and thrown off
                      by its accelerations. Three parts:
                        accel  the gravity offset for the gravity the arms feel in the moving pelvis, g - accel_gain a: a the
                               pelvis's acceleration (its velocity at the policy rate, low-passed at ACCEL_HZ, differenced:
                               a stand-in for the accelerometer /lowstate has)
                        lead   the pelvis's roll and pitch lead_s ahead, from the gyro /lowstate gives (its low-pass
                               included), used to place the goal the joint solve goes to
                        gait   the hand's error averaged over past strides per part of the gait cycle, corrected
                               gait_lead_s ahead (what repeats with the steps: the pelvis's bob and sway). Only while
                               walking; it starts from nothing at each walk
                      The goal the policies observe, and the integral, keep the true pose.

PREDICTION's numbers are tuned on TUNING_SEED's episodes only (tune_prediction.py), never on a test's.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from evals.mujoco import sim as S

VARIANTS = ("policy", "ik", "ik_prediction")
ACCEL_HZ = 10.0
PREDICTION = {"accel_gain": 0.0, "lead_s": 0.0, "gait_gain": 0.0, "gait_lead_s": 0.0}
TUNING_SEED = 50_000
BINS = 35  # of the gait cycle: 20 ms each at a 0.7 s period


class PredictedArms(S.MarlMujoco):
    """MarlMujoco with IKPlusPrediction as its arms."""

    prediction = dict(PREDICTION)

    def reset(self, rng):
        self._table = np.zeros((BINS, 2, 3))
        self._accel, self._last_v, self._v_lowpass = np.zeros(3), None, S.GyroLowpass(ACCEL_HZ)
        super().reset(rng)

    def _bin(self, ahead_s: float = 0.0) -> int:
        phase = (self.steps * self.policy_dt + ahead_s) / self.gait_period
        return int(math.floor((phase % 1.0) * BINS)) % BINS

    def _pelvis_rates(self) -> np.ndarray:
        """(roll, pitch) rate (rad/s) in the pelvis frame from the torso gyro as the deploy has it."""
        a = self.measured_q()[S.TORSO]
        w = self._gyro
        return np.array([math.cos(a) * w[0] - math.sin(a) * w[1], math.sin(a) * w[0] + math.cos(a) * w[1]])

    def _gravity_offset(self, R_pelvis: np.ndarray) -> np.ndarray:
        v = self._v_lowpass(self.d.qvel[0:3].copy(), self.policy_dt)
        self._accel = np.zeros(3) if self._last_v is None else (v - self._last_v) / self.policy_dt
        self._last_v = v
        if self.prediction["accel_gain"] == 0.0:
            return super()._gravity_offset(R_pelvis)
        g = self.m.opt.gravity.copy()
        try:
            self.m.opt.gravity[:] = g - self.prediction["accel_gain"] * self._accel
            return super()._gravity_offset(R_pelvis)
        finally:
            self.m.opt.gravity[:] = g

    def _update_arm_command(self):
        p, q = self.root()
        self.seed_error = 0.0
        if not self.arm_mode:
            return
        c = self.prediction
        frame = yaw = S.yaw_only(q)
        targets = np.stack([S.apply(self.stance_pos(), frame, b) for b in self.goal_v])
        true = np.stack([S.relative(p, q, g) for g in targets])
        walking = not self.still()
        if c["gait_gain"] > 0.0:
            if not walking:
                self._table[:] = 0.0
            else:
                now = np.stack([S.apply(p, q, w)[:3] for w in self.wrist_poses_b()])
                err = np.stack([S.qrot(S.qconj(yaw), e) for e in targets[:, :3] - now])
                k = self._bin()
                self._table[k] = np.clip(self._table[k] + c["gait_gain"] * err, -0.05, 0.05)
                shift = self._table[self._bin(c["gait_lead_s"])]
                targets[:, :3] += np.stack([S.qrot(yaw, s) for s in shift])
        rate = self._pelvis_rates() * c["lead_s"]
        half = 0.5 * float(np.hypot(*rate))
        ahead = q if half < 1e-9 else S.qmul(q, np.r_[math.cos(half), math.sin(half) * rate / (2 * half), 0.0])
        self.believed = np.stack([S.relative(p, ahead, g) for g in targets])
        self.seed_q = self._solve(np.asarray(self.seed_q, float).copy(), self.arm_ik["solve"]["step_iters"])
        self.seed_error = self._wrist_error(self.seed_q)
        self.believed = true


def make_sim(legs_export, arms_export, variant: str, model=None, prediction: dict | None = None):
    """The sim with one export's legs and another's arms (or the same), its arms run as `variant`."""
    from evals.mujoco import runner as R
    from evals.mujoco.policy import combined_settings
    if variant not in VARIANTS:
        raise ValueError(f"arms {variant!r}: one of {VARIANTS}")
    legs_export, arms_export = Path(legs_export), Path(arms_export)
    settings = combined_settings(legs_export, arms_export)
    cls = PredictedArms if variant == "ik_prediction" else S.MarlMujoco
    sim = cls({"legs": R.actor(legs_export, "legs"), "arms": R.actor(arms_export, "arms")}, settings, physics="isaac",
              model=model)
    if variant != "policy":
        sim.arm_scale = np.zeros_like(sim.arm_scale)
    if prediction is not None and variant == "ik_prediction":
        sim.prediction = {**PREDICTION, **prediction}
    sim.set_reward_share(**R.reward_share(settings, None))
    return sim, settings
