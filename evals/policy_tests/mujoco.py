"""The policy tests in MuJoCo: every case of the case file (cases.py) on an exported policy, one robot per case.

    python -m evals.policy_tests.mujoco --cases cases.npz --export <dir> --out <file.npz> [--correction on|off]
        [--workers 12] [--only 0,100,200,300]

Writes the recording score.py reads: per policy step the pelvis's pose and velocity, the wrists' and their targets' poses,
the largest share of each safety-layer limit over the step's physics steps, and both knees (left, right): the reported
angle at the step's end (knee_q, rad, with the case's encoder offset) and the motor torque's mean over the step's physics
steps (knee_tau, Nm).

The robot is the training's (plant "isaac": its joint dynamics, IMU, encoders, delays, hip-roll drive) with the case's
values. Two things cannot be the same as in Isaac: MuJoCo has one friction coefficient per contact and gets the static
one, and the physics runs at 500 Hz against the run's own rate, so the safety limits are looked at more often here."""

from __future__ import annotations

import argparse
import collections
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from evals.mujoco import colliders as COL
from evals.mujoco.drive import load_params
from evals.mujoco.sim import ALL_NAMES, MarlMujoco, qmul, qrot
from evals.policy_tests import cases as K

ARM_LINKS = [f"{side}_{part}_link" for side in ("left", "right") for part in
             ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
KNEES = [ALL_NAMES.index(f"{side}_knee_joint") for side in ("left", "right")]
FALL_TILT, FALL_HEIGHT = 0.8, 0.55   # rad, m: stress_mujoco's; score.py applies the same to both simulators


class CaseSim(MarlMujoco):
    """MarlMujoco with one case's robot."""

    def __init__(self, actors, settings, c: dict):
        drive = None if c["drive_rigid"] else {**load_params("isaac"), "delay_ms": 0.0}
        super().__init__(actors, settings, physics="isaac", drive=drive)
        self.c, m = c, self.m
        if self.drive is not None:
            order = [["left_hip_roll_joint", "right_hip_roll_joint"].index(ALL_NAMES[i]) for i in self.drive.idx]
            self.drive.J, self.drive.k, self.drive.c = (c[f"drive_{k}"][order].astype(float) for k in ("J", "k", "c"))
        m.dof_frictionloss[self.vadr], m.dof_damping[self.vadr] = c["coulomb_nm"], c["viscous_nms"]
        body = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731

        def set_mass(b, new):  # the inertia with it, as Isaac Lab does
            m.body_inertia[b] *= new / m.body_mass[b]
            m.body_mass[b] = new
        set_mass(body("torso_link"), m.body_mass[body("torso_link")] + c["torso_kg"])
        for name, scale in zip(ARM_LINKS, c["arm_mass_scale"]):
            set_mass(body(name), m.body_mass[body(name)] * scale)
        self.com_shift = []
        for w, kg in zip(self.wrists, c["payload_kg"]):
            before, total = m.body_ipos[w].copy(), m.body_mass[w] + kg
            m.body_ipos[w] = (m.body_mass[w] * before + kg * c["payload_offset"]) / total
            self.com_shift.append(m.body_ipos[w] - before)
            set_mass(w, total)
        feet = [body(n) for n in FEET]
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b > 0 and (m.geom_contype[g] or m.geom_conaffinity[g]):
                m.geom_friction[g, 0] = c["friction_static"][feet.index(b) if b in feet else 2]
                m.geom_priority[g] = 1  # the robot's own coefficient on the floor, as with Isaac's floor of 1.0
        mujoco.mj_setConst(m, self.d)
        self.m_kp, self.m_kd = (x * c["gain"] * c["strength"] for x in (self.kp, self.kd))
        self.m_effort = self.effort * c["strength"]
        self.imu_bias_deg = dict(zip(("roll", "pitch", "yaw"), c["imu_bias_deg"]))
        self.NOISE = {**self.NOISE, "ang_vel": 0.0}  # the gyro's noise is in _raw_gyro
        self.delay, self.lag = (int(round(float(c[k]) / m.opt.timestep)) for k in ("delay_s", "imu_lag_s"))
        self.imu_cfg = {"noise": 0.015 * math.sqrt(K.DT / m.opt.timestep), "vibration": 1.4, "axes": np.array([0.6, 1.0, 0.4])}
        # (LowstateImuCfg; the noise as strong behind the gyro's low-pass as at training's one sample per policy step)
        self.t = 0.0
        self.target_rate, self.push, self.pelvis_force = 0.0, None, None
        self.worst, self.worst_joint = np.full(3, -np.inf), np.zeros(3, int)

    # -- the motors and encoders
    def pd_gains(self):
        return self.m_kp, self.m_kd, self.m_effort, self.c["encoder_rad"]

    def motor_q(self):
        return self.reported_q() + self.c["encoder_rad"]

    def measured_q_now(self):
        return self.reported_q() + self.c["encoder_rad"]

    def delayed_target(self):
        self.line.append(self.applied.copy())
        return self.line[0]

    # -- the torso IMU (lowstate_imu.LowstateImu)
    def _raw_gyro(self):
        if not hasattr(self, "c"):
            return super()._raw_gyro()
        i, c = self.imu_cfg, self.c
        wave = np.sin(2 * math.pi * c["vib_hz"] * self.t + c["vib_phase"])
        shake = math.sqrt(2.0) * i["vibration"] * c["vib_gain"] * self.target_rate * i["axes"] * wave
        return super()._raw_gyro() + c["gyro_bias"] + i["noise"] * self.rng.standard_normal(3) + shake

    lead = 0.0    # s: --lead_ms

    def imu(self):
        now = self.d.site_xmat[self.imu_site].copy()
        self.d.site_xmat[self.imu_site] = self.mats[0]
        out = super().imu()
        self.d.site_xmat[self.imu_site] = now
        if self.lead:   # the deploy's correction of a late orientation (GOLEM sensors/imu.py lead_gravity), as isaac.py's
            gyro, g = out
            g = g - self.lead * np.cross(self._raw_gyro(), g)
            out = gyro, g / np.linalg.norm(g)
        return out

    def _update_integral(self, arrived, R_pelvis):
        """The Jacobian at the wrist's own centre of mass, not the payload's (mdp.actions, payload_com_shift_b)."""
        saved = self.d.xipos[self.wrists].copy()
        for w, shift in zip(self.wrists, self.com_shift):
            self.d.xipos[w] -= self.d.xmat[w].reshape(3, 3) @ shift
        super()._update_integral(arrived, R_pelvis)
        self.d.xipos[self.wrists] = saved

    # -- the episode
    def start(self, rng):
        """The case's standing start: the sole start_z over the floor (reset(), with the case's draws)."""
        c, m, d = self.c, self.m, self.d
        self.rng, self.t, self.target_rate = rng, 0.0, 0.0
        self._drive_placed, self._drive_line, self._obs_line = False, None, None
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = self.default + c["start_q"]
        d.qvel[self.vadr] = c["start_qd"]
        r, p = c["start_rp"] / 2
        d.qpos[3:7] = qmul(np.array([math.cos(r), math.sin(r), 0, 0]), np.array([math.cos(p), 0, math.sin(p), 0]))
        d.qpos[0:3] = (0.0, 0.0, 1.0)
        mujoco.mj_forward(m, d)
        from evals.mujoco import common as C
        d.qpos[2] += c["start_z"] - (min(d.xpos[f][2] for f in self.feet) + C.SOLE_Z)
        d.qvel[0:3] = c["start_vel"][:3]
        d.qvel[3:6] = c["start_vel"][3:]
        mujoco.mj_forward(m, d)
        self.mats = collections.deque([d.site_xmat[self.imu_site].copy()], maxlen=self.lag + 1)
        if self.drive is not None:
            self.drive.reset(d.qpos[self.qadr], d.qvel[self.vadr])
            self._drive_placed = True
        self.start_episode()
        self.line = collections.deque([self.measured_q().copy()] * (self.delay + 1), maxlen=self.delay + 1)
        self.gyro_lowpass.reset()
        self._gyro = self.gyro_lowpass(self._raw_gyro(), m.opt.timestep)
        self.dq_lowpass.reset()
        self._dq_filtered = None
        self._sample_dq()

    def process_actions(self, a_legs, a_arms):
        before = self.applied[self.leg_idx].copy()
        super().process_actions(a_legs, a_arms)
        self.target_rate = float(np.sqrt(((self.applied[self.leg_idx] - before) ** 2).mean()))

    def physics_step(self):
        m, d, c = self.m, self.d, self.c
        self.worst, self.knee_tau = np.full(3, -np.inf), np.zeros(2)
        for _ in range(self.substeps):
            d.xfrc_applied[:] = 0.0
            if self.pelvis_force is not None:  # get_targets.py --carry
                d.xfrc_applied[self.pelvis, :2] = self.pelvis_force
            if self.push is not None:
                arm, force = self.push
                w = self.wrists[arm]
                at = d.xpos[w] + d.xmat[w].reshape(3, 3) @ c["payload_offset"]
                d.xfrc_applied[w] = np.r_[force, np.cross(at - d.xipos[w], force)]
            target = self.delayed_target()
            d.ctrl[self.act_id] = self.actuate(target)
            tau = self.pd_torque(target)
            self.knee_tau += tau[KNEES] / self.substeps
            mujoco.mj_step(m, d)
            self.t += m.opt.timestep
            self.mats.append(d.site_xmat[self.imu_site].copy())
            self._gyro = self.gyro_lowpass(self._raw_gyro(), m.opt.timestep)
            self._sample_dq()
            now, joint = trip_shares(self.measured_q_now(), self.measured_dq_now(), tau, c)
            self.worst_joint = np.where(now > self.worst, joint, self.worst_joint)
            self.worst = np.maximum(self.worst, now)
        self.last_tau = tau


def trip_shares(q, dq, tau, c) -> tuple[np.ndarray, np.ndarray]:
    """How near the safety layer's limits: the angle past its range (rad, negative inside), and the largest speed and motor
    torque over their limits (past 1: a trip), each with its joint. The same three in isaac.py."""
    each = (np.maximum(c["trip_low"] - q, q - c["trip_high"]), np.abs(dq) / c["trip_dq"], np.abs(tau) / c["trip_tau"])
    joint = np.array([int(x.argmax()) for x in each])
    return np.array([x[k] for x, k in zip(each, joint)]), joint


def job(spec):
    import torch

    from evals.mujoco import runner as R
    from evals.mujoco.policy import actor, combined_settings
    torch.set_num_threads(1)
    i, path, export, correction, CaseSim.lead = spec
    every = K.load(path)
    n = len(every["test"])
    c = {k: (v[i] if v.ndim and len(v) == n else v) for k, v in every.items()}
    settings = combined_settings(export, export)
    actors = {"legs": actor(export, "legs"), **({"arms": actor(export, "arms")} if correction else {})}
    sim = CaseSim(actors, settings, c)
    sim.track_moves, sim.odometry_case = K.TESTS[int(c["test"])] == "moves", (int(every["seed"]), i)
    sim.start(np.random.default_rng([int(every["seed"]), i]))
    R.reset_actors(sim)
    T, end = int(every["end"].max()), int(c["end"])
    rec = {k: np.full((T, *s), np.nan, np.float32) for k, s in
           (("pelvis", (7,)), ("vel", (3,)), ("seen", (3,)), ("wrist", (2, 7)), ("target", (2, 7)), ("trip", (3,)), ("trip_joint", (3,)),
            ("knee_q", (2,)), ("knee_tau", (2,)), ("feet", (2, 7)))}
    obs, fell, now, feet = sim.observations(), -1, mujoco.MjData(sim.m), [sim.m.body(f).id for f in FEET]
    for k in range(end):
        sim.vel_cmd = c["command"] if c["on"] <= k < c["off"] else np.zeros(3)
        if k == c["goal_at"]:
            sim.set_arm_goal(c["goal_pose"], c["goal_q"], drop=float(c["goal_drop"]))
            obs = sim.observations()
        sim.push = (int(c["push_arm"]), c["push_n"]) if c["push_from"] <= k < c["push_to"] else None
        obs = sim.step(obs)
        p, q = sim.root()
        rec["pelvis"][k] = np.r_[p, q]
        rec["vel"][k], rec["seen"][k] = R.yaw_frame_velocity(sim), sim.observed_cmd()
        now.qpos[:] = sim.d.qpos   # after mj_step the body poses are still those before it
        mujoco.mj_kinematics(sim.m, now)
        rec["wrist"][k] = [np.r_[now.xpos[w], now.xquat[w]] for w in sim.wrists]
        rec["target"][k] = sim.targets_w()
        rec["feet"][k] = [np.r_[now.xpos[b], now.xquat[b]] for b in feet]
        rec["trip"][k], rec["trip_joint"][k] = sim.worst, sim.worst_joint
        rec["knee_q"][k], rec["knee_tau"][k] = sim.measured_q_now()[KNEES], sim.knee_tau
        if p[2] < FALL_HEIGHT or qrot(q, np.array([0.0, 0.0, 1.0]))[2] < math.cos(FALL_TILT):
            fell = k
            break
    shapes = collision_shapes(sim.m)
    return i, rec, fell, float(sim.m.body_mass.sum()), shapes, "target_odometry" in sim.obs_terms["legs"]


def collision_shapes(m) -> str:
    """The robot's active colliders: how many, on how many links, and the feet's."""
    g = [k for k in range(m.ngeom) if m.geom_bodyid[k] > 0 and (m.geom_contype[k] or m.geom_conaffinity[k])]
    links = collections.Counter(m.body(m.geom_bodyid[k]).name for k in g)
    return f"{len(g)} shapes on {len(links)} links: " + ", ".join(f"{k} {v}" for k, v in sorted(links.items()))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--correction", choices=["on", "off"], default="on", help="off: the learned arm correction at 0.")
    p.add_argument("--lead_ms", type=float, default=0.0, help="Gravity's direction turned on by the unfiltered gyro times this before the policies read it, as GOLEM's gravity_lead_s.")
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    p.add_argument("--only", help="A trial: these cases only (score.py refuses the result).")
    COL.add_argument(p)
    a = p.parse_args()
    c = K.load(a.cases)
    which = [int(x) for x in a.only.split(",")] if a.only else list(range(len(c["test"])))
    specs = [(i, str(a.cases), str(a.export.resolve()), a.correction == "on", a.lead_ms / 1e3) for i in which]
    with Pool(a.workers) as pool:
        got = sorted(pool.imap_unordered(job, specs), key=lambda x: x[0])
    rec = {k: np.stack([g[1][k] for g in got]) for k in got[0][1]}
    print(f"[policy tests] colliders {a.colliders}: {got[0][4]}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    from evals.common import conditions
    np.savez_compressed(a.out, **rec, fell=np.array([g[2] for g in got]), case=np.array(which), mass=np.array([g[3] for g in got]),
                        cases=K.digest(c), simulator="mujoco", policy=str(a.export), correction=a.correction,
                        colliders=a.colliders, shapes=got[0][4], commit=str(conditions.commit()), mujoco=mujoco.__version__,
                        sees_distance=got[0][5])
    print(f"[policy tests] {len(which)} cases, {sum(g[2] >= 0 for g in got)} falls -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
