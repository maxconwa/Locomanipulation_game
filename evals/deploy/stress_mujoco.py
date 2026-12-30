"""The hardware-perturbation stress test in MuJoCo: an exported policy (GOLEM lmg_deploy's legs.pt / arms.pt,
TorchScript, LSTM state carried) on CL_Assets' H1-2 MJCF, the model GOLEM's RoboCasa sim uses, at 500 Hz.

Builds on evals.mujoco.sim.MarlMujoco (the env's action bounds, PD, arm controller, command filter, gait clock and
observations, all from the export's settings; no arm goals; each actor's reward-share lambda 0.5, or the nearest its
run trained with) and adds the perturbations (CONDITIONS):
  plant          robocasa: the MJCF's joint dynamics (damping 10, frictionloss 0.2, armature 0.1, as RoboCasa);
                 isaac: the training plant's (none, armature 0.01)
  strength       the motors' torque x s (kp, kd and the effort limit together); gain: kp and kd x g
  dq_lowpass_hz  the observed hip yaw, pitch, roll, knee and torso velocity through the motor drivers' 2nd-order
                 low-pass at this cutoff (sim.ROBOT_JOINT_VEL_LOWPASS, the robot's); 0: the export's
                 own (joint_vel_lowpass, what its run trained with), if any
  delay_ms       the joint targets this late; torso_kg: added to the torso; enc: encoder offsets on the legs (rad)
  hang_s         held on the gantry (feet 8 cm up) this long, then lowered onto the feet over LOWER_S
  contact_hang_s the real engage (hang_contact*): engaged on the gantry with the feet on the ground, the rope carrying
                 `rope` of the weight (and its soft horizontal tether) this long, then released
  prepose        the engage from lmg_deploy's pre-pose (pp_* conditions; GOLEM's marl_deploy_node._prepose and
                 controller.reset): on the gantry, lowered onto the
                 feet with a rope carrying `rope` of the weight, the pre-pose easing to the start pose, then the
                 policy engaged with the deploy's reset; the rope kept or released (`release`) at the engage. Starts:
                   hung     engaged on the gantry, feet 8 cm up; lowered PP_HUNG_HOLD_S later
                   settled  the default pose on the feet
                   bag      the robot's measured pre-pose at an engage (data/bag_engage_q.npy)
                   bag1449  the one at another (data/bag_engage_q_1449.npy: unsettled, 0.16 rad off)
                   random   a draw from the training's pre-pose range (PREPOSE_JOINT_RANGES; per seed)
                 Run for PP_AFTER_S with a zero command; scored on the first 0.5 s, 0.5-1 s and the stance after (pp
                 table). The sag comes from the pre-pose commanding the start pose (this MJCF's ankles are stiffer
                 than the robot's, which sags under the default pose's command): the jumps count from the measured
                 pose, the robot's from the default
  drive          --drive on (every condition): the robot's hip-roll drive (evals/mujoco/drive.py; GOLEM's sim's
                 default): each hip roll a rotor carrying the motor's PD, a gear spring to the link, the encoder on the
                 rotor; the joint targets keep the condition's own delay_ms (4 ms nominal, the drive's own)
  imu_pitch, vib_k   the torso IMU's quaternion's pitch bias as the policy reads it ("lo" / "hi": the trained range's
                 ends; default its centre): for imu.orientation calibrated the error lmg_deploy's calibration leaves,
                 for raw the offset itself; and its gyro's vibration tied to leg motion, x TORSO_GYRO_PER_DQ (a
                 20-21 Hz wave)
Per job (one condition, profile, plant and seed) one robot for --seconds; jobs run in parallel processes. Every job
also records GOLEM's safety-layer e-stop (golem_safety, --safety_config: the config lmg_real and lmg_sim run) on what
/lowstate would report, until the end or the fall step included:
  position   the angles the encoders read (the rotors with the drive, the offsets included), every policy step: every
             joint 1 deg inside GolemSysID's measured stop, the ankles 1 deg + 0.02 rad (assets/h1_2_limits.py;
             reported as the ankle rolls, the hip rolls and the other joints)
  velocity   |dq| as the motor drivers report it (their low-pass included), every physics step: above the joint
             table's velocity (golem_safety robots/h12.yaml) x the config's limits.estop.velocity_ratio
  torque     |tau| of each motor's PD (tau_est), every physics step: above the joint table's effort x the config's
             limits.estop.torque_ratio
Only from the first step a foot is on the ground (CONTACT_N) on: the robot is engaged with its feet in contact, so the
legs flailing in the air (hang's 8 cm lift) are recorded (estop_all) but not counted. A cell's estop % counts its runs
that crossed one from contact on, falls or not. --video COND renders one job of COND (seed 0) to an mp4 instead.

    python -m evals.deploy.stress_mujoco --export <policies/name> --label <name> [--seeds 8] [--plants robocasa,isaac]
        [--conditions ...] [--profiles zero,small,small60] [--workers 24] [--drive on|off]
        [--safety_config relax_safety_split] [--golem ~/GOLEM]
    python -m evals.deploy.stress_mujoco --export <...> --label <name> --conditions pp   (the pre-pose grid)
    python -m evals.deploy.stress_mujoco --export <...> --label <name> --video pp_bag_release

Writes logs/hw_stress_mujoco/<label>/summary.json and summary.md. Any python with mujoco, torch, numpy and pyyaml.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from evals.mujoco import colliders as COL  # noqa: E402
from evals.deploy.export_cfg import lead_gravity, load_deploy_cfg  # noqa: E402
from evals.mujoco.drive import load_params as drive_params  # noqa: E402
from evals.mujoco.policy import Recurrent  # noqa: E402
from evals.mujoco.sim import (  # noqa: E402
    ALL_NAMES, HL, ROBOT_JOINT_VEL_LOWPASS, MarlMujoco, imu_bias_ranges, qrot)

# the conditions; hw: the measured hardware effects together, its velocity lag the drivers' 21 Hz low-pass on the hips,
# knees and torso
_HW = {"strength": 0.85, "dq_lowpass_hz": 21.0, "delay_ms": 20.0, "enc": 0.02}
CONDITIONS = {
    "nominal": {},
    "strength085": {"strength": 0.85},
    "strength075": {"strength": 0.75},
    "gain080": {"gain": 0.8},
    "gain120": {"gain": 1.2},
    "delay20": {"delay_ms": 20.0},
    "delay30": {"delay_ms": 30.0},
    "delay40": {"delay_ms": 40.0},
    "torso5kg": {"torso_kg": 5.0},
    "enc002": {"enc": 0.02},
    "hw": dict(_HW),
    "hw_no_dqlag": {k: v for k, v in _HW.items() if k != "dq_lowpass_hz"},
    "hw_no_strength": {k: v for k, v in _HW.items() if k != "strength"},
    "hw_no_delay": {k: v for k, v in _HW.items() if k != "delay_ms"},
    "hw_no_enc": {k: v for k, v in _HW.items() if k != "enc"},
    # engaged hanging from the gantry (feet HANG_LIFT up) for hang_s, then lowered onto the feet over LOWER_S and let go
    "hang": {"hang_s": 4.0},
    "hang_hw": dict(_HW, hang_s=4.0),
    # the real engage (Max, 12-14: "we engage the robot with it on the gantry in contact with the ground"): on the feet
    # from the start, the rope carrying `rope` of the weight for contact_hang_s, then released; the _drive one always
    # with the hip-roll drive (the robot's), whatever --drive says
    "hang_contact": {"contact_hang_s": 4.0},
    "hang_contact_hw": dict(_HW, contact_hang_s=4.0),
    "hang_contact_hw_drive": dict(_HW, contact_hang_s=4.0, drive=True),
    # the actors' LSTM state zeroed every 10 s (both, the legs' only, the arms' only): does the policy go wrong when
    # its state has run long?
    "lstm_reset": {"lstm_reset_s": 10.0},
    "lstm_reset_legs": {"lstm_reset_s": 10.0, "lstm_reset_which": "legs"},
    "lstm_reset_arms": {"lstm_reset_s": 10.0, "lstm_reset_which": "arms"},
}
# the pre-pose grid: each start with the rope kept and released, with the hardware effects and the torso IMU's
# vibration at x4 (which matched the robot's recorded gyro); the bag's pose and the settled one also at the ends of the
# quaternion bias range the export trained on (pitch_lo, pitch_hi)
PP_STARTS = ("hung", "settled", "bag", "bag1449", "random")
for _start in PP_STARTS:
    for _rope in ("keep", "release"):
        CONDITIONS[f"pp_{_start}_{_rope}"] = dict(_HW, prepose=_start, release=_rope == "release", vib_k=4.0)
for _start in ("settled", "bag"):
    for _end in ("lo", "hi"):
        CONDITIONS[f"pp_{_start}_release_pitch_{_end}"] = dict(_HW, prepose=_start, release=True, vib_k=4.0,
                                                               imu_pitch=_end)
# delay_ms: the robot's /lowstate to command 1.1 ms (p99 2.1) plus the safety relay's up to 2 ms (the motors' own
# latency unmeasured): 4 ms nominal, 20 in the hardware bundle (_HW)
NOMINAL = {"strength": 1.0, "gain": 1.0, "dq_lowpass_hz": 0.0, "delay_ms": 4.0, "torso_kg": 0.0, "enc": 0.0,
           "hang_s": 0.0, "lstm_reset_s": 0.0, "lstm_reset_which": "both", "prepose": "", "rope": 0.4,
           "release": False, "imu_pitch": None, "vib_k": 0.0, "drive": False, "contact_hang_s": 0.0}
HANG_LIFT, LOWER_S = 0.08, 1.0
ANKLE_IDX = [ALL_NAMES.index(n) for n in ("left_ankle_pitch_joint", "right_ankle_pitch_joint")]
KNEE_IDX = [ALL_NAMES.index(n) for n in ("left_knee_joint", "right_knee_joint")]
FALL_TILT, FALL_HEIGHT = 0.8, 0.55
CONTACT_N = 5.0  # N: a foot counts as on the ground (evals.mujoco.runner.CONTACT_N)
# GOLEM's position e-stop on every joint: GolemSysID's measured stops moved in 1 deg, the ankles 1 deg + 0.02 rad
# (assets/h1_2_limits.py, the rule training and GOLEM share): [low, high] rad. The groups the reports name: the ankle
# and hip rolls, which the stance nears, and every other joint
ESTOP_LIMITS = {n: tuple(v) for n, v in HL.estop_range(HL.load_stops()).items()}
ESTOP_GROUPS = {"ankle_roll": ["left_ankle_roll_joint", "right_ankle_roll_joint"],
                "hip_roll": ["left_hip_roll_joint", "right_hip_roll_joint"]}
ESTOP_GROUPS["other"] = [n for n in ALL_NAMES if not any(n in g for g in ESTOP_GROUPS.values())]
# golem_safety's config whose e-stop the jobs check (the one lmg_real and lmg_sim launch by default), and GOLEM's checkout
SAFETY_CONFIG = "relax_safety_split"
GOLEM = Path(os.environ.get("GOLEM", Path.home() / "GOLEM"))
_SAFETY = {"config": SAFETY_CONFIG, "golem": GOLEM, "limits": None}


def safety_estop_limits(config: str = SAFETY_CONFIG, golem: Path = GOLEM) -> dict:
    """golem_safety's e-stop on the measured velocity and torque (golem_safety/README.md, Keys): {"velocity",
    "torque": (27,) in ALL_NAMES order}, the joint table's velocity (rad/s) and effort (N m) (robots/h12.yaml) times the
    config's limits.estop.velocity_ratio and torque_ratio (config/h12/<config>.yaml; a number or one per joint)."""
    import yaml
    root = Path(golem) / "core_ws" / "src" / "golem_safety"
    prof = yaml.safe_load(open(root / "robots" / "h12.yaml"))
    cfg = yaml.safe_load(open(root / "config" / "h12" / f"{config.removesuffix('.yaml')}.yaml"))
    table = {j["name"]: j for j in prof["joints"]}
    order = [j["name"] for j in sorted(prof["joints"], key=lambda j: j["slot"])]
    if missing := [n for n in ALL_NAMES if n not in table]:
        raise ValueError(f"golem_safety's h12 profile has no {missing}")
    estop = cfg["limits"]["estop"]

    def ratio(key):
        v = estop[key]
        return dict(zip(order, v if isinstance(v, list) else [v] * len(order)))
    vr, tr = ratio("velocity_ratio"), ratio("torque_ratio")
    return {"config": config, "velocity": np.array([table[n]["velocity"] * vr[n] for n in ALL_NAMES], float),
            "torque": np.array([table[n]["effort"] * tr[n] for n in ALL_NAMES], float)}


def safety_limits() -> dict:
    """The jobs' safety-layer limits (_SAFETY's config, loaded once per process)."""
    if _SAFETY["limits"] is None:
        _SAFETY["limits"] = safety_estop_limits(_SAFETY["config"], _SAFETY["golem"])
    return _SAFETY["limits"]


class EstopMargins:
    """GOLEM's safety-layer e-stop (module docstring): the smallest distance of each e-stop group's reported angles to
    the position limits (rad; < 0: tripped), and the largest |dq| and |tau| as a share of their limits (> 1: tripped)
    with the joint: counted from the first step a foot is on the ground on (estop_margin_*, estop_velocity_share,
    estop_torque_share, estop), and over the whole run, the airborne part too (*_all, estop_all). A sim attaches it
    as its safety_monitor for the per-physics-step velocity and torque."""

    def __init__(self, safety: dict | None = None):
        self.safety = safety if safety is not None else safety_limits()
        self.share = {k: (0.0, None) for k in ("velocity", "torque")}
        self.share_all = dict(self.share)
        self.idx = {g: [ALL_NAMES.index(n) for n in names] for g, names in ESTOP_GROUPS.items()}
        self.lo = {g: np.array([ESTOP_LIMITS[n][0] for n in names]) for g, names in ESTOP_GROUPS.items()}
        self.hi = {g: np.array([ESTOP_LIMITS[n][1] for n in names]) for g, names in ESTOP_GROUPS.items()}
        self.min = {g: math.inf for g in ESTOP_GROUPS}
        self.min_all = {g: math.inf for g in ESTOP_GROUPS}
        self.touched = False

    def update(self, q: np.ndarray, foot_forces: np.ndarray):
        self.touched |= bool((foot_forces > CONTACT_N).any())
        for g, i in self.idx.items():
            m = float(np.minimum(q[i] - self.lo[g], self.hi[g] - q[i]).min())
            self.min_all[g] = min(self.min_all[g], m)
            if self.touched:
                self.min[g] = min(self.min[g], m)

    def sample(self, dq: np.ndarray, tau: np.ndarray):
        """One physics step's measured |dq| and motor |tau| against the safety layer's limits."""
        for kind, x in (("velocity", dq), ("torque", tau)):
            s = np.abs(x) / self.safety[kind]
            i = int(np.argmax(s))
            if s[i] > self.share_all[kind][0]:
                self.share_all[kind] = (float(s[i]), ALL_NAMES[i])
            if self.touched and s[i] > self.share[kind][0]:
                self.share[kind] = (float(s[i]), ALL_NAMES[i])

    def record(self) -> dict:
        fin = lambda v: v if math.isfinite(v) else None  # noqa: E731  (never on the ground: nothing counted)
        out = {f"estop_margin_{g}": fin(v) for g, v in self.min.items()}
        out.update({f"estop_margin_{g}_all": v for g, v in self.min_all.items()})
        for kind in ("velocity", "torque"):
            out[f"estop_{kind}_share"], out[f"estop_{kind}_joint"] = self.share[kind]
            out[f"estop_{kind}_share_all"], out[f"estop_{kind}_joint_all"] = self.share_all[kind]
        out["estop"] = (any(v < 0 for v in self.min.values())
                        or any(self.share[k][0] > 1.0 for k in ("velocity", "torque")))
        out["estop_all"] = (any(v < 0 for v in self.min_all.values())
                            or any(self.share_all[k][0] > 1.0 for k in ("velocity", "torque")))
        return out
FLOOR_MARGIN, FLOOR_HOLD_S = 0.1, 0.5
STAND_WINDOW = (2.0, 10.0)
# the pre-pose engage: s on the gantry, s lowering, s easing to the start pose, the
# engage's time, s run after it; the hung start stays on the gantry this long after its engage
PP_HANG_S, PP_LOWER_S, PP_EASE_S, PP_ENGAGE_S, PP_AFTER_S, PP_HUNG_HOLD_S = 1.5, 1.0, 2.0, 8.0, 8.0, 2.0
PP_TETHER_K, PP_TETHER_D = 1500.0, 300.0  # N/m, N s/m: the rope's horizontal pull back to where it took over
# 27 joint angles, policy order (rad), measured on the robot over the last 20 ms before two of its engages
BAG_ENGAGE_Q = {"bag": REPO / "evals" / "deploy" / "data" / "bag_engage_q.npy",
                "bag1449": REPO / "evals" / "deploy" / "data" / "bag_engage_q_1449.npy"}
# the training's pre-pose joint offsets (locomanip_marl_env_cfg.PREPOSE_JOINT_RANGES; rad from the default pose)
PREPOSE_JOINT_RANGES = {"ankle_pitch": (-0.3, 0.15), "ankle_roll": (-0.1, 0.1), "knee": (-0.1, 0.2), "hip": (-0.1, 0.1),
                        "torso": (-0.05, 0.05), "shoulder": (-0.15, 0.15), "elbow": (-0.15, 0.15), "wrist": (-0.15, 0.15)}
# the torso IMU's gyro vibration: rad/s rms per rad/s rms of leg joint speed at vib_k 1 (on the robot 0.4-0.8 rad/s
# while the legs thrashed at a few rad/s); and the lowstate model's noise and lag (lowstate_imu.LowstateImuCfg), the
# robot's (the quaternion's per-step noise 0.001 deg standing, 0.025-0.046 walking; the gyro's 0.009-0.011 rad/s
# standing)
TORSO_GYRO_PER_DQ = 0.2
TORSO_GYRO_AXES = np.array([0.6, 1.0, 0.4])
LOWSTATE_QUAT_NOISE_DEG, LOWSTATE_LAG_MS, LOWSTATE_GYRO_NOISE = 0.05, 10.0, 0.01
# the pp table's pass: no fall, no safety-layer e-stop (EstopMargins), as every other gated cell, and the balance: the
# stance's pitch from 2 s on (deg, the pelvis against gravity) within this, since a robot that stands leaning back past
# it tips over when it stops walking. Its jump, torque, knee and at-limit columns are reported, not gated (Max,
# 2026-12-17: what the safety layer would not trigger passes; the stress and balance limits stay)
PP_MAX_STANCE_PITCH_DEG = 2.0


class StressMujoco(MarlMujoco):
    """MarlMujoco with the perturbations of one condition (CONDITIONS, f): the motors' strength and gain, the encoders'
    offsets, the drivers' joint-velocity low-pass, the joint targets' delay, the torso IMU as /lowstate reports it, a
    heavier torso, and the gantry (held, then lowered onto the feet)."""

    def __init__(self, actors, f: dict, deploy: dict, physics: str, rng: np.random.Generator):
        model = COL.robot_spec().compile()
        torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        model.body_mass[torso] += f["torso_kg"]
        super().__init__(actors, deploy, physics=physics, model=model,
                         drive=drive_params(physics) if f["drive"] else None)
        m = self.m
        self.f = f
        self.enc = np.zeros(len(ALL_NAMES))
        self.enc[:12] = rng.uniform(-f["enc"], f["enc"], 12)
        self.delay = int(round(f["delay_ms"] / 1000 / m.opt.timestep))
        if f["dq_lowpass_hz"] > 0.0:  # the robot's drivers' velocity low-pass, over the export's own
            self.set_dq_lowpass(dict(ROBOT_JOINT_VEL_LOWPASS, cutoff_hz=f["dq_lowpass_hz"]))
        self.res_freq = 20.0 + rng.uniform()
        self.res_phase = 2 * math.pi * rng.uniform()
        self.torso_body = torso
        # the torso IMU as /lowstate reports it: the quaternion lagged and biased, the gyro biased, noisy and shaken
        ranges = imu_bias_ranges(deploy["imu"])
        bias = {k: 0.5 * (lo + hi) for k, (lo, hi) in ranges.items()}
        if f["imu_pitch"] is not None:
            bias["pitch"] = ranges["pitch"][0 if f["imu_pitch"] == "lo" else 1]
        self.imu_bias_deg = bias
        r, pt, y = (math.radians(bias[k]) for k in ("roll", "pitch", "yaw"))
        rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
        ry = np.array([[math.cos(pt), 0, math.sin(pt)], [0, 1, 0], [-math.sin(pt), 0, math.cos(pt)]])
        rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
        self.R_bias = rz @ ry @ rx
        # training's draw (lowstate_imu.LowstateImuCfg: the robot's measured bias +- the range)
        self.gyro_bias = np.array([-0.0006, 0.0044, 0.0050]) + rng.uniform(-1, 1, 3) * np.array([0.003, 0.003, 0.005])
        self.NOISE = {**self.NOISE, "ang_vel": 0.0, "grav": 0.0}  # the model's own noise instead
        self.R_hist = deque(maxlen=int(round(LOWSTATE_LAG_MS / 1000 / m.opt.timestep)) + 1)
        self.weight = float(m.body_mass.sum() * -m.opt.gravity[2])
        self.rope_share, self.rope_anchor = 0.0, None
        self.pp_held = None  # the pre-pose's gantry: callable t -> pelvis height or None
        self.safety_monitor = None  # an EstopMargins: every physics step's measured dq and motor torque

    def held_z(self):
        """The gantry's pelvis height now, or None once let go."""
        if self.pp_held is not None:
            return self.pp_held(self.sub * self.m.opt.timestep)
        if self.f["hang_s"] <= 0:
            return None
        t = self.sub * self.m.opt.timestep
        if t < self.f["hang_s"]:
            return self.hold_pose[2] + HANG_LIFT
        if t < self.f["hang_s"] + LOWER_S:
            return self.hold_pose[2] + HANG_LIFT * (1 - (t - self.f["hang_s"]) / LOWER_S)
        return None

    def reset(self, rng):
        self.targets = deque(maxlen=self.delay + 1)
        self.leg_rms = 0.0
        self.sub = 0
        super().reset(rng)
        self.hold_pose = self.d.qpos[0:7].copy()
        if self.f["hang_s"] > 0:
            self.d.qpos[2] += HANG_LIFT
            mujoco.mj_forward(self.m, self.d)
        self.R_hist.clear()
        self.R_hist.append(self.d.site_xmat[self.imu_site].reshape(3, 3).copy())
        self.reported_gyro = self._raw_gyro()

    def imu(self):
        R = self.R_hist[0] @ self.R_bias  # lag substeps old once the deque is full
        n = np.radians(LOWSTATE_QUAT_NOISE_DEG) * self.rng.standard_normal(2)
        cr, sr, cp, sp = math.cos(n[0]), math.sin(n[0]), math.cos(n[1]), math.sin(n[1])
        R = R @ (np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))
        g = R.T @ np.array([0.0, 0.0, -1.0])
        return self._gyro.copy(), lead_gravity(g, self.reported_gyro, self.gravity_lead_s) if self.gravity_lead_s else g

    def rope(self):
        """The pre-pose's rope on the pelvis: rope_share of the weight up and a soft horizontal tether."""
        d = self.d
        d.xfrc_applied[self.pelvis] = 0.0
        if self.rope_share <= 0.0:
            self.rope_anchor = None
            return
        if self.rope_anchor is None:
            self.rope_anchor = d.qpos[0:2].copy()
        d.xfrc_applied[self.pelvis, 0:2] = -PP_TETHER_K * (d.qpos[0:2] - self.rope_anchor) - PP_TETHER_D * d.qvel[0:2]
        d.xfrc_applied[self.pelvis, 2] = self.rope_share * self.weight

    # the motor: what it measures (the encoders, + their offsets) and how strong it is (MarlMujoco.pd_torque and,
    # with the drive, its rotors' PD use these)
    def motor_q(self) -> np.ndarray:
        return self.reported_q() + self.enc

    def measured_q_now(self) -> np.ndarray:
        return self.motor_q()

    def pd_gains(self):
        k = self.f["strength"] * self.f["gain"]
        return k * self.kp, k * self.kd, self.f["strength"] * self.effort, self.enc

    def physics_step(self):
        m, d = self.m, self.d
        for _ in range(self.substeps):
            self.targets.append(self.applied.copy())
            target = self.targets[0]  # delay substeps old once the deque is full
            tau_motor = self.pd_torque(target) if self.safety_monitor is not None else None  # tau_est: the motors' PD
            d.ctrl[self.act_id] = self.actuate(target)
            self.rope()
            mujoco.mj_step(m, d)
            held = self.held_z()
            if held is not None:
                # the gantry: the pelvis kinematically held at its start pose, at height held
                d.qpos[0:2], d.qpos[2], d.qpos[3:7] = self.hold_pose[0:2], held, self.hold_pose[3:7]
                d.qvel[0:6] = 0.0
            qd = d.qvel[self.vadr].copy()
            self._sample_dq()
            self._sample_reading()
            if self.safety_monitor is not None:
                self.safety_monitor.sample(self.measured_dq_now(), tau_motor)
            self.sub += 1
            # the legs' motion, rad/s rms over 0.1 s: what drives the structure-borne shake
            self.leg_rms += m.opt.timestep / 0.1 * (math.sqrt(np.mean(qd[:12] ** 2)) - self.leg_rms)
            wave = math.sin(2 * math.pi * self.res_freq * self.sub * m.opt.timestep + self.res_phase)
            self.R_hist.append(d.site_xmat[self.imu_site].reshape(3, 3).copy())
            u = self._raw_gyro() + self.gyro_bias + LOWSTATE_GYRO_NOISE * self.rng.standard_normal(3)
            u += self.f["vib_k"] * TORSO_GYRO_PER_DQ * math.sqrt(2) * self.leg_rms * wave * TORSO_GYRO_AXES
            self.reported_gyro = u  # as /lowstate gives it, before the deploy's low-pass: what the gravity lead turns by
            self._gyro = self.gyro_lowpass(u, m.opt.timestep)
        self.last_tau = self.pd_torque(self.applied)

    def torso_roll(self):
        w, x, y, z = self.d.xquat[self.torso_body]
        return math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))

    def tilt(self):
        p, q = self.root()
        zb = qrot(q, np.array([0.0, 0.0, 1.0]))
        return math.acos(max(-1.0, min(1.0, zb[2])))

    def pitch(self):
        """The pelvis's pitch against gravity (rad), positive nose down (lmg_deploy's imu_calibration.tilt_deg)."""
        p, q = self.root()
        g = qrot(q * np.array([1.0, -1.0, -1.0, -1.0]), np.array([0.0, 0.0, -1.0]))
        return math.atan2(g[0], -g[2])


def command(t: float, profile: str) -> np.ndarray:
    if profile == "small60":
        # bag 1's trigger after a long stand: zero for 60 s, then the small profile's command
        t, profile = t - 50.0, "small"
    if profile == "zero" or t < 10.0:
        return np.zeros(3)
    vx = 0.04 if t < 12.0 else 0.04 + (0.3 - 0.04) * min((t - 12.0) / 2.0, 1.0)
    return np.array([vx, 0.01, 0.04])


def prepose_pose(sim: StressMujoco, start: str, rng: np.random.Generator) -> np.ndarray:
    """The joint angles (policy order) the pre-pose eases to before the engage."""
    if start in BAG_ENGAGE_Q:
        return np.load(BAG_ENGAGE_Q[start]).astype(float)
    if start != "random":
        return sim.default.copy()
    q = sim.default.copy()
    for i, name in enumerate(ALL_NAMES):
        for key, (lo, hi) in PREPOSE_JOINT_RANGES.items():
            if key in name:
                q[i] += rng.uniform(lo, hi)
                break
    return np.clip(q, sim.lower, sim.upper)


def run_prepose_job(job, video: str | None = None):
    """One pre-pose engage (module docstring, prepose): the sequence, the engage, PP_AFTER_S of policy."""
    torch.set_num_threads(1)
    export, deploy, cond, profile, plant, seed, seconds, drive = job
    f = dict(NOMINAL, **CONDITIONS[cond])
    f["drive"] = bool(drive or f["drive"])
    actors = {a: Recurrent(torch.jit.load(os.path.join(export, f"{a}.pt"), map_location="cpu").eval())
              for a in ("legs", "arms")}
    rng = np.random.default_rng(seed)
    sim = StressMujoco(actors, f, deploy, plant, rng)
    sim.reset(rng)
    estop = EstopMargins()
    sim.safety_monitor = estop
    d, start, DT = sim.d, f["prepose"], sim.policy_dt
    d.qpos[sim.qadr], d.qvel[:] = sim.default, 0.0
    mujoco.mj_forward(sim.m, d)
    sim.hold_pose = d.qpos[0:7].copy()
    d.qpos[2] += HANG_LIFT
    mujoco.mj_forward(sim.m, d)
    lowered = PP_ENGAGE_S + PP_HUNG_HOLD_S if start == "hung" else PP_HANG_S
    sim.pp_held = lambda t: (sim.hold_pose[2] + HANG_LIFT if t < lowered else
                             sim.hold_pose[2] + HANG_LIFT * (1 - (t - lowered) / PP_LOWER_S) if t < lowered + PP_LOWER_S
                             else None)
    pose = prepose_pose(sim, start, rng)
    sim.R_hist.clear()
    sim.R_hist.append(d.site_xmat[sim.imu_site].reshape(3, 3).copy())
    writer = renderer = None
    if video:
        import imageio
        W, H = 640, 544
        sim.m.vis.global_.offwidth, sim.m.vis.global_.offheight = max(W, sim.m.vis.global_.offwidth), max(H, sim.m.vis.global_.offheight)
        renderer = mujoco.Renderer(sim.m, H, W)
        cams = []
        for az in (90.0, 180.0):  # side, front
            c = mujoco.MjvCamera()
            c.type, c.trackbodyid, c.distance, c.elevation, c.azimuth = mujoco.mjtCamera.mjCAMERA_TRACKING, sim.pelvis, 3.2, -12.0, az
            cams.append(c)
        writer = imageio.get_writer(video, fps=50, codec="libx264", quality=8, macro_block_size=8)
    engaged, obs, rec, k = False, None, [], 0
    fell_t, w0 = None, None
    total = PP_ENGAGE_S + PP_AFTER_S
    with torch.no_grad():
        while k * DT < total:
            t = k * DT
            on_feet = t >= lowered + PP_LOWER_S
            sim.rope_share = (f["rope"] if on_feet and not (engaged and f["release"]) else 0.0)
            if start == "hung" and on_feet and f["release"]:
                sim.rope_share = 0.0
            if not engaged and t >= PP_ENGAGE_S:
                # lmg_deploy's controller.reset: LSTM zeroed, the previous actions the measured offsets, the arms'
                # residual zero and their trajectory from the measured angles, a zero command at the gait clock's start
                for a in actors.values():
                    a.reset_state()
                sim.start_episode(held_target=sim.applied.copy())
                engaged = True
                obs = sim.observations()
                w0 = np.linalg.norm(sim.wrist_poses_b()[:, :3] - sim.believed[:, :3], axis=1).mean()
            prev = sim.applied.copy()
            if engaged:
                obs = sim.step(obs)
            else:
                # the pre-pose at the policy's gains: the default pose, eased to the start pose once on the feet
                t0 = PP_HANG_S + PP_LOWER_S + 0.5
                wgt = 0.0 if start in ("settled", "hung") else float(np.clip((t - t0) / PP_EASE_S, 0.0, 1.0))
                sim.applied[:] = sim.default + wgt * (pose - sim.default)
                sim.physics_step()
            jump = np.abs(sim.applied - prev)
            q = sim.measured_q()
            estop.update(sim.motor_q(), sim.foot_forces())
            tilt = sim.tilt()
            rec.append({"t": t - PP_ENGAGE_S, "engaged": engaged, "jump_legs": jump[:12].copy(), "jump_arms": jump[13:].copy(),
                        "tau_share": float(np.max(np.abs(sim.last_tau[:12]) / sim.effort[:12])),
                        "knee_off": float(np.abs(q[KNEE_IDX] - sim.default[KNEE_IDX]).mean()),
                        "target": sim.applied[:12].copy(), "tilt": tilt, "pitch": sim.pitch(), "z": float(d.qpos[2]),
                        "wrist_err": float(np.linalg.norm(sim.wrist_poses_b()[:, :3] - sim.believed[:, :3], axis=1).mean())})
            if engaged and fell_t is None and (tilt > FALL_TILT or d.qpos[2] < FALL_HEIGHT):
                fell_t = t - PP_ENGAGE_S
            if writer is not None and k % max(1, int(round(1 / 50 / DT))) == 0:
                import cv2
                frames = []
                for c in cams:
                    renderer.update_scene(d, c)
                    frames.append(renderer.render().copy())
                img = np.concatenate(frames, axis=1)
                if not engaged:
                    phase = ("PRE-POSE: on gantry" if not on_feet and t < lowered else "PRE-POSE: lowering" if not on_feet
                             else f"PRE-POSE: rope {f['rope']:.0%}" + ("" if start in ("settled", "hung") else f", easing to the {start} pose"))
                else:
                    phase = f"POLICY ENGAGED +{t - PP_ENGAGE_S:.2f} s" + (" (rope released)" if f["release"] else f" (rope {f['rope']:.0%})")
                lines = [f"{cond}  {os.path.basename(os.path.normpath(export))}", f"t = {t:5.2f} s   {phase}",
                         f"leg target jump this step: max {jump[:12].max():.2f} rad   max leg torque {rec[-1]['tau_share']:.0%} of limit",
                         f"knees off default {rec[-1]['knee_off']:.2f} rad   tilt {math.degrees(tilt):4.1f} deg" + ("   FELL" if fell_t is not None else "")]
                for i, line in enumerate(lines):
                    y = 26 + 24 * i
                    cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                writer.append_data(img)
            k += 1
            if fell_t is not None and t - PP_ENGAGE_S > fell_t + 1.5:
                break
    if writer is not None:
        writer.close()
    eng = [r for r in rec if r["engaged"]]
    first = [r for r in eng if r["t"] < 0.5]
    after = [r for r in eng if r["t"] >= 2.0]
    T = np.array([r["target"] for r in after]) if after else np.zeros((0, 12))
    lo, hi = sim.lower[:12], sim.upper[:12]
    at_limit = float(((np.abs(T - lo) < 2e-3) | (np.abs(T - hi) < 2e-3)).any(1).mean()) if len(T) else None
    err = lambda s: next((r["wrist_err"] for r in eng if r["t"] >= s), None)  # noqa: E731
    return {"cond": cond, "profile": profile, "plant": plant, "seed": seed, "prepose": True,
            "fell": fell_t is not None, "fall_t": fell_t, **estop.record(),
            "first_mean_jump": float(np.mean([r["jump_legs"].mean() for r in first])),
            "first_max_jump": float(np.max([r["jump_legs"].max() for r in first])),
            # 0.5-1 s after the engage
            "second_mean_jump": float(np.mean([r["jump_legs"].mean() for r in eng if 0.5 <= r["t"] < 1.0])),
            "first_torque_share": float(np.max([r["tau_share"] for r in first])),
            "knee_off": float(np.mean([r["knee_off"] for r in after])) if after else None,
            "at_limit": at_limit,
            "pre_knee_off": float(np.mean([r["knee_off"] for r in rec if not r["engaged"] and r["t"] > -0.5])),
            "wrist_err_mm": [1000 * x if x is not None else None for x in (w0, err(0.25), err(0.5), err(1.0))],
            "arm_max_jump": float(np.max([r["jump_arms"].max() for r in eng])),
            "max_tilt_deg": float(math.degrees(max(r["tilt"] for r in eng))),
            # the stance's mean pitch from 2 s on (deg, + nose down)
            "stance_pitch_deg": float(math.degrees(np.mean([r["pitch"] for r in after]))) if after and fell_t is None else None}


def run_job(job):
    torch.set_num_threads(1)
    export, deploy, cond, profile, plant, seed, seconds, drive = job
    f = dict(NOMINAL, **CONDITIONS[cond])
    f["drive"] = bool(drive or f["drive"])
    if f["prepose"]:
        return run_prepose_job(job)
    actors = {a: Recurrent(torch.jit.load(os.path.join(export, f"{a}.pt"), map_location="cpu").eval())
              for a in ("legs", "arms")}
    rng = np.random.default_rng(seed)
    sim = StressMujoco(actors, f, deploy, plant, rng)
    sim.reset(rng)
    DT = sim.policy_dt
    obs = sim.observations()
    for a, net in actors.items():
        takes = int(deploy[a]["num_obs"])
        if takes != len(obs[a]):
            # not SystemExit: in a pool worker it would end the worker and leave the pool waiting
            raise ValueError(f"{a}: the network takes {takes} inputs, the sim gives {len(obs[a])}")
    steps = int(seconds / DT)
    lower = sim.lower[ANKLE_IDX]
    rec = {k: [] for k in ("target", "dq", "q_knee", "tau_knee", "fz", "roll", "z", "tilt", "lstm")}
    estop = EstopMargins()
    sim.safety_monitor = estop
    # on its feet from here (the contact hang: free of the rope from here)
    t0 = f["hang_s"] + LOWER_S if f["hang_s"] > 0 else f["contact_hang_s"]
    fell_at = steps
    with torch.no_grad():
        for k in range(steps):
            sim.vel_cmd = command(k * DT - t0, profile)
            if f["contact_hang_s"] > 0:  # the gantry's rope on the pelvis until released
                sim.rope_share = f["rope"] if k * DT < f["contact_hang_s"] else 0.0
            period = int(round(f["lstm_reset_s"] / DT)) if f["lstm_reset_s"] > 0 else 0
            if period and k > 0 and k % period == 0:
                for a in ("legs", "arms"):
                    if f["lstm_reset_which"] in ("both", a):
                        actors[a].reset_state()
            obs = sim.step(obs)
            d = sim.d
            rec["target"].append(sim.applied[:12].copy())
            rec["dq"].append(d.qvel[sim.vadr][:12].copy())
            rec["q_knee"].append(d.qpos[sim.qadr][KNEE_IDX].copy())
            rec["tau_knee"].append(sim.last_tau[KNEE_IDX].copy())
            rec["fz"].append(sim.foot_forces())
            rec["roll"].append(sim.torso_roll())
            rec["z"].append(d.qpos[2])
            rec["tilt"].append(sim.tilt())
            rec["lstm"].append(actors["legs"].state_norm())
            estop.update(sim.motor_q(), rec["fz"][-1])  # before the fall check: a run that falls counts its last step
            if rec["tilt"][-1] > FALL_TILT or rec["z"][-1] < FALL_HEIGHT:
                fell_at = k
                break
    A = {k: np.array(v) for k, v in rec.items()}
    n = len(A["z"])
    t = np.arange(n) * DT - t0
    # ankle at its floor for over FLOOR_HOLD_S
    at_floor = (A["target"][:, [4, 10]] <= lower + FLOOR_MARGIN).any(1)
    run, floor_hold = 0.0, False
    for v in at_floor:
        run = run + DT if v else 0.0
        floor_hold |= run > FLOOR_HOLD_S
    W = int(1.0 / DT)
    settled = t >= STAND_WINDOW[0]
    dq2 = np.where(settled, (A["dq"] ** 2).mean(1), 0.0)
    if n > W:
        c = np.concatenate([[0.0], np.cumsum(dq2)])
        win = np.sqrt((c[W:] - c[:-W]) / W)
        worst = int(win.argmax())
        seg = A["target"][worst:worst + W] - A["target"][worst:worst + W].mean(0)
        p = (np.abs(np.fft.rfft(seg, axis=0)) ** 2).sum(1)
        freq = float(np.fft.rfftfreq(len(seg), DT)[1:][p[1:].argmax()])
        worst_rms = float(win.max())
    else:
        freq, worst_rms = float("nan"), float("nan")
    s0, s1 = (int((x + t0) / DT) for x in STAND_WINDOW)
    stand = {}
    if n > s1:
        fz = A["fz"][s0:s1].clip(min=0)
        share = float(fz[:, 0].sum() / max(fz.sum(), 1e-6))
        stand = {"knee_q": A["q_knee"][s0:s1].mean(0).tolist(), "knee_tau": A["tau_knee"][s0:s1].mean(0).tolist(),
                 "left_share": share, "imbalance": abs(share - 0.5) * 2,
                 "ankle_target": A["target"][s0:s1][:, [4, 10]].mean(0).tolist(),
                 "roll_deg": float(np.degrees(A["roll"][s0:s1].mean()))}
    lstm = A["lstm"]
    late = lstm[int(t0 / DT) + int(5 / DT):]
    return {"cond": cond, "profile": profile, "plant": plant, "seed": seed, "fell": fell_at < steps, **estop.record(),
            "fall_t": float(fell_at * DT - t0) if fell_at < steps else None, "ankle_floor": bool(floor_hold),
            "lstm_c_5s": float(lstm[min(int((t0 + 5) / DT), n - 1)]), "lstm_c_end": float(lstm[-1]),
            "lstm_c_max_after_5s": float(late.max()) if len(late) else None,
            "last_ankle_target": A["target"][-int(2 / DT):][:, [4, 10]].mean(0).tolist(),
            "worst_dq_rms": worst_rms, "freq": freq, **stand}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--conditions", default=None)
    parser.add_argument("--profiles", default="zero,small")
    parser.add_argument("--plants", default="robocasa,isaac")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=max(os.cpu_count() - 4, 1))
    parser.add_argument("--out", default=None)
    parser.add_argument("--video", default=None, help="render one job of this pp_* condition (seed 0) to an mp4")
    parser.add_argument("--drive", default="off", choices=["on", "off"],
                        help="on: every condition with the robot's hip-roll drive (evals/mujoco/drive.py)")
    parser.add_argument("--safety_config", default=SAFETY_CONFIG,
                        help="golem_safety's H1-2 config whose e-stop every job checks (module docstring)")
    parser.add_argument("--golem", default=str(GOLEM), help="GOLEM's checkout (golem_safety's profile and configs)")
    COL.add_argument(parser)
    args = parser.parse_args()
    drive = args.drive == "on"
    _SAFETY.update(config=args.safety_config, golem=Path(args.golem))
    safety = safety_limits()  # here, before the pool: a missing config stops the run at once
    deploy = load_deploy_cfg(args.export)
    out = Path(args.out or REPO / "logs/hw_stress_mujoco" / args.label)
    if args.video:
        out.mkdir(parents=True, exist_ok=True)
        path = str(out / f"{args.video}.mp4")
        plant = args.plants.split(",")[0]
        r = run_prepose_job((os.path.abspath(args.export), deploy, args.video, "zero", plant, 0, 0.0, drive), video=path)
        print(json.dumps(r), flush=True)
        print(f"[stress-mj] wrote {path}", flush=True)
        return
    names = args.conditions.split(",") if args.conditions else [c for c in CONDITIONS if not c.startswith("pp_")]
    if "pp" in names:  # the pre-pose grid
        names = [c for c in names if c != "pp"] + [c for c in CONDITIONS if c.startswith("pp_")]
    jobs = [(os.path.abspath(args.export), deploy, c, p, pl, s, args.seconds, drive) for c in names
            for p in (["zero"] if CONDITIONS[c].get("prepose") else args.profiles.split(","))
            for pl in args.plants.split(",") for s in range(args.seeds)]
    print(f"[stress-mj] {args.label}: {len(jobs)} jobs on {args.workers} workers, drive {args.drive}", flush=True)

    def estop_cell(rs):
        """A cell's e-stop record: the share of runs that crossed GOLEM's safety-layer e-stop (falls included), the
        smallest position margin per group (rad) and the largest velocity and torque shares (with the joint) over its
        runs."""
        def worst(k):
            vals = [r[k] for r in rs if r.get(k) is not None]
            return float(min(vals)) if vals else None

        def top(kind, sfx=""):
            r = max(rs, key=lambda r: r[f"estop_{kind}_share{sfx}"]) if rs else None
            return {f"estop_{kind}_share{sfx}": r[f"estop_{kind}_share{sfx}"] if r else None,
                    f"estop_{kind}_joint{sfx}": r[f"estop_{kind}_joint{sfx}"] if r else None}
        return {"estop_pct": 100 * float(np.mean([r["estop"] for r in rs])) if rs else None,
                "estop_all_pct": 100 * float(np.mean([r["estop_all"] for r in rs])) if rs else None,
                **{f"estop_margin_{g}{sfx}": worst(f"estop_margin_{g}{sfx}") for g in ESTOP_GROUPS for sfx in ("", "_all")},
                **{k: v for kind in ("velocity", "torque") for sfx in ("", "_all") for k, v in top(kind, sfx).items()}}
    with Pool(args.workers) as pool:
        results = []
        for i, r in enumerate(pool.imap_unordered(run_job, jobs)):
            results.append(r)
            if (i + 1) % 50 == 0:
                print(f"[stress-mj] {i + 1}/{len(jobs)}", flush=True)

    cells, pp_cells = {}, {}
    for c in [c for c in names if CONDITIONS[c].get("prepose")]:
        for pl in args.plants.split(","):
            rs = [r for r in results if r["cond"] == c and r["plant"] == pl]
            med = lambda k: float(np.median([r[k] for r in rs if r[k] is not None])) if any(r[k] is not None for r in rs) else None  # noqa: E731
            worst = lambda k: float(np.max([r[k] for r in rs if r[k] is not None])) if any(r[k] is not None for r in rs) else None  # noqa: E731
            cell = {"runs": len(rs), "fell_pct": 100 * float(np.mean([r["fell"] for r in rs])),
                    "first_mean_jump": med("first_mean_jump"), "first_mean_jump_worst": worst("first_mean_jump"),
                    "first_max_jump": worst("first_max_jump"), "first_torque_share": worst("first_torque_share"),
                    "second_mean_jump_worst": worst("second_mean_jump"),
                    "knee_off": med("knee_off"), "knee_off_worst": worst("knee_off"), "at_limit": worst("at_limit"),
                    "pre_knee_off": med("pre_knee_off"), "arm_max_jump": worst("arm_max_jump"),
                    "max_tilt_deg": worst("max_tilt_deg"),
                    "stance_pitch_deg": med("stance_pitch_deg"),
                    "stance_pitch_range": ([float(np.min(sp)), float(np.max(sp))] if (sp := [r["stance_pitch_deg"] for r in rs
                                           if r["stance_pitch_deg"] is not None]) else None),
                    "wrist_err_mm": np.median([r["wrist_err_mm"] for r in rs], axis=0).tolist(), **estop_cell(rs)}
            cell["pass"] = bool(cell["fell_pct"] == 0 and cell["estop_pct"] == 0
                                and cell["stance_pitch_range"] is not None
                                and max(map(abs, cell["stance_pitch_range"])) <= PP_MAX_STANCE_PITCH_DEG)
            pp_cells[f"{c}/{pl}"] = cell
    for c in [c for c in names if not CONDITIONS[c].get("prepose")]:
        for pl in args.plants.split(","):
            for p in args.profiles.split(","):
                rs = [r for r in results if r["cond"] == c and r["plant"] == pl and r["profile"] == p]
                st = [r for r in rs if "knee_q" in r]
                mean = lambda k: np.mean([r[k] for r in st], axis=0).tolist() if st else None  # noqa: E731
                falls = [r["fall_t"] for r in rs if r["fell"]]
                cells[f"{c}/{pl}/{p}"] = {
                    "runs": len(rs), "fell_pct": 100 * len(falls) / len(rs),
                    "fall_t_median": float(np.median(falls)) if falls else None,
                    "ankle_floor_pct": 100 * float(np.mean([r["ankle_floor"] for r in rs])),
                    "worst_dq_rms_median": float(np.nanmedian([r["worst_dq_rms"] for r in rs])),
                    "freq_median": float(np.nanmedian([r["freq"] for r in rs])),
                    "knee_q": mean("knee_q"), "knee_tau": mean("knee_tau"), "left_share": mean("left_share"),
                    "imbalance": mean("imbalance"), "ankle_target": mean("ankle_target"), "roll_deg": mean("roll_deg"),
                    "lstm_c_5s": float(np.mean([r["lstm_c_5s"] for r in rs])),
                    "lstm_c_end": float(np.mean([r["lstm_c_end"] for r in rs])),
                    "last_ankle_target": np.mean([r["last_ankle_target"] for r in rs], axis=0).tolist(),
                    **estop_cell(rs),
                }
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"label": args.label, "mujoco": mujoco.__version__, "export": os.path.abspath(args.export), "seeds": args.seeds,
               "seconds": args.seconds, "drive": args.drive, "colliders": args.colliders, "estop_limits": ESTOP_LIMITS,
               "safety_config": safety["config"], "golem": str(_SAFETY["golem"]),
               "estop_velocity_limits": dict(zip(ALL_NAMES, safety["velocity"].tolist())),
               "estop_torque_limits": dict(zip(ALL_NAMES, safety["torque"].tolist())), "cells": cells,
               "pp_cells": pp_cells, "runs": results},
              open(out / "summary.json", "w"), indent=1, default=float)

    def fmt(v, f="{:.2f}"):
        if v is None:
            return "-"
        if isinstance(v, list):
            return "/".join(f.format(x) for x in v)
        return f.format(v)

    def shares(r):
        return " / ".join(f"{fmt(r.get(f'estop_{k}_share'))} ({(r.get(f'estop_{k}_joint') or '-').replace('_joint', '')})"
                          for k in ("velocity", "torque"))

    md = [f"# MuJoCo stress test: {args.label}", "", f"`{os.path.abspath(args.export)}`, {args.seeds} seeds per cell,"
          f" {args.seconds:g} s, CL_Assets h1_2_magpie.xml at 500 Hz, hip-roll drive {args.drive}. E-stop: the runs that"
          f" crossed GOLEM's safety-layer e-stop (golem_safety {safety['config']}) from the first foot contact on, falls"
          " included: the reported angles 1 deg inside each measured stop, the ankles 1 deg + 0.02"
          " (assets/h1_2_limits.py), and the reported |dq| and the motors' |tau| under the joint table's velocity and"
          " effort times the config's ratios; the smallest position margins (rad) of the ankle rolls, the hip rolls and"
          " the other joints (in brackets the ankle and hip rolls' over the whole run, the airborne part too), and the"
          " largest |dq| and |tau| shares of their limits.", "",
          "| cell | fell % | fall t s | ankle floor % | worst dq rms | f Hz | knee q L/R | knee tau L/R | left load |"
          " imbalance | ankle tgt L/R | roll deg | LSTM |c| 5 s / end | last 2 s ankle tgt | e-stop % |"
          " margin ankle / hip roll / other | dq / tau share of e-stop |", "|" + "---|" * 17]
    for key, r in cells.items():
        md.append(f"| {key} | {r['fell_pct']:.0f} | {fmt(r['fall_t_median'], '{:.1f}')} | {r['ankle_floor_pct']:.0f} |"
                  f" {r['worst_dq_rms_median']:.2f} | {r['freq_median']:.1f} | {fmt(r['knee_q'])} |"
                  f" {fmt(r['knee_tau'], '{:.0f}')} | {fmt(r['left_share'])} | {fmt(r['imbalance'])} |"
                  f" {fmt(r['ankle_target'])} | {fmt(r['roll_deg'], '{:.1f}')} |"
                  f" {r['lstm_c_5s']:.3f} / {r['lstm_c_end']:.3f} | {fmt(r['last_ankle_target'])} |"
                  f" {r['estop_pct']:.0f} ({r['estop_all_pct']:.0f}) | {fmt(r['estop_margin_ankle_roll'], '{:.3f}')} /"
                  f" {fmt(r['estop_margin_hip_roll'], '{:.3f}')} / {fmt(r.get('estop_margin_other'), '{:.3f}')}"
                  f" ({r['estop_margin_ankle_roll_all']:.3f} / {r['estop_margin_hip_roll_all']:.3f}) | {shares(r)} |")
    if pp_cells:
        md += ["", "Pre-pose engage (zero command; the first 0.5 s after the engage, the stance from 2 s on). Pass: no"
               f" fall and no safety-layer e-stop (golem_safety {safety['config']}, as above) in any seed, and the"
               f" stance's pelvis pitch from 2 s on within +-{PP_MAX_STANCE_PITCH_DEG} deg (every seed; + nose down);"
               " the jump, torque, knee and at-limit columns are reported, not gated.", "",
               "| cell | pass | fell % | 0.5 s mean jump med / worst | 0.5-1 s worst | 0.5 s max jump |"
               " 0.5 s torque/limit | knee off med / worst | at limit | knee off pre-pose |"
               " wrist err mm at 0/0.25/0.5/1 s | arm max jump | max tilt deg | stance pitch deg med (min / max) |"
               " e-stop % | margin ankle / hip roll | dq / tau share of e-stop |",
               "|" + "---|" * 17]
        for key, r in pp_cells.items():
            md.append(f"| {key} | {'yes' if r['pass'] else 'NO'} | {r['fell_pct']:.0f} | {fmt(r['first_mean_jump'], '{:.3f}')} /"
                      f" {fmt(r['first_mean_jump_worst'], '{:.3f}')} | {fmt(r.get('second_mean_jump_worst'), '{:.3f}')} |"
                      f" {fmt(r['first_max_jump'])} | {fmt(r['first_torque_share'])} |"
                      f" {fmt(r['knee_off'])} / {fmt(r['knee_off_worst'])} |"
                      f" {fmt(r['at_limit'], '{:.1%}')} | {fmt(r['pre_knee_off'])} | {fmt(r['wrist_err_mm'], '{:.0f}')} |"
                      f" {fmt(r['arm_max_jump'])} | {fmt(r['max_tilt_deg'], '{:.1f}')} |"
                      f" {fmt(r.get('stance_pitch_deg'), '{:+.1f}')} ({fmt(r.get('stance_pitch_range'), '{:+.1f}')}) |"
                      f" {r['estop_pct']:.0f} ({r['estop_all_pct']:.0f}) | {fmt(r['estop_margin_ankle_roll'], '{:.3f}')} /"
                      f" {fmt(r['estop_margin_hip_roll'], '{:.3f}')} | {shares(r)} |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    print(f"[stress-mj] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
