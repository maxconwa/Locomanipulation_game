"""The two-agent policy loop of LocoManip-Marl-Paper-v0 ported to MuJoCo, for sim-to-sim checks without ROS.

Mirrors, step for step, what the Isaac env computes (locomanip_marl_env.py, mdp/actions.py, mdp/commands.py, the
observation terms), for an exported policy and its deploy settings (`settings`: the export's <name>.yaml with
export.yaml over it):

    policy step       control_dt; actions -> joint targets; MuJoCo steps of 2 ms with PD torques recomputed each
                      step; then the commands and the actors' observations (with the training noise) for the next step
    legs action       target = default_joint_pos + leg_action_scales a, inside the joint limits plus target_margin and
                      the run's target_limits, then inside the targets whose PD torque at the measured state stays
                      within torque_headroom of the effort limit
    arms action       mdp.IKPostureArmAction: the trajectory to the arm command's joint solution, the gravity offset,
                      the pose-error integral, the integrated residual times arm_residual_scales and its latch
                      (export.yaml arm_ik), with the same bounds. It drives the upper body: torso_joint and both arms
                      (15 joints, one coupled solve) for a run that unlocked the torso (arm_ik.solve.use_torso), else
                      the 14 arm joints with the torso held at its default angle
    PD                tau = kp (target - q) - kd qd, clipped to the effort limit (kp, kd from the export)
    velocity command  vel_cmd through the run's command_filter_tau low-pass; the gait clock stands under zero_cmd_eps
    arm command       mdp.ArmTargetsCommand for one robot: a wrist pose per arm in the pelvis frame, set by
                      set_arm_goal (riding on the stance frame, the pelvis at stance_height over the floor)
                      or clear_arm_goal (each wrist's rest pose), with its joint solution re-solved every step
    observations      each actor's terms in the export's order (legs_obs_terms, arms_obs_terms): the torso IMU with
                      its gyro low-pass sampled at every MuJoCo step, the gait phase's sin and cos, the agent's own
                      reward-share lambda (set_reward_share)

Joint limits, for the target bounds and as the physical stops: the measured ones (assets/h1_2_joint_limits.yaml), written
over the MJCF's ranges. With measured_limits=False: the URDF's and the MJCF's own.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import collections

import mujoco
import numpy as np
import torch

from evals.common.target_odometry import TargetOdometry

from . import common as C
from .colliders import robot_spec
from .drive import SeriesDrive
from .version import MUJOCO  # noqa: F401  (refuses another MuJoCo than the tests')

LEG_NAMES = ["left_hip_yaw_joint", "left_hip_pitch_joint", "left_hip_roll_joint", "left_knee_joint",
             "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_yaw_joint", "right_hip_pitch_joint",
             "right_hip_roll_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"]
ARM_NAMES = [f"{s}_{j}_joint" for s in ("left", "right") for j in
             ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
ALL_NAMES = LEG_NAMES + ["torso_joint"] + ARM_NAMES                    # the observations' joint order
TORSO = 12


def _task_module(*path: str):
    """A plain-torch module of the task package, loaded by path: the package's __init__ needs Isaac Lab."""
    import importlib.util
    file = C.REPO.joinpath("source", "locomanipulation_game", "locomanipulation_game", "tasks", "locomanip_marl", *path)
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AK = _task_module("mdp", "arm_kinematics.py")  # the arms' kinematics: the joint solve, gravity torques, self-collision
JN = _task_module("joint_noise.py")            # the encoders' noise


def _asset_module(name: str):
    """A plain module of the assets package, loaded by path."""
    import importlib.util
    file = C.REPO.joinpath("source", "locomanipulation_game", "locomanipulation_game", "assets", name)
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HL = _asset_module("h1_2_limits.py")           # GolemSysID's measured joint stops and the e-stop / clip rule on them
HD = _asset_module("h1_2_dynamics.py")         # 2026-12-16 measured per-joint dynamics, armatures, and gripper gravcomp


def arm_kinematics(assets: Path = C.DEFAULT_ASSETS, torso_q: float = 0.0):
    """The task's ArmKinematics on the CL_Assets URDF and collision spheres, in double precision."""
    return AK.ArmKinematics(assets / "ros_assets" / "h1_2_magpie.urdf",
                            assets / "curobo_assets" / "h1_2_magpie_curobo.yml", torso_q=torso_q, dtype=torch.float64)


def mjcf_path(assets: Path = C.DEFAULT_ASSETS) -> Path:
    return assets / "mujoco_assets" / "h1_2_magpie.xml"


PIN_WELD = "pelvis_pin"


def with_pelvis_weld(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """spec with the pelvis welded to the world (PIN_WELD), which MarlMujoco(pinned=True) places at each reset. Setting
    the pelvis's qpos back after each step alone leaves the robot falling freely within the step: the arms near
    weightless (shoulder pitch held by 0.9 of its 8 Nm of gravity)."""
    eq = spec.add_equality()
    eq.name, eq.type, eq.objtype, eq.name1 = PIN_WELD, mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
    eq.solref, eq.solimp = [0.004, 1.0], [0.99, 0.999, 0.001, 0.5, 2.0]
    return spec


def pinned_model(assets: Path = C.DEFAULT_ASSETS) -> mujoco.MjModel:
    """The CL_Assets MJCF compiled with the pelvis weld, for MarlMujoco(pinned=True)."""
    return with_pelvis_weld(robot_spec(assets)).compile()


def urdf_limits(urdf: Path) -> dict[str, tuple[float, float]]:
    out = {}
    for j in ET.parse(urdf).getroot().iter("joint"):
        lim = j.find("limit")
        if lim is not None and j.get("type") in ("revolute", "prismatic"):
            out[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    return out


# ---------------------------------------------------------------- quaternion helpers (w, x, y, z), numpy

def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qrot(q, v):
    return qmul(qmul(q, np.r_[0.0, v]), qconj(q))[1:]


def qunique(q):
    return -q if q[0] < 0 else q


def axis_angle(q):
    """Isaac Lab's axis_angle_from_quat: rotation vector of q (w first), shortest way round."""
    q = qunique(q / np.linalg.norm(q))
    s = np.linalg.norm(q[1:])
    if s < 1e-9:
        return 2.0 * q[1:]
    angle = 2.0 * math.atan2(s, q[0])
    return q[1:] / s * angle


def relative(pos_a, quat_a, pose):
    """T_a^-1 o pose for pose (7,) = (x y z qw qx qy qz); qw >= 0."""
    qi = qconj(quat_a)
    return np.r_[qrot(qi, pose[:3] - pos_a), qunique(qmul(qi, pose[3:]))]


def apply(pos_a, quat_a, pose):
    """T_a o pose for pose (7,) = (x y z qw qx qy qz)."""
    return np.r_[pos_a + qrot(quat_a, pose[:3]), qmul(quat_a, pose[3:])]


def yaw_only(q):
    """The heading part of a w-first quaternion: the rotation about world z."""
    w, x, y, z = q
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def xyzw(pose):
    return np.r_[pose[:3], pose[4:7], pose[3]]


def pose_error(target, current):
    """Isaac Lab's compute_pose_error (axis-angle): (6,) [position, rotation vector] taking current to target, both
    (7,) = (x y z qw qx qy qz)."""
    return np.r_[target[:3] - current[:3], axis_angle(qmul(target[3:], qconj(current[3:])))]


# ---------------------------------------------------------------- the sim


def imu_bias_ranges(imu: dict) -> dict:
    """The torso IMU's trained orientation bias ranges in an export's imu block (deg, roll / pitch / yaw: [lo, hi]):
    the calibration's error for imu.orientation calibrated and calibrated_lead (residual_deg), the raw offset otherwise (quat_bias_deg)."""
    return {k: tuple(v) for k, v in imu["residual_deg" if imu["orientation"].startswith("calibrated") else "quat_bias_deg"].items()}


class GyroLowpass:
    """lmg_deploy.gyro_lowpass.GyroLowpass: per axis, a 2nd-order Butterworth at cutoff_hz, exact ZOH discretization over
    each sample's dt, started (and restarted by reset) at x = (u, 0)."""

    ZETA = 1.0 / math.sqrt(2.0)

    def __init__(self, cutoff_hz: float):
        w = 2.0 * math.pi * float(cutoff_hz)
        self._a = np.array([[0.0, 1.0], [-w * w, -2.0 * self.ZETA * w]])
        self._b = np.array([0.0, w * w])
        self._sigma, self._wd, self._w2 = self.ZETA * w, w * math.sqrt(1.0 - self.ZETA ** 2), w * w
        self._x = None

    def reset(self):
        self._x = None

    def __call__(self, u: np.ndarray, dt: float) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        if self._x is None:
            self._x = np.stack([u, np.zeros_like(u)])
            return u.copy()
        e, c, sn = math.exp(-self._sigma * dt), math.cos(self._wd * dt), math.sin(self._wd * dt)
        k = self._sigma / self._wd
        ad = e * np.array([[c + k * sn, sn / self._wd], [-self._w2 * sn / self._wd, c - k * sn]])
        bd = np.linalg.solve(self._a, (ad - np.eye(2)) @ self._b)
        self._x = ad @ self._x + np.outer(bd, u)
        return self._x[0].copy()


DRIVE_LINK_ARMATURE = 0.01  # kg m^2: a drive joint's link's own armature (GOLEM h12_drive.LINK_ARMATURE)
# The robot's motor drivers report the velocity of these joints through a 2nd-order Butterworth low-pass at this cutoff
# (~12 ms late; the ankles and arms unfiltered): the training env's JOINT_VEL_LOWPASS_HZ / _JOINTS
# (locomanip_marl_env_cfg.py), which an export records as joint_vel_lowpass. stress_mujoco's hw condition applies it.
ROBOT_JOINT_VEL_LOWPASS = {
    "cutoff_hz": HD.load_velocity_lowpass_hz(),
    "joints": [".*_hip_(yaw|pitch|roll)_joint", ".*_knee_joint", "torso_joint"],
}


def default_reward_share(settings: dict) -> dict:
    """Each agent's reward-share lambda when none is given: 0.5, or the nearest its run trained with (a run pinned at
    0 has seen nothing else)."""
    return {agent: float(np.clip(0.5, *settings["reward_share"][agent])) for agent in ("legs", "arms")}


class MarlMujoco:
    """One H1-2 in MuJoCo driven by an export's actors (callables obs[None] -> action[None]) and its settings."""

    ELBOW_GATE, ELBOW_SETTLE = 0.005, 2  # the elbow bias (elbows_out): m of wrist error it waits for; solve steps after

    # the training's observation noise: uniform +- on the gyro (the IMU model's per-sample noise after its low-pass),
    # on gravity (its quaternion's 0.05 deg per-step noise rotation) and on the joint angles; the joint speeds' is the
    # encoders' (joint_noise.py: Gaussian, its std growing with the speed; jvel scales it, 0 off)
    NOISE = {"ang_vel": 0.03, "grav": 0.00087, "jpos": JN.JOINT_POS_NOISE, "jvel": 1.0}
    JVEL_FLOOR = np.array(JN.per_joint(ALL_NAMES, JN.JOINT_VEL_NOISE_FLOOR, JN.JOINT_VEL_NOISE_FLOOR_DEFAULT))
    JVEL_PER_SPEED = np.array(JN.per_joint(ALL_NAMES, JN.JOINT_VEL_NOISE_PER_SPEED, JN.JOINT_VEL_NOISE_PER_SPEED_DEFAULT))

    def __init__(self, actors: dict, settings: dict, physics: str = "robocasa", assets: Path = C.DEFAULT_ASSETS,
                 model: mujoco.MjModel | None = None, pinned: bool = False, arms_hold_zero: bool = False,
                 whole_drives: tuple[str, ...] = ("legs", "arms"), drive: dict | None = None,
                 obs_delay_ms: float = 0.0,
                 measured_limits: bool = True,
                 measured_dynamics: bool = True,
                 contact_model: str = "default"):
        # model: the CL_Assets MJCF compiled with changes that leave the robot's joints untouched; default: with the
        # process's colliders (colliders.robot_spec).
        # pinned: the pelvis held still where each reset leaves it, upright (LocoManip-ArmsOnly-v0's fix_root_link), by
        # a weld (with_pelvis_weld; a model passed in needs it, pinned_model).
        # actors without "legs": no legs policy, the legs held at their default pose; without "arms": the arms' residual
        # 0, their base controller alone; arms_hold_zero (a legs eval with no arms policy): every arm joint's target
        # 0 rad, no base controller. actors["whole"] (one actor for both bodies, LocoManip-WholeBody-v0): whole_drives
        # names the bodies its actions drive; a body it does not is as with no policy for it (its actions 0).
        # drive: the robot's hip-roll drive (drive.py, drive.load_params(physics); the evals' --drive on, GOLEM's sim's
        # default): each hip roll a rotor carrying the motor's PD, a gear spring to the link, the encoder on the rotor,
        # and every joint target delay_ms late; None: rigid joints, the PD on the link, the targets at once.
        # measured_limits: the joint limits GolemSysID's measured stops (assets/h1_2_joint_limits.yaml), written over
        # the MJCF's ranges too; False: the URDF's and the MJCF's own
        self.pinned, self._pin = pinned, None
        self.arms_hold_zero = arms_hold_zero
        if model is None:
            model = pinned_model(assets) if pinned else robot_spec(assets).compile()
        self.m = model
        self._pin_eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, PIN_WELD)
        if pinned and self._pin_eq < 0:
            raise ValueError("pinned needs the pelvis weld: build the model with pinned_model() or with_pelvis_weld()")
        if self._pin_eq >= 0:
            model.eq_active0[self._pin_eq] = pinned
        self.d = mujoco.MjData(self.m)
        m = self.m
        if list(settings["joint_names"]) != ALL_NAMES:
            raise ValueError("the export's joint_names are not the policies' joint order")
        self.policy_dt = float(settings["control_dt"])
        self.substeps = int(round(self.policy_dt / m.opt.timestep))
        self.clip_actions = float(settings["clip_actions"])
        # actors["whole"]: one actor for both bodies (LocoManip-WholeBody-v0), its actions the legs' then the arms'
        self.whole_drives = tuple(whole_drives) if "whole" in actors else ()
        legs_driven = "legs" in actors or "legs" in self.whole_drives
        self.leg_scale = np.asarray(settings["leg_action_scales"], float) if legs_driven else np.zeros(12)
        lowpass_hz = float(settings.get("leg_action_lowpass_hz") or 0.0)
        self.legs_lowpass_alpha = (
            1.0 - math.exp(-2.0 * math.pi * lowpass_hz * self.policy_dt) if lowpass_hz > 0.0 else 1.0
        )
        self.arm_scale = np.asarray(settings["arm_residual_scales"], float)
        # mdp.IKPostureArmAction's settings and mdp.ArmTargetsCommand's joint solve (export.yaml arm_ik)
        self.arm_ik = c = settings["arm_ik"]
        self._residual_leak = math.exp(-self.policy_dt / c["residual_integrate"]["leak_s"])
        self._integral_leak = math.exp(-self.policy_dt / c["integral"]["leak_s"])
        self._settle_steps = max(1, int(round(c["freeze"]["settle_s"] / self.policy_dt)))
        self.default = np.array(settings["default_joint_pos"], float)
        self._kin = arm_kinematics(assets, float(self.default[TORSO]))
        # the joints the arms' base controller and residual drive, in the arms' action order: torso_joint and both
        # arms ([torso, left 7, right 7]) for a run with the torso unlocked (ArmTargetsCommandCfg.use_torso), else the
        # two arms with the torso held at its default angle
        self.use_torso = bool(c["solve"].get("use_torso", False))
        # the solve's torso weight and centring gain (absent from older exports: ArmKinematics.solve's defaults)
        self._torso_solve = {"torso_weight": float(c["solve"].get("torso_weight", 0.1)),
                             "torso_center_gain": float(c["solve"].get("torso_center_gain", 0.3))}
        self.up_idx = np.arange(TORSO if self.use_torso else TORSO + 1, len(ALL_NAMES))
        self.n_up = len(self.up_idx)
        if len(c["solve"]["low"]) != self.n_up or len(self.arm_scale) != self.n_up:
            raise ValueError(f"the export's arm solve limits ({len(c['solve']['low'])}) and residual scales"
                             f" ({len(self.arm_scale)}) are not its {self.n_up} upper-body joints")
        self._solve_low = self._kin_q(c["solve"]["low"])[0]
        self._solve_high = self._kin_q(c["solve"]["high"])[0]
        cap = float(c.get("torso_solve_cap", 0.0) or 0.0)
        if cap > 0.0 and self._solve_low.numel() == 15:  # evaluation only: the solve's torso range within +-cap rad
            self._solve_low[0], self._solve_high[0] = max(float(self._solve_low[0]), -cap), min(float(self._solve_high[0]), cap)
        # m: an evaluation-only bias of the arm command's joint solution, never trained with (evals/mujoco/get_video.py
        # sets it): > 0, each solve also moves the solution in the wrists' null space until each elbow is at least
        # this far outward of its shoulder-wrist line (_elbows_out); 0: the training's solve exactly
        self.elbows_out = 0.0
        tau = float(settings["command_filter_tau"])
        self.cmd_alpha = 1.0 - math.exp(-self.policy_dt / tau) if tau > 0 else None
        self.gait_period, self.zero_cmd_eps = float(settings["gait_period"]), float(settings["zero_cmd_eps"])
        # m: the stance frame's height over the floor (ArmTargetsCommandCfg.stance_height): where arm goals sit
        self.stance_height = float(settings["arm_goal_sampler"]["stance_height"])
        # each actor's observation terms by name, in order
        self.obs_terms = {agent: list(settings[f"{agent}_obs_terms"]) for agent in ("legs", "arms", "whole")
                          if f"{agent}_obs_terms" in settings}
        # the legs' distance to where the move should end (evals/common/target_odometry.py), for a run that trained on it.
        # track_moves: whether moves keep their target through the stop, as after /skill/step; set before the first step
        self.odometry_cfg, self.track_moves, self.no_distance = settings.get("target_odometry"), False, False
        # legs that walk to targets: a target_walk.TargetWalk for one robot; its speed is then the velocity command, unfiltered.
        # Also for a policy that follows velocity commands, driven to the same targets
        self.walk = None
        self.odometry_case = None          # (seed, case) its errors follow from; None: drawn from the sim's own noise
        self.reward_share = default_reward_share(settings)  # each agent's lambda, which its actor observes
        jid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ALL_NAMES}
        self.qadr = np.array([m.jnt_qposadr[jid[n]] for n in ALL_NAMES])
        self.vadr = np.array([m.jnt_dofadr[jid[n]] for n in ALL_NAMES])
        self.leg_idx = np.arange(12)
        self.arm_idx = np.arange(13, 27)
        self.kp, self.kd = np.array(settings["kp"], float), np.array(settings["kd"], float)
        self.effort = np.array(settings["effort_limits"], float)
        self.torque_headroom = float(settings["torque_headroom"])
        # the joint limits: GolemSysID's measured stops (assets/h1_2_joint_limits.yaml), also written over the MJCF's
        # joint ranges (the robot's hard stops, as Isaac overrides the USD's); measured_limits False: the URDF's and
        # the MJCF's own
        if measured_limits:
            lim = HL.load_stops()
            for n in ALL_NAMES:
                m.jnt_range[jid[n]] = lim[n]
                m.jnt_limited[jid[n]] = 1
        else:
            lim = urdf_limits(assets / "ros_assets" / "h1_2_magpie.urdf")
        self.joint_stops = {n: tuple(lim[n]) for n in ALL_NAMES}
        margin = float(settings["target_margin"])
        self.lower = np.array([lim[n][0] for n in ALL_NAMES]) - margin
        self.upper = np.array([lim[n][1] for n in ALL_NAMES]) + margin
        # the run's own target clip (export.yaml target_limits: at least 1 deg inside GOLEM's position e-stop)
        for i, n in enumerate(ALL_NAMES):
            if n in settings["target_limits"]:
                low, high = settings["target_limits"][n]
                self.lower[i], self.upper[i] = max(self.lower[i], low), min(self.upper[i], high)
        self.act_id = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ALL_NAMES])
        if (self.act_id < 0).any():
            raise RuntimeError("MJCF lacks a motor for some joint")
        if physics == "isaac":
            # training's per-joint armatures (h1_2_dynamics.py), without damping or friction: training draws joint friction
            # since 2026-12-16, this plant has none
            armatures = HD.load_armatures() if measured_dynamics else {}
            for n in ALL_NAMES:
                a = m.jnt_dofadr[jid[n]]
                m.dof_damping[a], m.dof_armature[a], m.dof_frictionloss[a] = 0.0, armatures.get(n, 0.01), 0.0
            # real Magpie grippers are not gravity-compensated
            m.body_gravcomp[:] = float(HD.load_gripper_gravcomp())
        elif measured_dynamics:
            # 2026-12-16 measured per-joint dynamics + gravcomp=0 (overrides older CL_Assets checkouts too)
            dyn = HD.load_dynamics()
            for n in ALL_NAMES:
                a = m.jnt_dofadr[jid[n]]
                m.dof_armature[a] = dyn[n]["armature"]
                m.dof_damping[a] = dyn[n]["damping"]
                m.dof_frictionloss[a] = dyn[n]["frictionloss"]
            m.body_gravcomp[:] = float(HD.load_gripper_gravcomp())
        if contact_model == "elliptic":
            # Match lmg_sim's elliptic friction cone + impratio 20 (reduces standing foot micro-creep)
            m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
            m.opt.impratio = 20.0
        elif contact_model != "default":
            raise ValueError(f"unknown contact_model {contact_model!r}; expected 'default' or 'elliptic'")
        self.physics = physics
        self.drive = SeriesDrive(ALL_NAMES, drive) if drive else None
        if self.drive is not None:
            for i in self.drive.idx:
                m.dof_armature[self.vadr[i]] = DRIVE_LINK_ARMATURE  # the rotor's inertia is the drive's J now
                a = self.act_id[i]  # the spring's torque reaches the link unclamped (the clamp is on the rotor's PD)
                m.actuator_ctrlrange[a] = m.actuator_forcerange[a] = (-1e4, 1e4)
                m.jnt_actfrcrange[m.actuator_trnid[a, 0]] = (-1e4, 1e4)
            # the joint targets reach the motors this many physics steps late (a delay line; GOLEM's sim draws its length per reset)
            self.drive_delay = int(round(float(drive.get("delay_ms", 0.0)) / 1000 / m.opt.timestep))
        # obs_delay_ms: every joint's q and dq reading (the controllers' and the observations', not the motors' own PD)
        # this late, sampled every physics substep: the latency the robot's stack adds between a /lowstate sample and the
        # command it causes (the hip-roll drive's walking fit wants about 4-6 ms in all; evals --obs_delay_ms). 0: none.
        self.obs_delay = int(round(float(obs_delay_ms) / 1000 / m.opt.timestep))
        self._obs_line = None
        self._drive_placed, self._drive_line = False, None
        body = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        self.pelvis = body("pelvis")
        self.wrists = [body("left_wrist_yaw_link"), body("right_wrist_yaw_link")]
        self.feet = [body("left_ankle_roll_link"), body("right_ankle_roll_link")]
        # the run's IMU: the torso's, as /lowstate reports it
        imu = settings["imu"]
        if imu["source"] != "lowstate" or imu["frame"] != "imu_link":
            raise ValueError(f"the export's IMU is {imu['source']} on {imu['frame']}: only the torso IMU (/lowstate,"
                             " imu_link) is supported")
        self.imu_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "imu")
        self.s_gyro = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
        self.foot_geoms = [set(np.nonzero(m.geom_bodyid == f)[0].tolist()) for f in self.feet]
        self.arm_cols = [self.vadr[13:20], self.vadr[20:27]]
        self.up_cols = self.vadr[self.up_idx]
        self.actors = actors
        self.rest_b = np.array(settings["rest_pose"], float)
        self.rng = np.random.default_rng(0)
        self.gyro_lowpass = GyroLowpass(imu["gyro_lowpass_hz"])
        self.gravity_lead_s = C.gravity_lead_s(imu)
        self._gyro = None
        # the reported joint velocities' low-pass the run trained with (export joint_vel_lowpass; absent: none)
        self.set_dq_lowpass(settings.get("joint_vel_lowpass"))
        # the IMU's quaternion, as the policy reads it, reads this rotation when level (the trained range's centre;
        # set imu_bias_deg to move it): for imu.orientation calibrated what lmg_deploy's calibration leaves
        # (residual_deg, 0 at its centre), for raw the offset itself (quat_bias_deg)
        self.imu_bias_deg = {k: 0.5 * (lo + hi) for k, (lo, hi) in imu_bias_ranges(imu).items()}

    # -- state
    def reset(self, rng: np.random.Generator):
        """On the ground near the default pose, nearly still, from a fresh episode (start_episode). With the drive, its
        rotors are placed where the links are at the next physics step (whatever the caller sets the joints to first),
        and its delay line starts over."""
        m, d = self.m, self.d
        self.rng = rng
        self._drive_placed, self._drive_line, self._obs_line = False, None, None
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = self.default + rng.uniform(-0.05, 0.05, len(ALL_NAMES))
        d.qvel[self.vadr] = rng.uniform(-0.1, 0.1, len(ALL_NAMES))
        roll, pitch = (0.0, 0.0) if self.pinned else rng.uniform(-0.05, 0.05, 2)
        cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
        d.qpos[3:7] = qmul(np.array([cr, sr, 0, 0]), np.array([cp, 0, sp, 0]))
        d.qpos[0:3] = (0.0, 0.0, 1.0)
        mujoco.mj_forward(m, d)
        sole = min(d.xpos[f][2] for f in self.feet) + C.SOLE_Z
        d.qpos[2] += -sole + rng.uniform(0.0, 0.02)
        d.qvel[0:6] = np.r_[rng.uniform(-0.1, 0.1, 2), rng.uniform(-0.05, 0.05), rng.uniform(-0.1, 0.1, 3)]
        if self.pinned:
            d.qvel[0:6] = 0.0
            self._pin = d.qpos[0:7].copy()
            # the weld at the pin: its anchor (a world point) in the pelvis frame, and the world's rotation in it
            anchor = m.eq_data[self._pin_eq, 0:3]
            m.eq_data[self._pin_eq, 3:6] = qrot(qconj(self._pin[3:7]), anchor - self._pin[0:3])
            m.eq_data[self._pin_eq, 6:10] = qconj(self._pin[3:7])
        mujoco.mj_forward(m, d)
        # the multi-start solve's random starts (set_arm_goal without start joints)
        self._solve_generator = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
        self.start_episode()
        self.gyro_lowpass.reset()
        self._gyro = self.gyro_lowpass(self._raw_gyro(), m.opt.timestep)
        if self.dq_lowpass is not None:
            self.dq_lowpass.reset()
            self._dq_filtered = None
            self._sample_dq()

    def start_episode(self, held_target: np.ndarray | None = None):
        """The controllers' and commands' state at an episode's start, where the robot is now (the env's action and
        command resets; lmg_deploy's controller.reset at its engage): the targets at the measured angles, the arms'
        trajectory from there at rest, no residual, integral or latch, no arm goal, a zero velocity command, the gait
        clock at 0."""
        q = self.measured_q()
        self.applied = q.copy()
        self._legs_lowpass = (
            np.asarray(held_target, float)[self.leg_idx].copy() if held_target is not None else q[self.leg_idx].copy()
        )
        self.residual = np.zeros(self.n_up)  # the arms' integrated residual, action units (upper-body joints)
        self.ik_q = q[self.up_idx].copy()   # the arms' trajectory target, its own last value
        self.traj_v = np.zeros(self.n_up)   # the trajectory's velocity (rad/s)
        self.frozen, self.settled_steps = False, 0  # the residual's latch
        self.integral = np.zeros(self.n_up)  # the pose error's integral (rad)
        self.clear_arm_goal()
        self.vel_cmd = np.zeros(3)
        self.cmd_filtered = np.zeros(3)
        self.steps = 0
        self._odometry = None

    def set_reward_share(self, legs: float, arms: float):
        """Each agent's reward-share lambda, which its actor observes."""
        self.reward_share = {"legs": float(legs), "arms": float(arms)}

    # -- the arm command (mdp.ArmTargetsCommand, one robot)
    def clear_arm_goal(self):
        """No arm goal: each wrist's rest pose, its joint solution the default angles."""
        self.arm_mode = False
        self.believed = self.rest_b.copy()  # the command: (2, 7) wrist poses in the pelvis frame, x y z qw qx qy qz
        self.goal_v = self.rest_b.copy()    # the arm goal's poses in the stance frame
        self.z_offset = 0.0                 # minus the pelvis drop this goal needs (m)
        self.seed_q = self.default[self.up_idx].copy()  # the command's joint solution (upper-body joints, flat)
        self.seed_error = 0.0               # its wrist position error (m, the worse arm)

    def targets_w(self) -> np.ndarray:
        """(2, 7): the current arm targets in world (riding on the stance frame when arm_mode, else on the pelvis)."""
        p, q = self.root()
        if self.arm_mode:
            return np.stack([apply(self.stance_pos(), yaw_only(q), b) for b in self.goal_v])
        return np.stack([apply(p, q, b) for b in self.believed])

    def set_arm_goal(self, poses_b: np.ndarray, start_q: np.ndarray | None = None, drop: float = 0.0):
        """An arm goal, as mdp.ArmTargetsCommand draws one: poses_b (2, 7), a wrist pose per arm (x y z qw qx qy qz)
        in the stance frame (the pelvis's position at stance_height over the ground) — the pelvis frame as it is when
        the robot stands. drop: the pelvis drop (m) the goal needs, recorded as z_offset = -drop. Its joint solution:
        draw_iters damped-least-squares iterations from start_q (the goal pool's solution of its rows: (15,)
        [torso, left 7, right 7] with the torso unlocked, else (2, 7)), or
        without start_q from the best of the multi-start solve (ArmKinematics.solve_from_starts: a pose that is not a
        pool row); with the torso unlocked and the export's solve.draw_from_last, also from the last solution and the
        default angles, keeping the best (ArmKinematics.solve_best, as ArmTargetsCommand; not with elbows_out, whose
        branch choice it would undo); then one step's update. The actors' observations change with the command: take them again
        (observations) before the next step."""
        c = self.arm_ik["solve"]
        poses_b = np.asarray(poses_b, float).reshape(2, 7)
        p, q = self.root()
        self.arm_mode = True
        self.z_offset = -float(drop)
        self.goal_v = np.stack([np.r_[b[:3], b[3:] / np.linalg.norm(b[3:])] for b in poses_b])
        targets = np.stack([apply(self.stance_pos(), yaw_only(q), b) for b in self.goal_v])
        self.believed = np.stack([relative(p, q, g) for g in targets])
        if start_q is None:
            start, _ = self._kin.solve_from_starts(
                torch.tensor(self.believed)[None], self._kin_q(self.default[self.up_idx])[0], self._solve_low,
                self._solve_high, self._solve_generator, random_starts=c["random_starts"], damping=c["damping"],
                rot_weight=c["rot_weight"])
            start_q = start[0].numpy()
        if self.elbows_out > 0.0:  # the evaluation-only bias: the goal's IK branch with the elbows out, chosen for
            # the goal as reached, the pelvis upright and lowered by its drop (the pool's reach test)
            at_drop = self.goal_v.copy()
            at_drop[:, 2] += float(drop)
            start_q = self._elbows_out_start(start_q, at_drop)
        start_q = np.asarray(start_q, float).reshape(-1)
        if self.use_torso and c.get("draw_from_last", False) and self.elbows_out <= 0.0:
            starts = torch.tensor(np.stack([start_q, np.asarray(self.seed_q, float).reshape(-1),
                                            np.asarray(self.default[self.up_idx], float).reshape(-1)]))[:, None]
            gate = float(self.arm_ik.get("draw_torso_gate_rad", 0.0) or 0.0)
            if gate > 0.0:
                self.seed_q = self._gated_draw(starts, gate, float(self.arm_ik.get("draw_torso_gate_m", 0.0) or 0.0))
            else:
                q, _ = self._kin.solve_best(torch.tensor(self.believed)[None], starts, self._solve_low,
                                            self._solve_high, iters=c["draw_iters"], damping=c["damping"],
                                            rot_weight=c["rot_weight"])
                self.seed_q = q[0].numpy().reshape(-1)
        else:
            self.seed_q = self._solve(start_q, c["draw_iters"])
        self._update_arm_command()

    def _gated_draw(self, starts: torch.Tensor, gate: float, improve: float) -> np.ndarray:
        """Evaluation only (arm_ik draw_torso_gate_rad / draw_torso_gate_m): solve_best's draw with a torso-change gate.
        Each start's solution (draw_iters) and solve_best's cost (both wrists' position error plus rot_weight x their
        rotation error, m, plus 1e-3 |torso|); the best whose torso stays within gate rad of the last solution's,
        unless one farther out costs more than improve m less (then that one); none within: the best."""
        c = self.arm_ik["solve"]
        s = starts.shape[0]
        goals = torch.tensor(self.believed)[None].repeat(s, 1, 1)
        q = self._kin.solve(goals, starts.reshape(s, 15), self._solve_low, self._solve_high, iters=c["draw_iters"],
                            damping=c["damping"], rot_weight=c["rot_weight"], **self._torso_solve)
        p, R = self._kin._arm_links(q)
        pos = (p[:, :, 6] - goals[..., :3]).norm(dim=-1)
        rot = AK.rotation_error(AK.matrix_from_quat(goals[..., 3:]), R[:, :, 6]).norm(dim=-1)
        cost = ((pos + c["rot_weight"] * rot).sum(dim=1) + 1.0e-3 * q[:, 0].abs()).numpy()
        q = q.numpy()
        near = np.abs(q[:, 0] - float(np.asarray(self.seed_q).reshape(-1)[0])) <= gate
        best = int(np.argmin(cost))
        if near.any():
            best_near = int(np.flatnonzero(near)[np.argmin(cost[near])])
            if not (cost[best] < cost[best_near] - improve):
                best = best_near
        self.draw_choice = best  # 0: the pool row, 1: the last solution, 2: the default angles
        return q[best].reshape(-1)

    def still(self) -> bool:
        """The velocity command the policies see is under the stand/walk gate."""
        return bool(np.linalg.norm(self.observed_cmd()) < self.zero_cmd_eps)

    def _kin_q(self, q) -> torch.Tensor:
        """Upper-body joint angles (flat, the arms' action order) as ArmKinematics takes them: (1, 15) with the torso
        unlocked, else (1, 2, 7)."""
        q = torch.as_tensor(np.asarray(q, float), dtype=torch.float64)
        return q.view(1, 15) if self.use_torso else q.view(1, 2, 7)

    def _solve(self, start_q: np.ndarray, iters: int) -> np.ndarray:
        """(n_up,): iters damped-least-squares iterations from start_q (flat) toward the command, inside the solve's
        limits (ArmTargetsCommand._solve: the coupled 15-DoF solve with the torso unlocked)."""
        c = self.arm_ik["solve"]
        def solve(q, n):
            return self._kin.solve(torch.tensor(self.believed)[None], self._kin_q(q), self._solve_low, self._solve_high,
                                   iters=n, damping=c["damping"], rot_weight=c["rot_weight"],
                                   **self._torso_solve)[0].numpy().reshape(-1)
        if self.elbows_out <= 0.0:
            return solve(start_q, iters)
        # with the elbow bias: each iteration a solve step, then an elbow step once both wrists are within
        # ELBOW_GATE of the command (the wrists first), then ELBOW_SETTLE solve steps on top
        q = np.asarray(start_q, float)
        for _ in range(iters):
            q = solve(q, 1)
            p, _ = self._kin._arm_links(self._kin_q(q))
            if np.linalg.norm(p[0, :, 6].numpy() - self.believed[:, :3], axis=1).max() < self.ELBOW_GATE:
                q = self._elbows_out(q, 1)
        return solve(q, self.ELBOW_SETTLE)

    ELBOW_STARTS, ELBOW_ITERS = 32, 60  # the elbow bias's branch choice: random starts, solve iterations

    def _elbows_out_start(self, start_q, goal_b: np.ndarray) -> np.ndarray:
        """The elbow bias's choice of IK branch for wrist poses goal_b (2, 7, pelvis frame): the solve (ELBOW_ITERS iterations) from start_q, the
        default angles and ELBOW_STARTS random configurations in the solve's limits; among the solutions within 5 mm
        and 5 deg of both wrists' goals with no self-collision, the one whose worse elbow is farthest out (a branch
        the null-space push of _elbows_out cannot reach from a tucked-in one); none: the least pose error. Records
        the choice's wrist position error (branch_error, m, the worse arm) and elbow offsets (branch_elbows)."""
        c = self.arm_ik["solve"]
        low, high = self._solve_low.numpy().reshape(-1), self._solve_high.numpy().reshape(-1)
        starts = [self.default[self.up_idx]] + ([np.asarray(start_q, float).reshape(-1)] if start_q is not None else [])
        u = torch.rand(self.ELBOW_STARTS, self.n_up, generator=self._solve_generator, dtype=torch.float64).numpy()
        Q = np.vstack(starts + [low + (high - low) * u])
        n = len(Q)
        Qt = torch.as_tensor(Q, dtype=torch.float64)
        Qt = Qt if self.use_torso else Qt.view(n, 2, 7)
        goal = torch.as_tensor(np.asarray(goal_b, float))[None].expand(n, 2, 7)
        q = self._kin.solve(goal, Qt, self._solve_low, self._solve_high, iters=self.ELBOW_ITERS, damping=c["damping"],
                            rot_weight=c["rot_weight"], **self._torso_solve)
        p, R = self._kin._arm_links(q)
        pos = (p[:, :, 6] - goal[..., :3]).norm(dim=-1).numpy()
        rot = AK.rotation_error(AK.matrix_from_quat(goal[..., 3:]), R[:, :, 6]).norm(dim=-1).numpy()
        ok = (pos < 0.005).all(1) & (rot < math.radians(5.0)).all(1) & ~self._kin.collides(q).numpy()
        q = q.numpy().reshape(n, -1)
        out = self._elbow_offsets_batch(torch.as_tensor(q) if self.use_torso else torch.as_tensor(q).view(n, 2, 7))
        pick = (np.flatnonzero(ok)[out[ok].min(1).argmax()] if ok.any()
                else int((pos + c["rot_weight"] * rot).sum(1).argmin()))
        self.branch_error, self.branch_elbows = float(pos[pick].max()), out[pick]
        return q[pick]

    def elbow_offsets(self, q: np.ndarray) -> np.ndarray:
        """(2,): each elbow's outward distance (m, +y for the left arm, -y for the right) from its shoulder-wrist line
        at the upper-body angles q (flat), pelvis frame; negative: tucked in across the line."""
        return self._elbow_offsets_batch(self._kin_q(q))[0]

    def _elbow_offsets_batch(self, q: torch.Tensor) -> np.ndarray:
        p, _ = self._kin._arm_links(q)
        sh, el, wr = p[:, :, 0].numpy(), p[:, :, 3].numpy(), p[:, :, 6].numpy()
        t = np.clip(((el - sh) * (wr - sh)).sum(-1) / np.maximum(((wr - sh) ** 2).sum(-1), 1e-12), 0.0, 1.0)[..., None]
        return (el - (sh + t * (wr - sh)))[..., 1] * np.array([1.0, -1.0])

    def _elbows_out(self, q: np.ndarray, iters: int, eps: float = 1e-6, max_step: float = 0.05) -> np.ndarray:
        """iters Gauss-Newton steps on each elbow's shortfall from self.elbows_out (elbow_offsets), projected into the
        null space of both wrists' pose (the solve's weighted 12-row Jacobian, damped): the wrists stay where the
        solve put them (to first order; _solve interleaves a solve step after each), the elbows swing outward. Finite
        differences on the URDF's kinematics, inside the solve's limits."""
        c = self.arm_ik["solve"]
        w = np.tile(np.r_[np.ones(3), np.full(3, c["rot_weight"])], 2)
        low, high = self._solve_low.numpy().reshape(-1), self._solve_high.numpy().reshape(-1)
        n = len(q)
        for _ in range(iters):
            batch = q[None] + eps * np.vstack([np.zeros(n), np.eye(n)])
            qt = torch.as_tensor(batch, dtype=torch.float64)
            qt = qt if self.use_torso else qt.view(n + 1, 2, 7)
            short = self.elbows_out - self._elbow_offsets_batch(qt)  # (n + 1, 2)
            r = np.maximum(short[0], 0.0)
            if not r.any():
                break
            Jr = ((short[1:] - short[0]) / eps).T * (r > 0)[:, None]  # (2, n): d shortfall / dq, met elbows' rows 0
            p, R = self._kin._arm_links(qt)
            pos = p[:, :, 6].numpy()
            rot = AK.rotation_error(R[1:, :, 6], R[:1, :, 6].expand(n, 2, 3, 3)).numpy()  # (n, 2, 3)
            Jw = np.concatenate([np.concatenate([(pos[1:, a] - pos[0, a]) / eps, rot[:, a] / eps], axis=1)
                                 for a in range(2)], axis=1).T * w[:, None]  # (12, n)
            N = np.eye(n) - Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-4 * np.eye(12), Jw)
            Jn = Jr @ N
            dq = -Jn.T @ np.linalg.solve(Jn @ Jn.T + 1e-4 * np.eye(2), r)
            q = np.clip(q + np.clip(dq, -max_step, max_step), low, high)
        return q

    def _wrist_error(self, q) -> float:
        """The joint solution q's wrist position error against the command (m, the worse arm)."""
        wrists, _ = self._kin._arm_links(self._kin_q(q))
        return float(np.linalg.norm(wrists[0, :, 6].numpy() - self.believed[:, :3], axis=1).max())

    def _update_arm_command(self):
        """One policy step of the arm command (ArmTargetsCommand._update_command): re-express the stance-frame goal
        into the current pelvis frame, then step its joint solution step_iters iterations toward it.
        Evaluation-only guards against the posture flip-flopping (arm_ik, both off by default):
          posture_hold_m      hysteresis: the step's new solution only if it improves the wrist error, under the
                              current command, by more than this over the last one; else the last one is kept
          posture_torso_rate  a slew limit (rad/s) on the solution's torso between steps"""
        p, q = self.root()
        self.seed_error = 0.0
        if not self.arm_mode:
            return
        targets = np.stack([apply(self.stance_pos(), yaw_only(q), b) for b in self.goal_v])
        self.believed = np.stack([relative(p, q, g) for g in targets])
        last = np.asarray(self.seed_q, float).copy()
        new = self._solve(last, self.arm_ik["solve"]["step_iters"])
        hold = float(self.arm_ik.get("posture_hold_m", 0.0) or 0.0)
        if hold > 0.0 and self._wrist_error(new) > self._wrist_error(last) - hold:
            new = last
        rate = float(self.arm_ik.get("posture_torso_rate", 0.0) or 0.0)
        if rate > 0.0 and self.use_torso:
            step = rate * self.policy_dt
            new[0] = last[0] + float(np.clip(new[0] - last[0], -step, step))
        self.seed_q = new
        self.seed_error = self._wrist_error(self.seed_q)

    # -- kinematics in the pelvis frame, sensors
    def root(self):
        return self.d.qpos[0:3].copy(), self.d.qpos[3:7].copy()

    def stance_pos(self) -> np.ndarray:
        """The stance frame's origin: the pelvis's position at stance_height over the floor (z = 0)."""
        p, _ = self.root()
        return np.r_[p[:2], self.stance_height]

    def wrist_poses_b(self) -> np.ndarray:
        p, q = self.root()
        return np.stack([relative(p, q, np.r_[self.d.xpos[w], self.d.xquat[w]]) for w in self.wrists])

    def _raw_gyro(self) -> np.ndarray:
        return self.d.sensordata[self.s_gyro:self.s_gyro + 3].copy()

    def imu(self):
        """(the low-passed gyro, gravity's direction in the reported IMU frame)."""
        R = self.d.site_xmat[self.imu_site].reshape(3, 3)
        b = {k: math.radians(v) for k, v in self.imu_bias_deg.items()}
        if any(b.values()):  # the reported orientation: the true one times the bias rotation (body frame, x-y-z)
            cr, sr, cp, sp, cy, sy = (f(b[k]) for k in ("roll", "pitch", "yaw") for f in (math.cos, math.sin))
            rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            R = R @ (rz @ ry @ rx)
        g = R.T @ np.array([0.0, 0.0, -1.0])
        return self._gyro.copy(), C.lead_gravity(g, self._raw_gyro(), self.gravity_lead_s) if self.gravity_lead_s else g

    def reported_q(self) -> np.ndarray:
        """The joint angles the encoders read: the links', the rotors' on the drive's joints."""
        q = self.d.qpos[self.qadr].copy()
        if self._drive_placed:
            q[self.drive.idx] = self.drive.th
        return q

    def reported_qd(self) -> np.ndarray:
        """The joint velocities before the drivers' low-pass: the links', the rotors' on the drive's joints."""
        qd = self.d.qvel[self.vadr].copy()
        if self._drive_placed:
            qd[self.drive.idx] = self.drive.thd
        return qd

    def measured_q_now(self) -> np.ndarray:
        """The joint angles the encoders give the stack now (a subclass adds encoder offsets)."""
        return self.reported_q()

    def measured_q(self) -> np.ndarray:
        """The joint angles the policy and the torque bound see: measured_q_now, obs_delay_ms late."""
        return self._reading()[0] if self.obs_delay else self.measured_q_now()

    def _reading(self):
        """The joint reading (q, dq) obs_delay physics steps old; the line starts full of the current one."""
        if self._obs_line is None:
            now = (self.measured_q_now(), self.measured_dq_now())
            self._obs_line = collections.deque([now] * (self.obs_delay + 1), maxlen=self.obs_delay + 1)
        return tuple(x.copy() for x in self._obs_line[0])

    def _sample_reading(self):
        """One physics substep's joint reading into the obs_delay line (after _sample_dq)."""
        if self.obs_delay:
            if self._obs_line is None:
                self._reading()
            else:
                self._obs_line.append((self.measured_q_now(), self.measured_dq_now()))

    def set_dq_lowpass(self, spec: dict | None):
        """Low-pass the reported velocity of spec["joints"] (name patterns) at spec["cutoff_hz"] (GyroLowpass, sampled
        every physics substep, as /lowstate's motor drivers do); None: report them unfiltered."""
        self.dq_lowpass, self.dq_lowpass_idx, self._dq_filtered = None, [], None
        if spec and float(spec.get("cutoff_hz") or 0.0) > 0.0:
            pats = spec.get("joints") or ROBOT_JOINT_VEL_LOWPASS["joints"]
            self.dq_lowpass_idx = [i for i, n in enumerate(ALL_NAMES) if any(re.fullmatch(p, n) for p in pats)]
            self.dq_lowpass = GyroLowpass(float(spec["cutoff_hz"]))

    def _sample_dq(self):
        """One physics substep's sample into the velocity low-pass."""
        if self.dq_lowpass is not None:
            self._dq_filtered = self.dq_lowpass(self.reported_qd()[self.dq_lowpass_idx], self.m.opt.timestep)

    def measured_dq(self) -> np.ndarray:
        """The joint velocities the policy sees: measured_dq_now, obs_delay_ms late."""
        return self._reading()[1] if self.obs_delay else self.measured_dq_now()

    def measured_dq_now(self) -> np.ndarray:
        """The joint velocities the drivers report now: the low-passed ones at the filter's output."""
        qd = self.reported_qd()
        if self.dq_lowpass is not None:
            if self._dq_filtered is None:
                self._sample_dq()
            qd[self.dq_lowpass_idx] = self._dq_filtered
        return qd

    def pd_gains(self):
        """The motors' kp, kd, torque limit and encoder offset (a subclass scales them)."""
        return self.kp, self.kd, self.effort, np.zeros(len(ALL_NAMES))

    def motor_q(self) -> np.ndarray:
        """The joint angles the motors' own PD acts on (a subclass adds encoder offsets)."""
        return self.reported_q()

    def pd_torque(self, target):
        """The motors' PD torque on what their encoders read (the rotors on the drive's joints)."""
        kp, kd, effort, _ = self.pd_gains()
        return np.clip(kp * (target - self.motor_q()) - kd * self.reported_qd(), -effort, effort)

    def actuate(self, target) -> np.ndarray:
        """One physics step's joint torques: the PD's; on the drive's joints its springs' (advancing its rotors, placed
        where the links are at the first step after a reset)."""
        if self.drive is not None and not self._drive_placed:
            self.drive.reset(self.d.qpos[self.qadr], self.d.qvel[self.vadr])
            self._drive_placed = True
        tau = self.pd_torque(target)
        if self.drive is not None:
            kp, kd, effort, enc = self.pd_gains()
            tau[self.drive.idx] = self.drive.step(target, self.d.qpos[self.qadr], self.d.qvel[self.vadr], kp, kd, effort,
                                                  enc, self.m.opt.timestep)
        return tau

    def delayed_target(self) -> np.ndarray:
        """The joint targets the motors act on this physics step: the drive's delay_ms late, else the current ones."""
        if self.drive is None or not self.drive_delay:
            return self.applied
        if self._drive_line is None:
            self._drive_line = collections.deque([self.applied.copy()] * (self.drive_delay + 1),
                                                 maxlen=self.drive_delay + 1)
        self._drive_line.append(self.applied.copy())
        return self._drive_line[0]

    def _bounded(self, target: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """The joints' targets inside the position bounds, then inside the torque bound: the nominal gains on the measured
        angles and the links' true velocity (lmg_deploy's and Isaac's: on the reported velocity)."""
        target = np.clip(target, self.lower[idx], self.upper[idx])
        q, qd = self.measured_q()[idx], self.d.qvel[self.vadr][idx]
        h = self.torque_headroom * self.effort[idx]
        return np.clip(target, q + (self.kd[idx] * qd - h) / self.kp[idx], q + (self.kd[idx] * qd + h) / self.kp[idx])

    # -- actions
    def process_actions(self, a_legs: np.ndarray, a_arms: np.ndarray):
        clip = self.clip_actions
        a_legs, a_arms = np.clip(a_legs, -clip, clip), np.clip(a_arms, -clip, clip)
        leg_target = self.default[self.leg_idx] + self.leg_scale * a_legs
        if self.leg_scale.any() and self.legs_lowpass_alpha < 1.0:
            self._legs_lowpass = self._legs_lowpass + self.legs_lowpass_alpha * (leg_target - self._legs_lowpass)
            leg_target = self._legs_lowpass.copy()
        self.applied[self.leg_idx] = self._bounded(leg_target, self.leg_idx)
        if not self.use_torso:
            self.applied[TORSO] = self.default[TORSO]  # held at its default angle by its own actuator
        idx = self.up_idx
        if self.arms_hold_zero:
            self.applied[idx] = self._bounded(np.zeros(self.n_up), idx)
            return
        # mdp.IKPostureArmAction.process_actions
        c = self.arm_ik
        if not self.frozen:
            r = c["residual_integrate"]
            self.residual = np.clip(self._residual_leak * self.residual + r["gain"] * a_arms, -r["clamp"], r["clamp"])
        posture = np.clip(self.seed_q, self.lower[idx] + c["limit_margin"], self.upper[idx] - c["limit_margin"])
        self.ik_q = np.clip(self._synchronized_step(posture), self.lower[idx], self.upper[idx])
        # arrived: the trajectory at the posture, and the posture's wrists at the command (a goal within reach)
        arrived = bool(np.abs(self.ik_q - posture).max() < c["arrived_tol"] and self.seed_error < c["arrived_reach_tol"])
        R_pelvis = np.zeros(9)
        mujoco.mju_quat2Mat(R_pelvis, self.root()[1])
        R_pelvis = R_pelvis.reshape(3, 3)
        if c["integral"]["gain"] > 0.0:
            self._update_integral(arrived, R_pelvis)
        self.applied[idx] = self._bounded(
            self.ik_q + self._gravity_offset(R_pelvis) + self.integral + self.arm_scale * self.residual, idx)
        self._update_freeze(arrived)

    def _update_integral(self, arrived: bool, R_pelvis: np.ndarray):
        """mdp.IKPostureArmAction._update_integral: leak the pose-error integral; where the trajectory has arrived,
        add gain x the weighted DLS step on the measured wrists' error (with the torso unlocked one coupled step over
        both wrists' 12 rows and the 15 joints, torso_joint's column weighted by torso_integral_weight; else each
        arm's own); clamp."""
        c = self.arm_ik["integral"]
        self.integral *= self._integral_leak
        if arrived and self.use_torso:
            m, d = self.m, self.d
            cur = self.wrist_poses_b()
            weight = np.tile(np.r_[np.ones(3), np.full(3, c["rot_weight"])], 2)
            rows = []
            for arm in range(2):
                jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jacBodyCom(m, d, jacp, jacr, self.wrists[arm])
                rows += [R_pelvis.T @ jacp[:, self.up_cols], R_pelvis.T @ jacr[:, self.up_cols]]
            Jw = np.vstack(rows) * weight[:, None]
            Jq = Jw.copy()
            Jq[:, 0] *= c.get("torso_weight", 0.1)
            err = np.concatenate([pose_error(self.believed[arm], cur[arm]) for arm in range(2)]) * weight
            step = Jq.T @ np.linalg.solve(Jq @ Jw.T + c["damping"] ** 2 * np.eye(12), err)
            self.integral += c["gain"] * step
        elif arrived:
            m, d = self.m, self.d
            cur = self.wrist_poses_b()
            weight = np.r_[np.ones(3), np.full(3, c["rot_weight"])]
            jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            for arm in range(2):
                # PhysX's articulation Jacobian is taken at the link's centre of mass (the pose error at the link
                # origin): mj_jacBodyCom reproduces it
                mujoco.mj_jacBodyCom(m, d, jacp, jacr, self.wrists[arm])
                J = np.vstack([R_pelvis.T @ jacp[:, self.arm_cols[arm]], R_pelvis.T @ jacr[:, self.arm_cols[arm]]])
                Jw = J * weight[:, None]
                err = pose_error(self.believed[arm], cur[arm]) * weight
                step = Jw.T @ np.linalg.solve(Jw @ Jw.T + c["damping"] ** 2 * np.eye(6), err)
                self.integral[7 * arm:7 * arm + 7] += c["gain"] * step
        self.integral = np.clip(self.integral, -c["clamp"], c["clamp"])

    def _update_freeze(self, arrived: bool):
        """mdp.IKPostureArmAction._update_freeze: latch the residual once the trajectory has arrived and both wrists
        have been inside the tolerances of the command for settle_s; release at the next goal or the goal's end."""
        f = self.arm_ik["freeze"]
        self.frozen = self.frozen and arrived and self.arm_mode
        errors = [pose_error(b, w) for b, w in zip(self.believed, self.wrist_poses_b())]
        on_goal = self.arm_mode and all(np.linalg.norm(e[:3]) < f["pos_tol"] and np.linalg.norm(e[3:]) < f["rot_tol"]
                                        for e in errors)
        self.settled_steps = self.settled_steps + 1 if (arrived and on_goal and not self.frozen) else 0
        self.frozen = self.frozen or self.settled_steps >= self._settle_steps

    def _synchronized_step(self, posture: np.ndarray) -> np.ndarray:
        """mdp.IKPostureArmAction._synchronized_step: all joints of a group along the straight line to the posture,
        the fastest at trajectory_max_vel, slowed to stop there, the velocity changed by at most trajectory_max_acc;
        one group of all 15 upper-body joints with the torso unlocked, else one per arm."""
        c, dt = self.arm_ik, self.policy_dt
        vmax, amax = c["trajectory_max_vel"], c["trajectory_max_acc"]
        ik = self.ik_q.copy()
        groups = [slice(0, self.n_up)] if self.use_torso else [slice(0, 7), slice(7, 14)]
        for sl in groups:
            delta = posture[sl] - self.ik_q[sl]
            dist = max(np.abs(delta).max(), 1e-9)
            cap = min(vmax, math.sqrt(2.0 * amax * dist))
            v_want = delta / dt * min(1.0, cap * dt / dist)
            dv = v_want - self.traj_v[sl]
            v = self.traj_v[sl] + dv * min(1.0, amax * dt / max(np.abs(dv).max(), 1e-12))
            self.traj_v[sl] = v
            ik[sl] = self.ik_q[sl] + v * dt
        return ik

    def _gravity_offset(self, R_pelvis: np.ndarray) -> np.ndarray:
        """mdp.IKPostureArmAction._gravity_offset: (n_up,) minus each upper-body joint's gravity torque at the
        trajectory's target (ArmKinematics.gravity_torques, gravity in the pelvis frame; torso_joint's carries the
        torso and both arms) over its kp."""
        gravity_b = torch.tensor(R_pelvis.T @ self.m.opt.gravity, dtype=torch.float64)[None]
        tau = self._kin.gravity_torques(self._kin_q(self.ik_q), gravity_b)
        return -tau.numpy().reshape(-1) / self.kp[self.up_idx]

    def physics_step(self):
        target = self.applied
        for _ in range(self.substeps):
            target = self.delayed_target()
            self.d.ctrl[self.act_id] = self.actuate(target)
            mujoco.mj_step(self.m, self.d)  # pinned: the weld holds the pelvis (setting its qpos back too twisted the torso)
            self._gyro = self.gyro_lowpass(self._raw_gyro(), self.m.opt.timestep)
            self._sample_dq()
            self._sample_reading()
        self.last_tau = self.pd_torque(target)

    # -- the velocity command and the gait clock
    def observed_cmd(self) -> np.ndarray:
        if self.walk is not None:
            return self.walk.command[0].copy()
        return self.cmd_filtered.copy() if self.cmd_alpha is not None else np.asarray(self.vel_cmd, float)

    def _filter_command(self):
        if self.cmd_alpha is not None:
            self.cmd_filtered += self.cmd_alpha * (np.asarray(self.vel_cmd, float) - self.cmd_filtered)

    def gait(self) -> tuple[np.ndarray, np.ndarray]:
        """Each leg's phase sin and cos, both legs at phase 0 under a command below zero_cmd_eps."""
        if self.still():
            phase = np.zeros(2)
        else:
            p = (self.steps * self.policy_dt % self.gait_period) / self.gait_period
            phase = np.array([p, (p + 0.5) % 1.0])
        return np.sin(2 * math.pi * phase), np.cos(2 * math.pi * phase)

    # -- observations
    def noisy_dq(self, scale: float) -> np.ndarray:
        """The measured joint speeds with the encoders' noise (joint_noise.py) times scale."""
        dq = self.measured_dq()
        std = JN.joint_vel_noise_std(dq, self.JVEL_FLOOR, self.JVEL_PER_SPEED) * scale
        return dq + std * self.rng.standard_normal(np.shape(dq))

    def observations(self) -> dict[str, np.ndarray]:
        gyro, grav = self.imu()
        n, r = self.NOISE, self.rng
        u = lambda x, s: x + r.uniform(-s, s, np.shape(x))  # noqa: E731
        sin, cos = self.gait()
        cur = self.wrist_poses_b()
        # each observation term by its env cfg name
        terms = {"base_ang_vel": u(gyro, n["ang_vel"]), "projected_gravity": u(grav, n["grav"]),
                 "velocity_commands": self.observed_cmd(),
                 "ee_targets": np.concatenate([xyzw(b) for b in self.believed]),
                 "joint_pos": u(self.measured_q() - self.default, n["jpos"]), "joint_vel": self.noisy_dq(n["jvel"]),
                 "gait_phase": sin, "gait_phase_cos": cos}
        if "target" in self.obs_terms.get("legs", ()):
            if self.walk is None:
                raise RuntimeError("these legs walk to targets: set sim.walk (evals/common/target_walk.py) before the first observation")
            terms["target"] = self.walk.seen()[0]
        if self.odometry_cfg:
            terms["target_odometry"] = np.zeros(3) if self._odometry is None else self._odometry.out[0]
        # a leg scale of 0 holds the default pose (LocoManip-ArmsOnly-v0's legs): its action reads 0, as in the env
        held = self.leg_scale == 0.0
        legs_action = (self.applied[self.leg_idx] - self.default[self.leg_idx]) / np.where(held, 1.0, self.leg_scale)
        wrists = {"wrist_poses": np.concatenate([xyzw(c) for c in cur]),
                  "wrist_errors": np.concatenate([pose_error(b, c) for b, c in zip(self.believed, cur)])}
        own = {"legs": {"actions": np.where(held, 0.0, legs_action)},
               "arms": {"actions": self.residual, **wrists},
               "whole": {"legs_actions": np.where(held, 0.0, legs_action), "arms_actions": self.residual, **wrists}}
        share = lambda agent: [self.reward_share.get(agent, 0.0)]  # noqa: E731
        return {agent: np.concatenate([{**terms, **own[agent], "reward_share": share(agent)}[k]
                                       for k in self.obs_terms[agent]]) for agent in self.obs_terms}

    def step(self, obs: dict):
        """One policy step from obs: act, simulate, then the commands and the next observations."""
        def act(agent, size):
            if agent not in self.actors:
                return np.zeros(size)
            x = torch.as_tensor(obs[agent], dtype=torch.float32)[None]
            return self.actors[agent](x)[0].numpy().astype(float)

        with torch.no_grad():
            if "whole" in self.actors:
                a = act("whole", 12 + self.n_up)
                a_l, a_a = (a[:12] if "legs" in self.whole_drives else np.zeros(12),
                            a[12:] if "arms" in self.whole_drives else np.zeros(self.n_up))
            else:
                a_l, a_a = act("legs", 12), act("arms", self.n_up)
        self.process_actions(a_l, a_a)
        self.physics_step()
        self.steps += 1                    # the env's episode_length_buf counts the step before its observations
        if self.walk is not None:
            p, q = self.root()
            self.walk.step([[p[0], p[1], math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))]])
        self._filter_command()
        if self.odometry_cfg:
            if self._odometry is None:
                seed, case = self.odometry_case or (int(self.rng.integers(2**31)), 0)
                self._odometry = TargetOdometry(self.odometry_cfg, [case], self.policy_dt, seed, self.track_moves, self.no_distance)
            p, q = self.root()
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            # driven to a target: 0 on the way, and while the gait clock stands the way back to where it stopped
            asked = self.vel_cmd if self.walk is None else self.walk.command[0] * self.walk.walking[0]
            self._odometry.step([[p[0], p[1], yaw]], [self.observed_cmd()], [np.asarray(asked, float)])
        self._update_arm_command()
        return self.observations()

    def foot_forces(self) -> np.ndarray:
        m, d = self.m, self.d
        f = np.zeros(2)
        c6 = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            for k in range(2):
                if con.geom1 in self.foot_geoms[k] or con.geom2 in self.foot_geoms[k]:
                    mujoco.mj_contactForce(m, d, i, c6)
                    f[k] += abs(c6[0])
        return f

    def fell(self) -> bool:
        p, q = self.root()
        zb = qrot(q, np.array([0.0, 0.0, 1.0]))
        return math.acos(max(-1.0, min(1.0, zb[2]))) > 1.0
