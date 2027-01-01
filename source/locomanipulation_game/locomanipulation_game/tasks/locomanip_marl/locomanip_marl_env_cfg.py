"""The paper's task, LocoManip-Marl-Paper-v0: two agents on one free-standing H1-2, trained with MAPPO (skrl).

The lower-body agent drives the 12 leg joints to follow a velocity command (vx, vy, yaw rate) and keep the robot
upright; the upper-body agent drives the 15 upper-body joints (torso_joint + both 7-DoF arms) to track a wrist pose per
arm. The velocity command uses the paper's modal distribution (4-8 s), and the arm goals use the paper's rejection-
sampling pool on the stance frame over the expanded pose and orientation workspace (its joint solutions within 0.03
rad of the limits and the per-joint bounds that keep GOLEM's prep and staging postures reachable), with a share of
resamples moving one or both arms' goals by a short segment (<= 10 cm, 0.35 rad), the other arm keeping its goal, as
GOLEM's skills send them. The policies see the goals in the pelvis frame only; the stance frame is the bookkeeping
that keeps a goal on the same point. Each agent has its own command, on
its own timer (mdp/commands.py), its own observations and its own reward; the two share the robot, a fall, and a share
of each other's task reward:

    r_i = max(own terms, 0) + lambda_i max(the other's task terms, 0) + fall and e-stop costs

with lambda_legs and lambda_arms drawn per episode and observed (mdp.RewardShareCommand), and a two-head critic per
agent (recurrent.RewardShareMAPPO). The legs see the wrist goals, their only direct cue to a goal's height; their
reward holds the stance (pelvis height, level, legs mirrored) only while standing for a goal that needs no crouch, so
they may crouch for a goal. The arms' reward pays settling inside GOLEM's goal tolerance soon and still, and charges the
residual near the goal (the base controller alone is the more accurate there).

Training starts with the arms following their goals on the base controller alone (no residual, the goal curriculum's
first level, the arms' actor not updated: warm_start_frozen_policies) until the legs follow their commands
(LocoManipMarlEnv._sport_gate, warm_start_*); then the arms' actor trains, its residual, the legs' share of the arms'
reward and the legs' action_accel penalty ramp in, and the goal curriculum starts (mdp.ArmTargetsCommand).

The robot side copies Unitree's sport mode where it can (assets/h1_2.py): its PD gains with matched action scales, its
stance, its 0.5 s command low-pass and 0.70 s stride. The policy runs at 100 Hz over 500 Hz physics with an explicit
PD and 0-20 ms of action delay. Joint targets are clipped inside GOLEM's position e-stop range and bounded by PD
torque; GOLEM's e-stops are checked and charged (golem_safety.py). Domain randomization: friction, torso mass and arm
link masses (per env), the hip rolls' series-elastic drive (hip_roll_drive.py: spring and damper per env, 20% rigid),
motor gains and strength, the torso IMU's bias, lag and noise (lowstate_imu.py), the joint encoders' offsets and
noise (joint_noise.py), all per reset; a third of the resets from the robot's pre-pose, standing or hung from a
gantry (mdp/prepose.py). Flat ground, no pushes. Episodes have drawn lengths (uniform, 90-300 s).

LocoManip-LegsOnly-v0 (legs_only_env_cfg.py) and LocoManip-ArmsOnly-v0 (arms_only_env_cfg.py) are this task with one
agent's side switched off.
"""

import math
import os

from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from locomanipulation_game.lab import motors
from locomanipulation_game.assets.h1_2 import (
    ALL_JOINTS_NAMES,
    ANKLE_JOINT_NAMES,
    ARM_JOINT_NAMES,
    ARM_LINK_NAMES,
    ARMS_RESIDUAL_SCALE,
    CL_ASSETS_DIR,
    COLLISION_LINK_NAMES,
    FINGER_LINK_NAMES,
    FOOT_LINK_NAMES,
    GRIPPER_JOINTS,
    KNEE_LINK_NAMES,
    LEGS_ACTION_SCALE,
    LOWER_JOINT_NAMES,
    LOWER_LINK_NAMES,
    PELVIS_LINK_NAME,
    STANCE_KNEE_DISTANCE,
    STANCE_PELVIS_HEIGHT,
    TORSO_LINK_NAME,
    UPPER_JOINT_NAMES,
)

from . import mdp
from .golem_safety import GOLEM_TARGET_CLIP, GolemEstopCfg, position_envelope
from .hip_roll_drive import HipRollDriveCfg, with_hip_roll_drive, without_hip_roll_drive
from .joint_noise import ENCODER_OFFSET_RAD, JOINT_POS_NOISE, joint_vel_noise
from locomanipulation_game.lab.model import one_friction
from .mdp.joint_friction import JOINT_COULOMB_NM, JOINT_FRICTION_SCALE_RANGE, JOINT_VISCOUS_NMS
from .lowstate_imu import LowstateImuCfg
from .scene_cfg import SELF_CONTACT_LINK_NAMES, SELF_CONTACT_SENSOR_NAMES, TerrainSceneCfg

LEFT_ARM_JOINT_NAMES = ARM_JOINT_NAMES[:7]
RIGHT_ARM_JOINT_NAMES = ARM_JOINT_NAMES[7:]
LEFT_EE_BODY = "left_wrist_yaw_link"
RIGHT_EE_BODY = "right_wrist_yaw_link"
# m, the wrist_yaw_link's frame: the Magpie gripper's pinch point, the URDF's <arm>_grasp_frame_joint (GOLEM's
# golem_upper_ik grasp_frames); the payload and the contact pushes act there
GRASP_OFFSET = (0.231991, 0.0, 0.000625)
ARM_COMMAND = "arm_targets"
REWARD_SHARE = "reward_share"
ARMS_KINEMATICS_URDF = str(CL_ASSETS_DIR / "ros_assets" / "h1_2_magpie.urdf")
ARMS_KINEMATICS_SPHERES = str(CL_ASSETS_DIR / "curobo_assets" / "h1_2_magpie_curobo.yml")

# Each agent is charged for the self-contact pairs that include one of its links.
LEGS_OWN_LINKS = [PELVIS_LINK_NAME] + LOWER_LINK_NAMES
ARMS_OWN_LINKS = [TORSO_LINK_NAME] + ARM_LINK_NAMES + FINGER_LINK_NAMES

LEGS_ACTION = "joint_pos"
ARMS_ACTION = "arm_pos"
# agent -> the action terms it drives. In possible_agents order the terms follow MarlActionsCfg's order: the env
# concatenates the agents' actions into the ActionManager's vector.
AGENT_ACTION_TERMS = {"legs": [LEGS_ACTION], "arms": [ARMS_ACTION]}

# Training simulates 100 Hz physics, one step per policy step (Max, 2026-12-21: PaperV3_100Hz trained in 4.5 h and
# deployed well; V3 at 500 Hz took 11.7 h). The evals that judge a policy (the MuJoCo scorecards, evals/deploy's stress
# and golem checks) run at 500 Hz, the robot's /lowstate rate. Another training rate has to be asked for: env.sim.dt and
# env.decimation on the command line (run_files.physics_rate_error). A run is rebuilt at the rate it trained at
# (run_files.run_physics_rate).
SIM_DT = 0.01             # physics 100 Hz
DECIMATION = 1            # policy 100 Hz
# Action delay drawn per reset, ms: 8-28 (at 100 Hz physics 1-3 steps, mean 20 ms), bracketing the real robot's
# 14-16 ms hip actuation lag + ~4 ms ROS/DDS/safety stack (2026-12-16 SysID & 2026-12-17 real engage).
# During warm-start, delay holds at ACTION_DELAY_WARM_START_RANGE_MS and ramps linearly to ACTION_DELAY_RANGE_MS
# after the warm-start gate passes so step-0 walking exploration is never stalled by 30+ ms loop lag.
# sync_physics_rate rounds them to physics steps: (1, 3) and (0, 0) at 100 Hz, (4, 14) and (0, 2) at 500 Hz.
ACTION_DELAY_RANGE_MS = (8.0, 28.0)
ACTION_DELAY_WARM_START_RANGE_MS = (0.0, 4.0)
CONTACT_FORCE_WINDOW_S = 0.006  # feet_contact_forces' averaging window (1 step at 100 Hz, 3 at 500 Hz)
# The explicit PD (IdealPDActuator: kp, kd torque computed once per physics step and held over it) damps a joint
# without sign flips while kd dt / I <= 1. The lightest joint, the wrist roll (I = 0.0064 kg m^2 with its armature,
# kd 1.0), passes up to dt = 6.4 ms: 0.31 at 500 Hz, 0.79 at 200 Hz, but 1.57 at 100 Hz, where its velocity would
# chatter (every other joint stays below 0.6). At a coarser physics step the wrist rolls run on PhysX's implicit
# drive, with the same gains and limits, so the arms keep the dynamics they have at 500 Hz.
EXPLICIT_PD_MAX_DT = {".*_wrist_roll_joint": 0.0064}
# Hz: one-pole low-pass on the leg joint targets before the bounds (BoundedJointPositionAction; exported as
# leg_action_lowpass_hz, which GOLEM's lmg_deploy controller.py applies). 0: off, the targets unfiltered. Off since
# 2026-12-19 (Max): the 10 Hz filter of PR #6 is known bad. The jitter screen and the 0218 bag put the buzz in the leg
# joint-velocity observations (mostly the ankles), not in the targets; the smoothness terms and damped gains stay.
LEG_ACTION_LOWPASS_HZ = 0.0
CLIP_ACTIONS = 10.0       # the env clamps every raw policy action to +-this
TORQUE_HEADROOM = 0.85    # targets ask for at most this share of a joint's effort limit (the e-stop trips at 0.9)
# The velocity command's box: vx, vy (m/s), yaw rate (rad/s)
COMMAND_LIMITS = (0.5, 0.5, 1.0)
KNEE_VALGUS_MARGIN = 0.02  # m: each knee may sit this far inside its hip-ankle line before knee_valgus charges
# knee_distance's band (m): from the stance's distance less both knees' valgus margin to 5 cm wider
KNEE_DISTANCE_RANGE = (STANCE_KNEE_DISTANCE - 2.0 * KNEE_VALGUS_MARGIN, STANCE_KNEE_DISTANCE + 0.05)
# feet_distance's band (m): sport mode's narrowest turns in place to its widest walking
FEET_DISTANCE_RANGE = (0.28, 0.45)
KNEE_STANDING_OFFSET = 0.15   # rad: knee_standing's band about the default knee angle
STANDING_STAGGER_MAX = 0.05   # m: feet_stagger_standing's band on the feet's fore-aft offset
TARGET_BOUND_MARGIN = 0.05    # rad: target_near_bounds grows from this far inside a target bound
# mdp.golem_limits: the measured joints are charged within GOLEM_POSITION_MARGIN (rad) of GOLEM's position e-stops
# (wider for the knees and the ankle rolls, which the robot's weight pushes past their targets), and for |dq| or the
# motor torque beyond GOLEM_RATE_MARGIN of its velocity or torque e-stop
GOLEM_POSITION_MARGIN = 0.03
GOLEM_KNEE_POSITION_MARGIN = 0.08
# 0.06 before the measured limits, when the ankle roll's target clip sat 0.041 inside its e-stop (0.0001 inside the
# URDF limit): it charged from 0.019 inside the clip. Now the clip sits 1 deg (0.0175) inside the e-stop, so 0.04 keeps
# the charge starting about as far inside the clip (0.0225)
GOLEM_ANKLE_ROLL_POSITION_MARGIN = 0.04
GOLEM_RATE_MARGIN = 0.8
# joint targets are clipped at the measured-limits rule's clip (golem_safety.position_envelope: 2 deg inside each
# measured stop, the ankles 2 deg + 0.02, the arms at least 0.101; assets/h1_2_limits.py), as GOLEM clips: no extra
# margin. Before the measured limits: 0.02 inside GOLEM's e-stop, the ankle rolls 0.04, the arms 0.1
# The torso IMU's gyro is low-passed at this cutoff, as the deploy does (lowstate_imu.py, export.yaml imu)
GYRO_LOWPASS_HZ = 8.0
# The joint velocities /lowstate reports for these joints come through the motor drivers' 2nd-order Butterworth
# low-pass at ~20 Hz (2026-12-16 SysID: 19.0-20.6 Hz, mean 19.7 Hz, 11.5 ms group delay); the actors observe them so
# (mdp.joint_vel_rel_reported)
JOINT_VEL_LOWPASS_HZ = 20.0
JOINT_VEL_LOWPASS_JOINTS = [".*_hip_(yaw|pitch|roll)_joint", ".*_knee_joint", "torso_joint"]
# The velocity-tracking kernel curriculum (ModalVelocityCommand._judge_kernels): the kernels' widths per stage
LIN_VEL_STDS = (0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1)  # m/s
ANG_VEL_STDS = (1.5, 1.0, 0.7, 0.5, 0.4, 0.3, 0.2)  # rad/s
# knee_valgus's bodies: hip, knee, ankle per leg, left then right
VALGUS_LINK_NAMES = [f"{side}_{link}_link" for side in ("left", "right") for link in ("hip_roll", "knee", "ankle_pitch")]
# The pre-pose resets (MarlEventCfg.prepose, mdp/prepose.py): their share, and each joint group's offset from the
# default pose (rad), from the robot's own pre-pose
PREPOSE_PROB = 1.0 / 3.0
PREPOSE_JOINT_RANGES = {
    ".*_ankle_pitch_joint": (-0.3, 0.15), ".*_ankle_roll_joint": (-0.1, 0.1), ".*_knee_joint": (-0.1, 0.2),
    ".*_hip_.*_joint": (-0.1, 0.1), "torso_joint": (-0.05, 0.05), ".*_(shoulder_.*|elbow)_joint": (-0.15, 0.15),
    ".*_wrist_.*_joint": (-0.15, 0.15)}
# per-env scale range for 27-joint measured mode-1 passive friction (LocoManipMarlEnvCfg.joint_friction_scale_range)
# Supersedes the invalid 2026-12-15 mode-0 brake wrist coast-downs.
# the motors' gain and strength draws (mdp.randomize_actuator_scales); the real ankles are softer than the model's
# through their parallel linkage, so their gains are drawn wider and lower
ACTUATOR_SCALES = {"joint_gain_ranges": {".*_ankle_.*_joint": (0.7, 1.2)}, "gain_range": (0.8, 1.2), "strength_range": (0.85, 1.15)}
# each agent's task terms (its own reward manager's), which the other agent gets its lambda of
LEG_TRACKING_TERMS = ["track_lin_vel_xy", "track_ang_vel_z"]
ARM_TRACKING_TERMS = [f"{side}_ee_{kind}" for side in ("left", "right") for kind in (
    "pos", "pos_k100", "pos_k50", "pos_k20", "pos_k5", "pos_k2", "quat_k200", "quat_k50", "pos_linear")] + [
    "goal_reached"]
# the arms' exploration: its start and its floor, and their fresh actor's last layer's scale (the residual starts
# near 0, the arms as their base controller alone)
ARMS_INITIAL_STD = 0.1
ARMS_MIN_STD = 0.03
ARMS_OUTPUT_INIT_SCALE = 0.01
# lmg_deploy's GoalJudge: each grasp frame within 15 mm / 0.1 rad, held 0.5 s (the arms' settle terms)
SETTLE_POS, SETTLE_ROT = 0.015, 0.1
# near a goal: where the arms' stillness terms apply
NEAR_POS, NEAR_ROT = 0.03, 0.3
_NEAR = {"command_name": ARM_COMMAND, "pos_tol": NEAR_POS, "rot_tol": NEAR_ROT}
_LEG_PAIRS = ["hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll"]
_MIRROR = (-1.0, 1.0, -1.0, 1.0, 1.0, -1.0)  # q_left = mirror x q_right in a symmetric stance
# The arm goals' joint solutions (the pool's and every solve's): 0.03 rad inside the soft limits, and per joint the
# bounds that keep golem_upper_ik's named postures inside (0.05 rad pad), within the arm targets' limits (GOLEM's
# e-stop envelope) less 0.03: home's shoulder roll 0 (bound 0.02 at the margin), prep's elbows -0.70 (-0.714); staging's
# wrist yaw 1.263 lies beyond the target limit 1.169, so its bound stops at 1.139 and the solve reaches staging with the
# other joints. At the paper's first 0.1 margin prep's elbows sat 0.06 rad outside it and the solve swung the torso
# ~18 deg to reach prep; at 0.03 prep, staging and LMG prep are reached with the torso at 0. Every bound is then cut to
# the target clip (commands.arm_targets.solve_clip, set in sync_derived): with the measured stops the wrist yaws' +-1.139
# below becomes the clip (left -1.127 / +1.129, right -1.114 / +1.176; assets/h1_2_limits.target_envelope)
ARM_JOINT_RANGE_MARGIN = 0.03
ARM_SOLVE_LIMIT_OVERRIDES = {
    "left_shoulder_roll_joint": (-0.05, 3.191), "right_shoulder_roll_joint": (-3.191, 0.05),
    "left_elbow_joint": (-0.75, 2.944), "right_elbow_joint": (-0.75, 2.944),
    "left_wrist_yaw_joint": (-1.139, 1.139), "right_wrist_yaw_joint": (-1.139, 1.139)}
# per arm, the share of arm-goal resamples that move that arm's goal by a short segment (<= 10 cm, 0.35 rad) instead of
# a fresh draw (mdp.ArmTargetsCommand); either arm moving: 44% of the resamples from a drawn goal
ARM_SEGMENT_PROB = 0.25


@configclass
class MarlCommandsCfg:
    base_velocity = mdp.ModalVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 8.0),
        rel_standing_envs=0.25,
        heading_command=False,  # a yaw rate, like a joystick
        debug_vis=True,
        ranges=mdp.ModalVelocityCommandCfg.Ranges(
            lin_vel_x=(-COMMAND_LIMITS[0], COMMAND_LIMITS[0]), lin_vel_y=(-COMMAND_LIMITS[1], COMMAND_LIMITS[1]),
            ang_vel_z=(-COMMAND_LIMITS[2], COMMAND_LIMITS[2])),
        # of all commands: 25% stand, 30% uniform over the box, 15% each a walk along x, along y and a turn in place
        pure_longitudinal_prob=0.2, pure_longitudinal_speed=(0.1, COMMAND_LIMITS[0]),
        pure_lateral_prob=0.2, pure_lateral_speed=(0.1, COMMAND_LIMITS[1]),
        pure_turn_prob=0.2, pure_turn_speed=(0.2, COMMAND_LIMITS[2]),
        pose_target=True,
        command_filter_tau=0.5,  # s: the policies and the tracking rewards see the command through this low-pass
        lin_vel_stds=LIN_VEL_STDS,
        ang_vel_stds=ANG_VEL_STDS,
    )
    arm_targets = mdp.ArmTargetsCommandCfg(
        asset_name="robot",
        velocity_command_name="base_velocity",
        body_names=[LEFT_EE_BODY, RIGHT_EE_BODY],
        joint_names=[LEFT_ARM_JOINT_NAMES, RIGHT_ARM_JOINT_NAMES],
        kinematics_urdf=ARMS_KINEMATICS_URDF,
        kinematics_spheres=ARMS_KINEMATICS_SPHERES,
        resampling_time_range=(4.0, 8.0),
        debug_vis=True,
        # 15-DoF upper body with paper rejection-sampled pool over the expanded pose & orientation range (stance frame)
        use_torso=True,
        unified_pinch_x=(0.05, 0.65),
        unified_pinch_y=(-0.20, 0.65),
        unified_pinch_z=(-0.28, 0.85),
        unified_pitch_deg=(-45.0, 89.0),
        unified_heading_deg=90.0,
        unified_roll_deg=180.0,
        joint_range_margin=ARM_JOINT_RANGE_MARGIN,
        solve_limit_overrides=ARM_SOLVE_LIMIT_OVERRIDES,
        segment_prob=ARM_SEGMENT_PROB,
        # the pool's reach test from the rest pose and 12 random starts (ArmTargetsCommandCfg's 3 found staging_left
        # from 5 of 64 random starts: the pool under-sampled the hard-to-solve postures the skills hold)
        reach_random_starts=12,
    )
    reward_share = mdp.RewardShareCommandCfg()


@configclass
class MarlActionsCfg:
    # Named joint_pos so mdp.ankle_action_rate_l2 finds the legs' term, and first: that reward indexes the whole
    # action vector by the term's joint order.
    joint_pos = mdp.BoundedJointPositionActionCfg(
        asset_name="robot",
        joint_names=LOWER_JOINT_NAMES,
        scale=LEGS_ACTION_SCALE,
        use_default_offset=True,
        preserve_order=True,
        target_margin=-GOLEM_TARGET_CLIP,
        torque_headroom=TORQUE_HEADROOM,
        target_lowpass_hz=LEG_ACTION_LOWPASS_HZ,
    )
    arm_pos = mdp.IKPostureArmActionCfg(
        asset_name="robot",
        joint_names=UPPER_JOINT_NAMES,
        scale=ARMS_RESIDUAL_SCALE,
        use_default_offset=False,
        preserve_order=True,
        body_names=[LEFT_EE_BODY, RIGHT_EE_BODY],
        arm_joint_names=[LEFT_ARM_JOINT_NAMES, RIGHT_ARM_JOINT_NAMES],
        command_name=ARM_COMMAND,
        target_margin=-GOLEM_TARGET_CLIP,
        torque_headroom=TORQUE_HEADROOM,
    )


def _joints(func, noise=None) -> ObsTerm:
    return ObsTerm(
        func=func,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS_NAMES, preserve_order=True)},
        noise=noise,
    )


def _lambdas(agents: list[str]) -> ObsTerm:
    return ObsTerm(func=mdp.reward_share_lambdas, params={"command_name": REWARD_SHARE, "agents": agents})


_WRISTS = SceneEntityCfg("robot", body_names=[LEFT_EE_BODY, RIGHT_EE_BODY], preserve_order=True)


@configclass
class MarlObservationsCfg:
    @configclass
    class ProprioCfg(ObsGroup):
        """What both actors see. The deploy controller builds the same vector, term by term."""

        # the torso IMU as /lowstate reports it, its bias, noise, lag and vibration in the model (lowstate_imu.py):
        # the gyroscope low-passed as the deploy does, gravity from the firmware's quaternion; no accelerometer
        base_ang_vel = ObsTerm(func=mdp.lowstate_gyro)
        projected_gravity = ObsTerm(func=mdp.lowstate_projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        # both wrists' goals in the pelvis frame (the rest pose when there is no goal)
        ee_targets = ObsTerm(func=mdp.arm_targets_in_root_xyzw, params={"command_name": ARM_COMMAND})
        # the joint encoders as /lowstate reports them (joint_noise.py): the angles with each reset's encoder offsets
        # and a little noise, the speeds with noise that grows with the speed
        joint_pos = _joints(mdp.joint_pos_rel_measured, Unoise(n_min=-JOINT_POS_NOISE, n_max=JOINT_POS_NOISE))
        joint_vel = _joints(mdp.joint_vel_rel_reported, joint_vel_noise(ALL_JOINTS_NAMES))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class LegsCfg(ProprioCfg):
        # sin and cos of each leg's gait phase
        gait_phase = ObsTerm(func=mdp.gait_phase_sin, params={"command_name": "base_velocity"})
        gait_phase_cos = ObsTerm(func=mdp.gait_phase_cos, params={"command_name": "base_velocity"})
        actions = ObsTerm(func=mdp.applied_action, params={"action_name": LEGS_ACTION})
        reward_share = _lambdas(["legs"])

    @configclass
    class ArmsCfg(ProprioCfg):
        actions = ObsTerm(func=mdp.applied_action, params={"action_name": ARMS_ACTION})
        wrist_poses = ObsTerm(func=mdp.body_pose_in_root_xyzw, params={"asset_cfg": _WRISTS})
        wrist_errors = ObsTerm(func=mdp.arm_target_error_in_root, params={"command_name": ARM_COMMAND})
        reward_share = _lambdas(["arms"])

    @configclass
    class CriticCfg(ObsGroup):
        """The env state both critics see: the actors' observations once each, as the true quantities (the pelvis's
        velocities and gravity for the torso IMU's readings), no noise, plus the pelvis's linear velocity and height
        and both lambdas."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        true_ee_targets = ObsTerm(func=mdp.true_arm_targets_in_root_xyzw, params={"command_name": ARM_COMMAND})
        joint_pos = _joints(mdp.joint_pos_rel)
        joint_vel = _joints(mdp.joint_vel_rel)
        gait_phase = ObsTerm(func=mdp.gait_phase_sin, params={"command_name": "base_velocity"})
        gait_phase_cos = ObsTerm(func=mdp.gait_phase_cos, params={"command_name": "base_velocity"})
        legs_actions = ObsTerm(func=mdp.applied_action, params={"action_name": LEGS_ACTION})
        arms_actions = ObsTerm(func=mdp.applied_action, params={"action_name": ARMS_ACTION})
        ee_poses = ObsTerm(func=mdp.body_pose_in_root_xyzw, params={"asset_cfg": _WRISTS})
        true_wrist_errors = ObsTerm(func=mdp.true_arm_target_error_in_root, params={"command_name": ARM_COMMAND})
        pelvis_height = ObsTerm(func=mdp.pelvis_height_above_ground)
        reward_share = _lambdas(["legs", "arms"])

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    legs: LegsCfg = LegsCfg()
    arms: ArmsCfg = ArmsCfg()
    critic: CriticCfg = CriticCfg()


_SELF_CONTACT_PARAMS = {
    "sensor_names": SELF_CONTACT_SENSOR_NAMES,
    "sensor_link_names": SELF_CONTACT_LINK_NAMES,
    "filter_link_names": COLLISION_LINK_NAMES,
    "threshold": 0.1,
}
_FEET_CONTACT = SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAMES)
_FEET_CONTACT_ORDERED = SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAMES, preserve_order=True)
_FEET = SceneEntityCfg("robot", body_names=FOOT_LINK_NAMES, preserve_order=True)
_LEGS = SceneEntityCfg("robot", joint_names=LOWER_JOINT_NAMES)


def _side(side: str) -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=[f"{side}_{j}_joint" for j in _LEG_PAIRS], preserve_order=True)


def _golem(joint_names: list[str], quantity: str, weight: float, margin: float = 0.0,
           joint_margins: dict[str, float] | None = None) -> RewTerm:
    """mdp.golem_limits on joint_names (the agent's own joints)."""
    return RewTerm(func=mdp.golem_limits, weight=weight, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=joint_names, preserve_order=True),
        "quantity": quantity, "margin": margin, "joint_margins": joint_margins})


@configclass
class LegsRewardsCfg:
    """The lower body's reward. Weights are per second (the manager multiplies by dt). The stance terms (height,
    pitch) pay only for goals that need no crouch: the legs are free to crouch for an arm goal. Terms marked standing
    pay only while the velocity command is under the stand/walk gate (zero_cmd_eps)."""

    # --- task: the command against the pelvis velocity's gait-cycle mean, kernels narrowed by the command's curriculum
    track_lin_vel_xy = RewTerm(func=mdp.track_velocity_cycle_exp, weight=2.0,
                               params={"command_name": "base_velocity", "component": "lin_xy"})
    track_ang_vel_z = RewTerm(func=mdp.track_velocity_cycle_exp, weight=1.5,
                              params={"command_name": "base_velocity", "component": "ang_z"})
    # stand commands: the pelvis on the integral of the low-passed command (ModalVelocityCommand's pose target),
    # a kernel of 4 cm and 5 deg ...
    pose_target = RewTerm(func=mdp.pose_target_exp, weight=2.0, params={
        "command_name": "base_velocity", "pos_std": 0.04, "yaw_std": math.radians(5.0)})
    # ... and a slope outside it, 5 deg counted as 4 cm, capped at 30 cm and 0.5 rad
    pose_target_linear = RewTerm(func=mdp.pose_target_linear, weight=-2.0, params={
        "command_name": "base_velocity", "pos_cap": 0.3, "yaw_cap": 0.5, "yaw_scale": 0.04 / math.radians(5.0)})
    # walks of pure translation (|wz| commanded <= 0.05 rad/s): the heading on the integral of the low-passed commanded
    # yaw rate since the command's start, a kernel of 0.1 rad (straight walks drifted 0.10-0.21 rad per 3 s, which
    # misses the stances block stacking needs)
    heading_hold = RewTerm(func=mdp.heading_hold_exp, weight=1.5, params={"command_name": "base_velocity", "std": 0.1})
    # --- gait
    # each swing foot at a 6 cm sine lift over the gait clock's swing
    feet_swing_height_tracking = RewTerm(func=mdp.feet_swing_height_tracking_exp, weight=8.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_LINK_NAMES, preserve_order=True),
        "rest_height": 0.045,  # the ankle's standing height
        "lift_height": 0.06,
        "command_name": "base_velocity",
        "above_ground": True,
        "std": 0.03,
    })
    # each foot's contact at the clock's stance or swing
    contact = RewTerm(func=mdp.contact_matches_phase, weight=0.5,
                      params={"sensor_cfg": _FEET_CONTACT, "command_name": "base_velocity"})
    # walking forward or backward, each foot ahead of the other by 5 cm once a cycle (step-through, not step-to)
    feet_pass = RewTerm(func=mdp.feet_pass_cycle, weight=1.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_LINK_NAMES, preserve_order=True),
        "command_name": "base_velocity", "target": 0.05, "min_speed": 0.15})
    # forward walk heel-toe sole pitch: toes up (-15 deg) on airborne late-swing feet, ramped after warm-start. Was
    # 1.5 / -10 deg (PaperV2): the robot lands flatter than the sim (bag 0219: 2.1 deg toe-up at touchdown, heel-first
    # 83 %, vs MuJoCo 5.0 deg, 96-98 %), so the sim asks for a margin the robot loses
    feet_heel_toe = RewTerm(func=mdp.feet_heel_toe_pitch_exp, weight=3.0, params={
        "asset_cfg": _FEET, "command_name": "base_velocity", "landing_pitch_rad": -0.26,
        "std": 0.15, "min_fwd_speed": 0.10, "rest_height": 0.045, "min_lift_z": 0.015, "ramped": True})
    # forward walk, the sole pitch on the last airborne step before each touchdown toward -8 deg (heel first): the
    # landing itself, which feet_heel_toe's late swing misses if the foot flattens before contact. A per-touchdown
    # event (about 2.8 a second), so its weight is per event: at most about 0.4 a second
    feet_touchdown_pitch = RewTerm(func=mdp.feet_touchdown_pitch_exp, weight=15.0, params={
        "asset_cfg": _FEET, "sensor_cfg": _FEET_CONTACT_ORDERED, "command_name": "base_velocity",
        "landing_pitch_rad": -0.14, "std": 0.10, "min_fwd_speed": 0.10, "ramped": True})
    # --- posture: 1 inside each band, falling off outside it
    feet_distance = RewTerm(func=mdp.body_pair_offset_band, weight=0.5, params={
        "asset_cfg": _FEET, "axis": 1, "min_dist": FEET_DISTANCE_RANGE[0], "max_dist": FEET_DISTANCE_RANGE[1]})
    knee_distance = RewTerm(func=mdp.body_pair_offset_band, weight=0.5, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=KNEE_LINK_NAMES, preserve_order=True), "axis": 1,
        "min_dist": KNEE_DISTANCE_RANGE[0], "max_dist": KNEE_DISTANCE_RANGE[1]})
    # standing, the knees within KNEE_STANDING_OFFSET of the default pose, for goals within the standing reach; paid
    # whatever their angle while the arm goal needs the pelvis lowered (needs_legs), so the legs may crouch for it
    knee_standing = RewTerm(func=mdp.joint_offset_band, weight=1.0, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*_knee_joint"), "max_offset": KNEE_STANDING_OFFSET,
        "command_name": "base_velocity", "arm_command_name": ARM_COMMAND})
    # standing, the feet side by side
    feet_stagger_standing = RewTerm(func=mdp.body_pair_offset_band, weight=1.0, params={
        "asset_cfg": _FEET, "axis": 0, "min_dist": 0.0, "max_dist": STANDING_STAGGER_MAX,
        "command_name": "base_velocity"})
    # standing, the load split evenly between the feet (full up to 52/48)
    feet_load_balance_standing = RewTerm(func=mdp.feet_load_balance_band, weight=3.0, params={
        "sensor_cfg": _FEET_CONTACT_ORDERED, "max_imbalance": 0.02, "command_name": "base_velocity"})
    orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-10.0)
    lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.2)
    ang_vel_xy_standing = RewTerm(func=mdp.ang_vel_xy_standing_l2, weight=-5.0,
                                  params={"command_name": "base_velocity"})
    # --- effort
    torques = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5, params={"asset_cfg": _LEGS})
    ankle_torque = RewTerm(func=mdp.joint_torques_l2, weight=-5.0e-5,
                           params={"asset_cfg": SceneEntityCfg("robot", joint_names=ANKLE_JOINT_NAMES)})
    dof_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-3, params={"asset_cfg": _LEGS})
    dof_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": _LEGS})
    energy = RewTerm(func=mdp.joint_power_l1, weight=-1.0e-3, params={"asset_cfg": _LEGS})  # mechanical power (W)
    # --- smoothness, on the raw actions (anti-buzz tuning from 2026-12-17 0217_paperv2_engage 21-25 Hz limit cycle)
    # Keep step-0 movement taxes (action_rate, ankle_action_rate, warm-start action_accel=0) light so early walking
    # exploration does not collapse into standing still; the damped gains + standing-only penalties suppress
    # 21-25 Hz buzz, and stronger action_accel (-0.25) ramps in once walking clears warm-start.
    action_rate = RewTerm(func=mdp.action_term_rate_l2, weight=-0.1, params={"action_name": LEGS_ACTION})
    # the second difference, 0 through warm start then ramped linearly to -0.25 once the robot walks
    action_accel = RewTerm(func=mdp.action_term_accel_l2, weight=-0.25, params={"action_name": LEGS_ACTION})
    ankle_action_rate = RewTerm(func=mdp.ankle_action_rate_l2, weight=-0.05,
                                params={"asset_cfg": SceneEntityCfg("robot", joint_names=ANKLE_JOINT_NAMES)})
    standing_action_rate = RewTerm(func=mdp.standing_action_rate_l2, weight=-0.25,
                                   params={"action_name": LEGS_ACTION, "command_name": "base_velocity"})
    standing_ankle_vel = RewTerm(func=mdp.standing_joint_vel_l2, weight=-0.02,
                                 params={"asset_cfg": SceneEntityCfg("robot", joint_names=ANKLE_JOINT_NAMES),
                                         "command_name": "base_velocity"})
    # --- safety
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0, params={"asset_cfg": _LEGS})
    # the targets off their bounds (GOLEM's e-stop range): 1 per joint at a bound, 0 TARGET_BOUND_MARGIN in
    target_near_bounds = RewTerm(func=mdp.target_near_bounds, weight=-1.0, params={
        "action_name": LEGS_ACTION, "margin": TARGET_BOUND_MARGIN, "joint_weights": {".*_ankle_roll_joint": 3.0}})
    action_beyond_clip = RewTerm(func=mdp.action_beyond_clip, weight=-0.02,
                                 params={"agent": "legs", "action_name": LEGS_ACTION, "clip": CLIP_ACTIONS})
    feet_contact_forces = RewTerm(func=mdp.feet_contact_forces, weight=-0.02,
                                  params={"sensor_cfg": _FEET_CONTACT, "max_force": 900.0,
                                          "max_force_warm_start": 1400.0, "window": 3})
    # touchdown downward foot velocity above 0.20 m/s, ramped in after warm-start to soften real-robot stomps. Was -15
    # (PaperV2): MuJoCo's touchdowns are at 0.51 m/s median (99 % above 0.20), so the term fires on nearly every one
    # but is weak; the robot's touchdown IMU acc-z p90 is 2x the sim's (bag 0219: 11.7 vs 6.0 m/s^2)
    feet_impact_vel = RewTerm(func=mdp.feet_impact_vel_l2, weight=-40.0,
                              params={"asset_cfg": _FEET, "sensor_cfg": _FEET_CONTACT_ORDERED, "max_speed": 0.20})
    self_collision = RewTerm(func=mdp.self_contacts_involving, weight=-1.0,
                             params={**_SELF_CONTACT_PARAMS, "own_links": LEGS_OWN_LINKS})
    knee_valgus = RewTerm(func=mdp.knee_valgus, weight=-10.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=VALGUS_LINK_NAMES, preserve_order=True),
        "margin": KNEE_VALGUS_MARGIN})
    golem_position = _golem(LOWER_JOINT_NAMES, "position", -40.0, GOLEM_POSITION_MARGIN,
                            {".*_knee_joint": GOLEM_KNEE_POSITION_MARGIN,
                             ".*_ankle_roll_joint": GOLEM_ANKLE_ROLL_POSITION_MARGIN})
    # standing, each leg joint within 0.10 rad of GOLEM's position e-stop, rad summed: light, so a crouch stays free
    golem_position_standing = RewTerm(func=mdp.golem_limits, weight=-1.0, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=LOWER_JOINT_NAMES, preserve_order=True),
        "quantity": "position", "margin": 0.10, "command_name": "base_velocity"})
    golem_velocity = _golem(LOWER_JOINT_NAMES, "velocity", -10.0, GOLEM_RATE_MARGIN)
    golem_torque = _golem(LOWER_JOINT_NAMES, "torque", -10.0, GOLEM_RATE_MARGIN)
    # --- the stance the arms work from
    # the ankle rolls off their e-stop (+-0.26 rad): from 0.20 rad inside it (0.06 rad), 1 at it, each. Was -5 from
    # 0.14 rad (PaperV2), which MuJoCo's walking p99 (0.104 rad) never reached; the robot's left ankle roll came 0.012
    # rad from its e-stop (bag 0219), MuJoCo never past 0.12
    ankle_roll_margin = RewTerm(func=mdp.joint_near_limit_sq, weight=-20.0, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_roll_joint"]), "limit": 0.2618, "margin": 0.20})
    # standing, goals within the standing reach: the pelvis at the stance height the goals are drawn for (GOLEM's
    # replay: 2.5 cm low free-standing, which puts prep out of reach and swings the torso)
    stance_height = RewTerm(func=mdp.stance_height_exp, weight=2.0, params={
        "height": STANCE_PELVIS_HEIGHT, "std": 0.02, "arm_command_name": ARM_COMMAND,
        "command_name": "base_velocity"})
    # walking: the pelvis at the same stance height, so the gait doesn't crouch (bag 0219: 35 mm lower walking, MuJoCo
    # 27 mm, knees 0.77 -> 1.0 rad); stance_height's arm gate (0 while the goal needs a crouch); ramped
    walk_height = RewTerm(func=mdp.walk_height_exp, weight=2.0, params={
        "height": STANCE_PELVIS_HEIGHT, "std": 0.025, "arm_command_name": ARM_COMMAND,
        "command_name": "base_velocity", "ramped": True})
    # standing: the legs mirrored and the pelvis level in roll (GOLEM's sim: knees 0.87 / 0.76, roll -4.3 deg)
    stance_symmetry = RewTerm(func=mdp.stance_symmetry_l2, weight=-5.0, params={
        "left_cfg": _side("left"), "right_cfg": _side("right"), "mirror": _MIRROR, "roll_weight": 4.0,
        "command_name": "base_velocity"})
    # standing: L/R leg torque symmetry (closes the double-stance loophole where angles match while knees/ankles fight)
    standing_torque_symmetry = RewTerm(func=mdp.standing_torque_symmetry_l2, weight=-2.0, params={
        "left_cfg": _side("left"), "right_cfg": _side("right"), "mirror": _MIRROR,
        "command_name": "base_velocity"})
    # standing, goals within the standing reach: the pelvis level in pitch (std 0.05 rad: 3 deg off pays 0.70; the
    # deploy gate's prepose stance sat 4.5-11.7 deg pitched)
    stance_pitch = RewTerm(func=mdp.stance_pitch_exp, weight=2.0, params={
        "std": 0.05, "arm_command_name": ARM_COMMAND, "command_name": "base_velocity"})


def _tracking(func, arm: int, weight: float = 1.0, **params) -> RewTerm:
    return RewTerm(func=func, weight=weight, params={"command_name": ARM_COMMAND, "arm": arm, **params})


def _arm_joints(func, weight: float) -> RewTerm:
    return RewTerm(func=func, weight=weight, params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_JOINT_NAMES)})


@configclass
class ArmsRewardsCfg:
    """The upper body's reward. Weights are per second (the manager multiplies by dt)."""

    # --- task, per wrist: position kernels from coarse (a slope from afar) to 2 mm, rotation kernels, and a capped
    # linear position term
    left_ee_pos = _tracking(mdp.arm_target_pos_exp, 0, std=0.25)
    left_ee_pos_k100 = _tracking(mdp.arm_target_pos_exp, 0, std=0.1)
    left_ee_pos_k50 = _tracking(mdp.arm_target_pos_exp, 0, std=0.05)
    left_ee_pos_k20 = _tracking(mdp.arm_target_pos_exp, 0, std=0.02)
    left_ee_pos_k5 = _tracking(mdp.arm_target_pos_exp, 0, std=0.005)
    left_ee_pos_k2 = _tracking(mdp.arm_target_pos_exp, 0, std=0.002)
    left_ee_quat_k200 = _tracking(mdp.arm_target_quat_exp, 0, std=0.2)
    left_ee_quat_k50 = _tracking(mdp.arm_target_quat_exp, 0, std=0.05)
    left_ee_pos_linear = _tracking(mdp.arm_target_pos_capped, 0, -20.0, cap=0.02)
    right_ee_pos = _tracking(mdp.arm_target_pos_exp, 1, std=0.25)
    right_ee_pos_k100 = _tracking(mdp.arm_target_pos_exp, 1, std=0.1)
    right_ee_pos_k50 = _tracking(mdp.arm_target_pos_exp, 1, std=0.05)
    right_ee_pos_k20 = _tracking(mdp.arm_target_pos_exp, 1, std=0.02)
    right_ee_pos_k5 = _tracking(mdp.arm_target_pos_exp, 1, std=0.005)
    right_ee_pos_k2 = _tracking(mdp.arm_target_pos_exp, 1, std=0.002)
    right_ee_quat_k200 = _tracking(mdp.arm_target_quat_exp, 1, std=0.2)
    right_ee_quat_k50 = _tracking(mdp.arm_target_quat_exp, 1, std=0.05)
    right_ee_pos_linear = _tracking(mdp.arm_target_pos_capped, 1, -20.0, cap=0.02)
    # cfg.goal_bonus per reached goal: sync_derived sets the per-second weight
    goal_reached = RewTerm(func=mdp.arm_goal_reached, weight=1.0, params={"command_name": ARM_COMMAND})
    # --- posture: on the goal (both wrists within 5 mm / 0.1 rad), the wrists still: paid in full up to 0.1 mm of
    # travel per policy step
    hold_still = RewTerm(func=mdp.arm_hold_still, weight=2.0, params={
        "command_name": ARM_COMMAND, "tolerance": 1e-4, "scale": 2e-3, "pos_tol": 0.005, "rot_tol": 0.1})
    # --- effort: torque and speed as shares of GOLEM's e-stop thresholds, squared
    effort = _golem(UPPER_JOINT_NAMES, "torque_l2", -1.0)
    speed = _golem(UPPER_JOINT_NAMES, "velocity_l2", -2.0)
    dof_acc = _arm_joints(mdp.joint_acc_l2, -2.5e-7)
    # --- smoothness: the raw action's rate and the joint targets' rate
    action_rate = RewTerm(func=mdp.action_term_rate_l2, weight=-0.05, params={"action_name": ARMS_ACTION})
    target_rate = RewTerm(func=mdp.arm_joint_target_rate_l2, weight=-80.0, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_JOINT_NAMES, preserve_order=True),
        "arm_command_name": ARM_COMMAND})
    # --- safety
    alive = RewTerm(func=mdp.is_alive, weight=0.15)
    dof_pos_limits = _arm_joints(mdp.joint_pos_limits, -5.0)
    self_collision = RewTerm(
        func=mdp.self_contacts_involving, weight=-1.0, params={**_SELF_CONTACT_PARAMS, "own_links": ARMS_OWN_LINKS}
    )
    golem_position = _golem(UPPER_JOINT_NAMES, "position", -20.0, GOLEM_POSITION_MARGIN)
    golem_velocity = _golem(UPPER_JOINT_NAMES, "velocity", -10.0, GOLEM_RATE_MARGIN)
    golem_torque = _golem(UPPER_JOINT_NAMES, "torque", -10.0, GOLEM_RATE_MARGIN)
    # --- settling on a goal
    # both wrists inside lmg_deploy's GoalJudge, together: position and rotation in one kernel
    settle = RewTerm(func=mdp.arm_settle_exp, weight=2.0, params={
        "command_name": ARM_COMMAND, "pos_std": SETTLE_POS, "rot_std": SETTLE_ROT})
    # inside GoalJudge's tolerance soon after the command changes: exp(-age / 1 s), so entering at 0.5 s pays 0.61 s
    # of it, at 2 s 0.14 s (GOLEM's replay: the trajectory arrives in 0.14-0.28 s, the hand trails 0.4-3 s behind)
    settle_early = RewTerm(func=mdp.arm_settle_early, weight=8.0, params={
        "command_name": ARM_COMMAND, "pos_tol": SETTLE_POS, "rot_tol": SETTLE_ROT, "tau": 1.0})
    # near the goal, still: the wrists' speed in the goal's frame ((m/s)^2: 5 cm/s costs 0.05/s), the residual's
    # rate and the torso's speed (the wobble GOLEM's sim showed: 9.5 mm RMS, the torso swinging 0.3-0.5 rad)
    near_goal_velocity = RewTerm(func=mdp.arm_near_goal_velocity_l2, weight=-20.0, params=_NEAR)
    near_goal_action_rate = RewTerm(func=mdp.arm_near_goal_action_rate_l2, weight=-0.5, params={
        **_NEAR, "action_name": ARMS_ACTION})
    # ... and the residual itself: on the goal the base controller alone is the more accurate
    # (-2: was -1 in PaperV2; skills acceptance had the residual at 95.4 % against 97.5 % with it zeroed)
    near_goal_residual = RewTerm(func=mdp.arm_near_goal_residual_l2, weight=-2.0, params={
        **_NEAR, "action_name": ARMS_ACTION})
    near_goal_torso = RewTerm(func=mdp.torso_near_goal_velocity_l2, weight=-1.0, params={
        **_NEAR, "asset_cfg": SceneEntityCfg("robot", joint_names=["torso_joint"])})
    # ... charged more the longer the goal has been held: goal_age / 1 s, up to 4x (at 1 s the same as
    # near_goal_residual, which stays; Skills200k's real-skills replay: at the recorded holds the residual reached 56%
    # against the base controller's 64%, the wrists drifting out of the tolerance through the hold)
    near_goal_residual_aged = RewTerm(func=mdp.arm_near_goal_residual_aged, weight=-2.0, params={
        **_NEAR, "action_name": ARMS_ACTION, "ramp_s": 1.0, "max_scale": 4.0})


@configclass
class MarlRewardsCfg:
    legs: LegsRewardsCfg = LegsRewardsCfg()
    arms: ArmsRewardsCfg = ArmsRewardsCfg()


# pelvis_pushes: as long as the push test's (0.25 s), up to a little over the 140 N it ends at
PELVIS_PUSHES = {"rate_per_min": 2.0, "duration_range": (0.15, 0.35), "share_range": (0.3, 1.0), "force_range": (40.0, 160.0),
                 "force_step": 10.0, "window": 600, "survive_share": 0.95, "hard_share": 0.7, "judge_s": 3.0}


@configclass
class MarlEventCfg:
    # friction and torso mass, drawn once per env at startup (PhysX writes them through the CPU: too slow per reset)
    physics_material = EventTerm(func=mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
        "static_friction_range": (0.35, 1.25),
        "dynamic_friction_range": (0.35, 1.25),
        "restitution_range": (0.0, 0.0),
        "num_buckets": 64,
        "make_consistent": True,  # dynamic <= static
    })
    pelvis_push: EventTerm | None = None  # sync_derived sets it from the env cfg's pelvis_pushes
    one_friction: EventTerm | None = None  # after physics_material: sync_derived sets it from the env cfg's one_friction
    add_torso_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"), "mass_distribution_params": (-2.0, 4.0),
        "operation": "add"})
    # resets on the ground, near still, joints near default; the torso joint exactly at default
    reset_base = EventTerm(func=mdp.reset_root_state_uniform, mode="reset", params={
        "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.02),
                       "roll": (-0.05, 0.05), "pitch": (-0.05, 0.05), "yaw": (-math.pi, math.pi)},
        "velocity_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.05, 0.05),
                           "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.1, 0.1)},
    })
    reset_joints = EventTerm(func=mdp.reset_joints_by_offset, mode="reset", params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=LOWER_JOINT_NAMES + UPPER_JOINT_NAMES, preserve_order=True),
        "position_range": (-0.05, 0.05), "velocity_range": (-0.1, 0.1)})
    # the grippers' passive hinges at their default, still: reset_joints leaves them, and they carried the last
    # episode's motion into the reset state
    reset_gripper_joints = EventTerm(func=mdp.reset_joints_by_offset, mode="reset", params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=GRIPPER_JOINTS),
        "position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)})
    # a share of the resets (PREPOSE_PROB) redrawn from the states the deploy hands the real robot to the policy in:
    # its pre-pose, settled or not, on the floor, sagged under a hoist or hung from it (mdp/prepose.py). After
    # reset_base and reset_joints, whose draws it overrides
    prepose = EventTerm(func=mdp.prepose_reset, mode="reset", params={
        "asset_cfg": SceneEntityCfg("robot"),
        "prob": PREPOSE_PROB,
        "joint_ranges": PREPOSE_JOINT_RANGES,
        "sag_prob": 0.4, "sag_ankle": 0.3, "sag_knee": 0.2,
        "fast_vel_prob": 0.3, "fast_vel": 0.5,
        "pitch_range": (-math.radians(5.0), math.radians(10.0)), "roll_range": (-math.radians(5.0), math.radians(5.0)),
        "clearance": 0.003,
        "hung_prob": 0.25, "partial_prob": 0.35, "partial_share_range": (0.2, 0.9), "lift_range": (0.0, 0.08),
        "release_now_prob": 0.5, "keep_range": (1.0, 3.0), "release_duration_range": (0.0, 2.0),
        # half the hung ones lowered onto their feet first (the anchor down by the lift + slack), then released
        "lower_prob": 0.5, "lower_start_range": (0.5, 2.0), "lower_duration_range": (1.0, 4.0),
        "lower_slack_range": (0.0, 0.2), "settle_range": (0.5, 3.0),
        "feet_body_names": FOOT_LINK_NAMES, "support_body": "torso_link", "support_point": (0.0, 0.0, 0.55),
        "support_stiffness": 3000.0, "support_damping": 400.0, "tether_stiffness": 200.0, "tether_damping": 100.0,
    })
    # the motors' kp/kd and strength per env and joint, drawn at each reset
    actuator_scales = EventTerm(func=mdp.randomize_actuator_scales, mode="reset", params=dict(ACTUATOR_SCALES))
    # frames without an inertial in the URDF, which the USD import gave 1 kg each
    massless_frames = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["head_camera_link", "imu_link", "livox_link", "logo_link"]),
                "mass_distribution_params": (0.01, 0.01), "operation": "abs"},
    )
    # Per-joint measured mode-1 Coulomb & viscous friction for all 27 body joints (2026-12-16 SysID,
    # CL_Assets robots/h1_2/joint_dynamics.yaml), drawn once per env at startup before arm link mass and hand payload.
    joint_friction = EventTerm(func=mdp.joint_friction_from_measured, mode="startup", params={
        "coulomb_nm": dict(JOINT_COULOMB_NM), "viscous_nms": dict(JOINT_VISCOUS_NMS),
        "scale_range": JOINT_FRICTION_SCALE_RANGE})
    # the arm links' masses scaled 0.8-1.35 per env at startup, while the base controller's gravity offset keeps the
    # URDF's: in the MuJoCo plant the offset falls 25-35% short of the gravity load (skill replay, integral frozen),
    # and the real arms' masses are not known better, so the residual learns to close a gravity mismatch of either
    # sign instead of leaving it to the slow integral. Before hand_payload, which adds to the scaled wrist mass
    # (randomize_rigid_body_mass sets default x scale: after it, it dropped the payload)
    arm_link_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=r"(left|right)_(shoulder_(pitch|roll|yaw)|elbow|wrist_(roll|pitch|yaw))_link"),
        "mass_distribution_params": (0.8, 1.35), "operation": "scale"})
    # an object in each gripper, drawn once per env at startup as the torso mass is: none in half, else U(0, 1) kg
    hand_payload = EventTerm(func=mdp.add_hand_payload, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=[LEFT_EE_BODY, RIGHT_EE_BODY], preserve_order=True),
        "mass_range": (0.0, 1.0), "zero_prob": 0.5, "offset": GRASP_OFFSET})
    # setting it down: while an arm goal is held, 3 pushes a minute on average on one wrist, 1-3 s of 2-15 N, 80%
    # within 30 deg of straight down
    wrist_contact = EventTerm(func=mdp.wrist_contact_forces, mode="interval", interval_range_s=(0.0, 0.0),
                              is_global_time=True, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=[LEFT_EE_BODY, RIGHT_EE_BODY], preserve_order=True),
        "command_name": ARM_COMMAND, "rate_per_min": 3.0, "duration_range": (1.0, 3.0), "force_range": (2.0, 15.0),
        "down_prob": 0.8, "down_cone_deg": 30.0, "offset": GRASP_OFFSET})


@configclass
class MarlTerminationsCfg:
    # each episode's own drawn length (episode_length_range_s)
    time_out = DoneTerm(func=mdp.episode_limit_reached, time_out=True)
    # a fall: pelvis contact, |roll| > 0.8 or |pitch| > 1.0 rad
    fell = DoneTerm(func=mdp.pelvis_contact_or_tilt, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names="pelvis"), "max_roll": 0.8, "max_pitch": 1.0})
    terrain_out_of_bounds = DoneTerm(func=mdp.terrain_out_of_bounds, params={"distance_buffer": 3.0}, time_out=True)
    # never ends an episode: the step's GOLEM e-stop trips, which the env charges
    golem_estop = DoneTerm(func=mdp.golem_estop)


@configclass
class MarlCurriculumCfg:
    # only logs: the kernel stages move in the velocity command
    velocity_kernels = CurrTerm(func=mdp.velocity_kernels, params={"command_name": "base_velocity"})
    push_force: CurrTerm | None = None  # with pelvis_pushes


def without_implicit_fast_joints(actuators: dict, group: str = "arms") -> dict:
    """actuators with `<group>_implicit`'s joints back in the group (in ARM_JOINT_NAMES' order), which kept its gain and
    limit tables; actuators without that group as they are."""
    if f"{group}_implicit" not in actuators:
        return actuators
    out = dict(actuators)
    implicit, explicit = out.pop(f"{group}_implicit"), out[group]
    joints = sorted([*explicit.joint_names_expr, *implicit.joint_names_expr], key=ARM_JOINT_NAMES.index)
    armature = explicit.armature
    if isinstance(armature, dict):
        merged = {**armature, **implicit.armature}
        armature = {j: merged[j] for j in joints}
    out[group] = explicit.replace(joint_names_expr=joints, armature=armature)
    return out


def with_implicit_fast_joints(actuators: dict, physics_dt: float, group: str = "arms") -> dict:
    """actuators with the group's joints whose explicit PD would sign-flip at physics_dt (EXPLICIT_PD_MAX_DT) moved to
    an implicit group (`<group>_implicit`) with their gains, limits and armatures; at 500 and 200 Hz none. Joints an
    earlier call moved go back first, so the result follows physics_dt alone (sync_derived runs at the default rate,
    then again after the command line's overrides)."""
    import os
    import re
    from isaaclab.actuators import ImplicitActuatorCfg
    actuators = without_implicit_fast_joints(actuators, group)
    if os.environ.get("LMG_IMPLICIT_FAST_JOINTS", "1") == "0":
        return actuators
    explicit = actuators[group]
    moved = [j for j in explicit.joint_names_expr
             if any(re.fullmatch(e, j) and physics_dt > dt for e, dt in EXPLICIT_PD_MAX_DT.items())]
    if not moved:
        return actuators

    def pick(value, joints):
        if not isinstance(value, dict):
            return value
        return {j: next(v for e, v in value.items() if re.fullmatch(e, j)) for j in joints}

    keep = [j for j in explicit.joint_names_expr if j not in moved]
    out = dict(actuators)
    out[group] = explicit.replace(joint_names_expr=keep, armature=pick(explicit.armature, keep))
    out[f"{group}_implicit"] = motors.make(
        ImplicitActuatorCfg, joint_names_expr=moved, effort_limit_sim=pick(motors.limit(explicit, "effort_limit_sim"), moved),
        velocity_limit_sim=pick(motors.limit(explicit, "velocity_limit_sim"), moved), stiffness=pick(explicit.stiffness, moved),
        damping=pick(explicit.damping, moved), armature=pick(explicit.armature, moved))
    return out


@configclass
class LocoManipMarlEnvCfg(DirectMARLEnvCfg):
    decimation = DECIMATION
    episode_length_s = 300.0
    """s: the longest episode; each one's length is drawn (episode_length_range_s)."""
    possible_agents = ["legs", "arms"]
    # placeholders: the env sets all three from the managers
    action_spaces = {"legs": 12, "arms": 15}
    observation_spaces = {"legs": 1, "arms": 1}
    state_space = 1

    sim: SimulationCfg = SimulationCfg(dt=SIM_DT, render_interval=decimation)
    scene: TerrainSceneCfg = TerrainSceneCfg(num_envs=4096, env_spacing=2.5)
    events: MarlEventCfg = MarlEventCfg()
    commands: MarlCommandsCfg = MarlCommandsCfg()
    actions: MarlActionsCfg = MarlActionsCfg()
    observations: MarlObservationsCfg = MarlObservationsCfg()
    rewards: MarlRewardsCfg = MarlRewardsCfg()
    terminations: MarlTerminationsCfg = MarlTerminationsCfg()
    curriculum: MarlCurriculumCfg = MarlCurriculumCfg()
    # GOLEM's e-stops. Every joint target is clipped inside GOLEM's edges; trips are logged under Safety/ and cost the
    # agent whose joint tripped (the torso: both) golem_estop_penalty on the trip's first step, without ending the
    # episode
    golem_estop: GolemEstopCfg = GolemEstopCfg()
    golem_estop_penalty: float = -1.0
    gyro_lowpass_hz: float = GYRO_LOWPASS_HZ
    """Hz: the policy's gyro low-pass (imu_filter.GyroLowpass, as the deploy filters its IMU's gyro)."""
    joint_vel_lowpass_hz: float = JOINT_VEL_LOWPASS_HZ
    """Hz: the motor drivers' low-pass on the reported velocity of joint_vel_lowpass_joints
    (mdp.joint_vel_rel_reported); 0: none."""
    joint_vel_lowpass_joints: list[str] = JOINT_VEL_LOWPASS_JOINTS
    """Joint name patterns whose reported velocity is low-passed."""
    joint_vel_from_motion: bool = True
    """The encoders' joint velocity is the joint's movement over the physics step, as on the robot and in MuJoCo; False:
    PhysX's own velocity, which at 100 Hz differs from the movement by 0.6-0.9 rad/s rms at a walking robot's ankles and
    by up to 0.13 rad/s on average (2026-12-23). Read by the policy and by the targets' torque bound (mdp.actions.
    torque_bounds), as in lmg_deploy, and with one_joint_speed by everybody."""
    one_joint_speed: bool = True
    """The motors, the critic, the rewards and the safety check read the encoders' joint speed too (lab/motion.py); False: the engine's own, as
    until 2026-12-27. Needs joint_vel_from_motion."""
    lowstate_imu: LowstateImuCfg = LowstateImuCfg()
    """The torso IMU's per-reset bias, noise, lag and vibration draws (lowstate_imu.py)."""

    episode_length_range_s: tuple[float, float] | None = (90.0, 300.0)
    """s: each episode's length is drawn at its reset uniformly from this range, at most episode_length_s
    (LocoManipMarlEnv.episode_limit). None: every episode episode_length_s."""

    reward_share_terms: dict[str, list[str]] = {"legs": LEG_TRACKING_TERMS, "arms": ARM_TRACKING_TERMS}
    """Per agent, its task terms in its own reward manager: their sum (floored at 0) is what the other agent gets its
    share lambda of."""
    reward_share_ramp_agents: list[str] = ["legs"]
    """Agents whose share is 0 through the warm start and ramps in after it, with the arms' residual
    (ArmTargetsCommand.goal_ramp): the legs learn to walk on their own reward first. They observe the lambda drawn."""
    warm_start_frozen_policies: list[str] = ["arms"]
    """Agents whose actor is not updated through the warm start (LocoManipMarlEnv.policy_frozen,
    recurrent.RecurrentMAPPO.update): the arms' residual has zero gain until the warm start ends, so nothing their
    actor does moves the reward it would be updated on. Their critic and every observation scaler train throughout;
    from the warm start's end the actor trains as any other. []: every actor trains from the first step."""
    warm_start_policy_action_dims: dict[str, list] = {}
    """Per agent, the action dimensions its policy is updated on through the warm start, as runs [[include, count],
    ...] in action order (include 1 or 0; LocoManipMarlEnv.policy_action_dims, recurrent.RecurrentMAPPO): the
    policy's log-probability is summed over the included dimensions alone, the one stored with the rollout and the
    update's ratio, clipped surrogate and KL (the early stop's and the adaptive learning rate's). The other
    dimensions are sampled and sent to the env as ever and get no gradient from the policy loss. From the warm
    start's end (the first rollout that starts after it) the policy is updated on all its dimensions. The whole-body
    agent's (whole_body_env_cfg.py): its 12 leg dimensions, since its 14 arm outputs have no gain until the warm
    start ends, as warm_start_frozen_policies holds the two-agent arms' actor. {}: every policy on all its
    dimensions from the first step."""

    # -- training
    training: bool = True
    """Training: the warm start (below) holds the arms' residual, the legs' share and the goal curriculum back until
    the legs follow their commands, and the curriculum state is saved under <log_dir>/curriculum. False (evaluation):
    no warm start, nothing saved."""
    state_checkpoint_path: str | None = None
    """A saved curriculum state to start from (the scripts fill it in from an skrl checkpoint)."""
    state_save_every: int = 9600
    """Policy steps between curriculum-state saves. scripts/skrl/train.py sets it to the run's skrl checkpoint
    interval: a checkpoint evaluated with another step's curriculum state is not the policy that was trained."""
    goal_bonus: float = 5.0
    """Paid once per reached arm goal (sync_derived sets rewards.arms.goal_reached's per-second weight from it)."""
    # The warm start: while training, the arms follow their goals on the base controller alone (no residual, no
    # share of their reward for the legs, the goal curriculum at its first level) until the legs' tracking
    # metrics on training's own commands (ModalVelocityCommand.sport_metrics, sampled actions) are within these
    # thresholds, warm_start_sport_checks checks in a row warm_start_sport_every steps apart; or at
    # warm_start_deadline_steps (0: none). Then the residual and the legs' share ramp in. While training,
    # <log_dir>/warm_start_gate.yaml overrides any warm_start_* field (LocoManipMarlEnv._read_gate_overrides).
    warm_start_max_lin_err: float = 0.15
    """m/s: the mean linear velocity error."""
    warm_start_max_ang_err: float = 0.20
    """rad/s: the mean yaw rate error."""
    warm_start_min_sport_cos: float = 0.8
    """The mean cosine between the commanded and the measured xy velocity."""
    warm_start_min_turn_sense: float = 0.9
    """The share of turn commands turned the right way."""
    warm_start_sport_every: int = 100
    warm_start_sport_checks: int = 3
    warm_start_deadline_steps: int = 0
    """0: no deadline, the gate alone (the paper's warm start). A gate that passes late or never is fixed in the gate
    (its thresholds here, LocoManipMarlEnv._sport_gate, ModalVelocityCommand.sport_metrics), not by a deadline."""
    # The legs' action_accel penalty holds at action_accel_warm_start_scale (0 by default: any nonzero step-0 floor
    # paired with EMA/delay taxes first steps into a standing local optimum), then ramps linearly to 1 over
    # action_accel_ramp_steps once the warm start ends.
    action_accel_warm_start_scale: float = 0.0
    """Share of action_accel weight active during warm start (0: off during warm start, 1: full from step 0)."""
    action_accel_ramp_steps: int = 20000
    """Env steps from the ramp's start to action_accel's full weight (0: at once)."""
    smoothness_on_mean_action: list[str] = ["legs"]
    """Agents whose action-smoothness terms (action_rate, action_accel, ankle_action_rate, the arms' near-goal action
    rate) are charged on the policy's deterministic mean action instead of the sampled one (smoothness.py: on the
    sampled action the exploration noise dominates them, 2 s^2 and 6 s^2 per dimension for the rate and the second
    difference). The learner hands the env each step's means (recurrent.RecurrentMAPPO.act); a step without them is
    charged on the sampled action. []: every agent on the sampled action."""
    policy_output_init_scale: dict[str, float] = {"arms": ARMS_OUTPUT_INIT_SCALE}
    """Per agent, its fresh actor's last layer at initialisation: the weights times this and the bias zeroed, so the
    actions start near 0 (scripts/skrl/train.py). Agents not listed keep skrl's initialisation."""
    policy_initial_std: dict[str, float] = {"arms": ARMS_INITIAL_STD}
    """Per agent, its fresh actor's action std at initialisation (scripts/skrl/train.py). Agents not listed start at
    the agent yaml's initial_log_std."""
    policy_log_std_bounds: dict[str, tuple[float, float]] = {"arms": (math.log(ARMS_MIN_STD), 0.0)}
    """Per agent, its log_std's [low, high] over the agent yaml's log_std_bounds (scripts/skrl/train.py)."""

    agent_action_terms: dict[str, list[str]] = AGENT_ACTION_TERMS
    agent_bodies: dict[str, list[str]] = {"legs": ["legs"], "arms": ["arms"]}
    """Per agent, the bodies (rewards' groups: legs, arms) whose rewards it gets, summed. One each here; the whole-body
    agent (whole_body_env_cfg.py) gets both."""
    warm_start_ramp_bodies: list[str] = []
    """Bodies whose reward (their terms, their fall and e-stop costs) counts in their agent's sum times the arm goals'
    ramp (ArmTargetsCommand.goal_ramp): 0 through the warm start, then 0 -> 1 with the arms' residual; 1 outside
    training. The whole-body agent's arms (whole_body_env_cfg.py): through the warm start its reward is the legs'
    alone, as the two-agent legs', whose share of the arms' reward is held back the same way
    (reward_share_ramp_agents). []: every body in full from the first step."""
    clip_actions: float = CLIP_ACTIONS
    finite_check_interval: int = 48
    """Policy steps between GPU->CPU action/reward finite checks (48 = once per rollout, avoiding 2 full CUDA syncs
    every step; 1 = every step for debugging; 0 = off)."""
    termination_penalty: float = -20.0
    """Added to both agents' rewards on a step that ends in a fall, after the floor at 0."""
    # soft limits as a share of the hard range, over the asset's 0.9: the knee and ankle pitch may use more of their
    # range before dof_pos_limits charges
    soft_joint_pos_limit_factors: dict[str, float] = {".*_knee_joint": 0.95, ".*_ankle_pitch_joint": 0.95}
    measured_joint_limits: bool = True
    """The joint position limits: GolemSysID's measured stops (assets/h1_2_joint_limits.yaml) written over the USD's at
    load (LocoManipMarlEnv._set_measured_joint_limits); False: the USD's. The target clip and the e-stop follow the
    measured stops either way (golem_safety.py)."""
    engine: str = "physx"
    """The physics engine, for the record and lab/engines.py's block: scripts/skrl/launch.py writes it from --engine."""
    one_friction: bool = True
    """Each shape, so each foot, has one friction, static = dynamic: its draw from events.physics_material's static range; False: PhysX also takes
    the dynamic draw, as until 2026-12-27 (MJWarp and Steel hold the static one alone either way)."""
    action_delay_range: tuple[int, int] | None = (1, 3)
    """ACTION_DELAY_RANGE_MS in physics steps (sync_physics_rate writes it for sim.dt): the steps each env's joint targets reach the robot late, drawn at each reset; None: on time."""
    action_delay_redraw_s: tuple[float, float] | None = None
    """s: each env's action delay is drawn anew within an episode too, after a time drawn uniformly from this range
    (e.g. (5.0, 25.0)) each time; None: only at each reset."""
    pelvis_pushes: bool = False
    """Pushes at the pelvis while training (mdp.pelvis_pushes: PELVIS_PUSHES), harder as the robots learn to stay up."""
    controller_stall_per_min: float = 0.0
    """Stalls of the controller's computer per robot and minute, once the warm start has ended (0: none). Through a stall of
    controller_stall_s a new joint target reaches the motors only every controller_stall_gap_s, both drawn per stall; the
    last ones stand in between."""
    controller_stall_s: tuple[float, float] = (0.1, 1.0)
    controller_stall_gap_s: tuple[float, float] = (0.02, 0.07)
    action_delay_warm_start_range: tuple[int, int] | None = (0, 0)
    """Physics-substep delay bounds during warm-start (ramped to action_delay_range via action_accel_scale); None: off."""
    legs_symmetry_loss_scale: float = 0.25
    """Weight of the left-right mirror equivariance loss on the legs actor (symmetry.py; 0: disabled)."""
    encoder_offset_rad: dict[str, float] | None = ENCODER_OFFSET_RAD
    """rad: each named joint's encoder offset, uniform +- per reset (joint name pattern -> range; joint_noise.py): the
    actors' joint_pos reads angle + offset and the joint settles at target - offset. None: none."""
    hip_roll_drive: HipRollDriveCfg = HipRollDriveCfg(
        enabled=True,
        rotor_inertia_range=(0.07, 0.14),
        stiffness_range=(1500.0, 2500.0),
        damping_range=(5.0, 20.0),
        warm_start_rigid=True,
    )
    """The hip rolls' series elasticity (hip_roll_drive.py, GOLEM sim's drive): the PD on a rotor sprung to the link,
    the encoders reading the rotor, each env's rotor inertia J ~ U(0.07, 0.14) kg m^2, spring k ~ U(1500, 2500) N m/rad,
    damper c ~ U(5, 20) N m s/rad or, in 20% of the envs, a rigid joint drawn at startup. Off from the command line with
    env.hip_roll_drive.enabled=false."""
    joint_coulomb_nm: dict[str, float] = JOINT_COULOMB_NM
    """N m per body joint (27 joints): 2026-12-16 mode-1 measured Coulomb friction (events.joint_friction,
    mdp/joint_friction.py). Supersedes the invalid 2026-12-15 mode-0 brake wrist coast-downs. {}: none."""
    joint_viscous_nms: dict[str, float] = JOINT_VISCOUS_NMS
    """N m s/rad per body joint: 2026-12-16 mode-1 passive viscous damping (0 on hip_roll, handled by SEA damper c)."""
    joint_friction_scale_range: tuple[float, float] | None = JOINT_FRICTION_SCALE_RANGE
    """Each env's and joint's Coulomb & viscous friction x U(this), drawn independently at startup; None: nominal."""
    gait_period: float = 0.7
    """s per full stride of the gait clock (mdp.leg_phase); the gait-cycle means of the tracking terms
    and the velocity command's metrics span one."""
    # "full": every link collides (assets/h1_2_colliders.py), for all training (Max, 2026-12-22). "old": the USD's own
    # colliders; a run from before then is rebuilt with them (run_files.run_colliders)
    colliders: str = "full"
    feet: str = "block"
    """The feet's collision shape, the same in every engine (lab/usd.py): "block", a flat one of the sole's outline, or "mesh", the USD's, as
    until 2026-12-27."""
    zero_cmd_eps: float = 0.03
    """The stand/walk gate: a command whose norm over (vx, vy, wz) is under this counts as standing (gait phase 0,
    both feet down)."""

    def sync_derived(self):
        """What follows from other fields, for their values after the command line's overrides (__post_init__ runs
        before them, so train.py and the env call this again): the physics-rate settings, the goal bonus per second,
        the joint targets' limits and the hip rolls' actuator group. An override of a field written here is lost:
        train.py refuses the run."""
        self.sync_physics_rate()
        self.rewards.arms.goal_reached.weight = self.goal_bonus / (self.decimation * self.sim.dt)
        # every joint target inside GOLEM's position e-stop range (written to the cfg so params/env.yaml records it)
        envelope = {name: list(bounds) for name, bounds in position_envelope(self.golem_estop).items()}
        self.actions.joint_pos.joint_limits = envelope
        self.actions.arm_pos.joint_limits = envelope
        # the arm goals' joint solve never past the target clip
        self.commands.arm_targets.solve_clip = envelope
        # the hip rolls in their own series-elastic actuator group (written to the cfg so params/env.yaml records it)
        robot = self.scene.robot
        robot.spawn.colliders, robot.spawn.feet = self.colliders, self.feet
        self.events.one_friction = EventTerm(func=one_friction, mode="startup") if self.one_friction else None
        self.events.pelvis_push = EventTerm(func=mdp.pelvis_pushes, mode="interval", interval_range_s=(0.0, 0.0),
                                            is_global_time=True, params=dict(PELVIS_PUSHES)) if self.pelvis_pushes else None
        self.curriculum.push_force = CurrTerm(func=mdp.push_force) if self.pelvis_pushes else None
        if self.one_joint_speed and not self.joint_vel_from_motion:
            raise ValueError("one_joint_speed is the encoders' speed: it needs joint_vel_from_motion")
        if self.hip_roll_drive.enabled:
            robot.actuators = with_hip_roll_drive(robot.actuators, self.hip_roll_drive, self.sim.dt)
        else:  # a variant that enables it, overridden off, gets the legs' group back
            robot.actuators = without_hip_roll_drive(robot.actuators)
        robot.actuators = with_implicit_fast_joints(robot.actuators, self.sim.dt)
        # 27-joint measured mode-1 passive friction (events.joint_friction): measured values, or none
        if not self.joint_coulomb_nm and not self.joint_viscous_nms:
            self.events.joint_friction = None
        elif self.events.joint_friction is not None:
            self.events.joint_friction.params.update(
                coulomb_nm=dict(self.joint_coulomb_nm),
                viscous_nms=dict(self.joint_viscous_nms),
                scale_range=None if self.joint_friction_scale_range is None else tuple(self.joint_friction_scale_range),
            )

    def sync_physics_rate(self):
        """The sensor periods and render interval for sim.dt and decimation."""
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = False  # our own motor models run, not Newton's (it has none like the hip rolls' drive)
        # contacts every physics step (the gait-phase terms read them), the IMU too: 0.0, as a period of sim.dt skips
        # every second step for long stretches of an episode (Isaac Lab adds up the time in float32)
        self.scene.contact_forces.update_period = 0.0
        self.scene.contact_forces.history_length = self.decimation  # the last policy step's substeps, no older
        self.scene.imu.update_period = 0.0
        # the action delays and the contact-force window from their times, in physics steps (100 Hz: (1, 3), (0, 0) and
        # 1; 500 Hz: (4, 14), (0, 2) and 3)
        if self.action_delay_range is not None:
            self.action_delay_range = tuple(int(round(1e-3 * ms / self.sim.dt)) for ms in ACTION_DELAY_RANGE_MS)
        if self.action_delay_warm_start_range is not None:
            self.action_delay_warm_start_range = tuple(
                int(round(1e-3 * ms / self.sim.dt)) for ms in ACTION_DELAY_WARM_START_RANGE_MS)
        self.rewards.legs.feet_contact_forces.params["window"] = max(
            1, min(self.decimation, int(round(CONTACT_FORCE_WINDOW_S / self.sim.dt))))
        # the self-contact sensors once per policy step: they are slow; a contact shorter than that can be missed
        for name in SELF_CONTACT_SENSOR_NAMES:
            sensor = getattr(self.scene, name)
            sensor.update_period = (self.decimation - 0.5) * self.sim.dt  # half a step of margin, see above
            sensor.history_length = 1

    def __post_init__(self):
        self.sync_derived()
        self.viewer.eye = (4.0, 4.0, 2.5)
        self.viewer.lookat = (0.0, 0.0, 1.0)
