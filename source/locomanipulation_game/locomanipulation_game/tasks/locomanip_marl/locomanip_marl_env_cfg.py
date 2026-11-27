"""Two agents, one H1-2: the legs walk on a velocity command as Unitree's sport mode does, the arms track a wrist pose
each. MAPPO via skrl.

At every command event an env gets navigation (a velocity command, a quarter of them zero, each wrist holding its rest
pose) or an arm goal (zero velocity, a wrist pose per arm fixed in the world at a standing height;
mdp.ArmTargetsCommand). The arm goals, and the arms' residual on their IK, ramp in once the robot walks like sport mode
(LocoManipMarlEnv._sport_gate); until then the IK alone holds the arms at rest. The policies see the arm command in the
pelvis frame, moved by the pelvis's motion as the robot's FAST-LIO odometry moves it; rewards score the world target,
with kernels that narrow as the errors fall.

The legs are paid for following the velocity command and the gait clock (each swing foot at sport mode's 6 cm lift,
the stance foot down, the leg joints' swing sport mode's), less the safety and smoothness costs, plus a small reward
for the feet, the knees and the pelvis height inside their bands (nothing outside): no alive, posture or hip terms.
Sport mode (assets/h1_2.py, docs/experiments/sportmode_ablations.md): its PD gains on every joint with action scales
matched to them, its command ranges (vx 0.55, vy 0.54 m/s, wz 0.97 rad/s), its 0.5 s command low-pass and 0.70 s
stride, stepping on any command over 0.03. The policy runs at 100 Hz
over 500 Hz physics with an explicit PD (the torque computed every physics step and clipped at the effort limit) and
0-20 ms of action delay. Joint targets are clipped inside GOLEM's position e-stop range and bounded by PD torque;
GOLEM's e-stops are checked and charged (golem_safety.py). Domain randomization: motor gains and strength, friction and
torso mass (all drawn at each reset), the torso IMU's bias, lag and noise as /lowstate reports it (lowstate_imu.py),
the joint encoders' offsets and noise (joint_noise.py); a third of the resets from the robot's pre-pose range
(mdp/prepose.py). Flat ground, no pushes. Episodes have drawn lengths (uniform, 90-300 s).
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
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from locomanipulation_game.assets.h1_2 import (
    ALL_JOINTS_NAMES,
    ANKLE_JOINT_NAMES,
    ARM_JOINT_NAMES,
    ARM_LINK_NAMES,
    ARMS_RESIDUAL_SCALE,
    COLLISION_LINK_NAMES,
    FINGER_LINK_NAMES,
    FOOT_LINK_NAMES,
    KNEE_LINK_NAMES,
    LEGS_ACTION_SCALE,
    LOWER_JOINT_NAMES,
    LOWER_LINK_NAMES,
    PELVIS_LINK_NAME,
    STANCE_KNEE_DISTANCE,
    STANCE_PELVIS_HEIGHT,
    TABLE_PELVIS_HEIGHT,
)

from . import mdp
from .golem_safety import GOLEM_TARGET_CLIP, GolemEstopCfg, position_envelope
from .joint_noise import ENCODER_OFFSET_RAD, JOINT_POS_NOISE, joint_vel_noise
from .lowstate_imu import LowstateImuCfg
from .scene_cfg import SELF_CONTACT_LINK_NAMES, SELF_CONTACT_SENSOR_NAMES, TerrainSceneCfg

LEFT_ARM_JOINT_NAMES = ARM_JOINT_NAMES[:7]
RIGHT_ARM_JOINT_NAMES = ARM_JOINT_NAMES[7:]
LEFT_EE_BODY = "left_wrist_yaw_link"
RIGHT_EE_BODY = "right_wrist_yaw_link"
ARM_COMMAND = "arm_targets"

# Each agent is charged for the self-contact pairs that include one of its links.
LEGS_OWN_LINKS = [PELVIS_LINK_NAME] + LOWER_LINK_NAMES
ARMS_OWN_LINKS = ARM_LINK_NAMES + FINGER_LINK_NAMES

LEGS_ACTION = "joint_pos"
ARMS_ACTION = "arm_pos"
# agent -> the action terms it drives. In possible_agents order the terms follow MarlActionsCfg's order: the env
# concatenates the agents' actions into the ActionManager's vector.
AGENT_ACTION_TERMS = {"legs": [LEGS_ACTION], "arms": [ARMS_ACTION]}

SIM_DT = 0.002            # physics 500 Hz, as ALMI-Open
DECIMATION = 5            # policy 100 Hz, as sport mode
# Each env's joint targets reach the robot this many physics substeps late (0-20 ms), drawn at every reset
ACTION_DELAY_RANGE = (0, 10)
# The arm goals' tables (ArmTargetsCommandCfg.table_file), built at the table stance (TABLE_PELVIS_HEIGHT)
ARM_TARGET_TABLE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                                                 "arm_target_tables_v3.pt"))
# Sport mode's leg-joint motion by gait phase and velocity (scripts/fit_sport_gait.py, the legs' sport_gait term)
SPORT_GAIT_REFERENCE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data",
                                                     "sport_gait_reference.npz"))
CLIP_ACTIONS = 10.0       # the env clamps every raw policy action to +-this
TORQUE_HEADROOM = 0.85    # targets ask for at most this share of a joint's effort limit (the e-stop trips at 0.9)
KNEE_VALGUS_MARGIN = 0.02  # m: each knee may sit this far inside its hip-ankle line before knee_valgus charges
# knee_distance's band (m): from the stance's distance less both knees' valgus margin, where knee_valgus would start
# charging, to 5 cm wider. Sport mode's own turns in place (18 clips, 45 s of the bags at 0.5-0.8 rad/s) keep their
# knees 0.281-0.376 m apart (p1-p99) and score 0.99 in it; the earlier band, exactly 0.3, scored them 0.60 and the
# stance 0.54, paying the knees to come together.
KNEE_DISTANCE_RANGE = (STANCE_KNEE_DISTANCE - 2.0 * KNEE_VALGUS_MARGIN, STANCE_KNEE_DISTANCE + 0.05)
# feet_distance's band (m): from sport mode's narrowest turns in place (0.285; the stance is 0.326) to its p95 at speed
FEET_DISTANCE_RANGE = (0.28, 0.45)
# base_height's band (m): the sport stance's pelvis height, 4 cm lower to 2 cm higher. Without it the legs crouched,
# the pelvis at 0.77 m and the knees at 1.86 rad by 200k steps (AlwaysStepBand_s42)
BASE_HEIGHT_RANGE = (STANCE_PELVIS_HEIGHT - 0.04, STANCE_PELVIS_HEIGHT + 0.02)
# knee_standing's band (rad) about the default knee angle, 0.697
KNEE_STANDING_OFFSET = 0.15
# target_near_bounds's margin (rad): the cost grows from this far inside a target bound
TARGET_BOUND_MARGIN = 0.05
# mdp.golem_limits: the measured joints are charged within GOLEM_POSITION_MARGIN (rad) of GOLEM's position e-stops,
# and for |dq| or the motor torque beyond GOLEM_RATE_MARGIN of its velocity or torque e-stop
GOLEM_POSITION_MARGIN = 0.03
# the knees get a wider one: deep squats pressed the right knee past its 2.19 rad e-stop
GOLEM_KNEE_POSITION_MARGIN = 0.08
# and the ankle rolls: an earlier policy was e-stopped on the robot turning in place, its right ankle roll pushed by
# the robot's weight 21 mm past a target at the clip. Charged from 0.06 rad inside, targets clipped 0.04 inside.
GOLEM_ANKLE_ROLL_POSITION_MARGIN = 0.06
GOLEM_ANKLE_ROLL_TARGET_MARGIN = 0.04
GOLEM_RATE_MARGIN = 0.8
# The arm-goal kernel curriculum (ArmTargetsCommand._judge_kernels): the fine wrist-position and the wrist-rotation
# kernels' stds per stage, narrowed as the arm goals' errors fall.
FINE_POS_STDS = (0.10, 0.07, 0.05, 0.035, 0.025, 0.018, 0.012)  # m
ROT_STDS = (0.5, 0.4, 0.3, 0.22, 0.16, 0.12, 0.08)               # rad
# The torso IMU as /lowstate reports it (scene.imu at imu_link; lowstate_imu.py, LocoManipMarlEnvCfg.lowstate_imu).
# Its gyro is low-passed at this cutoff, as GOLEM's deploy low-passes its IMU's gyro (export.yaml imu.gyro_lowpass_hz)
GYRO_LOWPASS_HZ = 8.0
# The joint velocities /lowstate reports for these joints come through the motor drivers' 2nd-order Butterworth
# low-pass at about this cutoff (~12 ms late), the ankles' and arms' unfiltered: measured against the derivative of the
# reported angle 0.98/-9 deg at 2 Hz, 0.92/-40 at 10, 0.75/-84 at 20, 0.22/-153 at 40 (2026-11-24 bags; the same
# under sport mode). The actors observe them so (imu_filter.GyroLowpass per physics substep, mdp.joint_vel_rel_reported).
# Since 2026-11-24: Coop300k_s42 @ 150k used hip-roll velocity as damping, which this lag turned into a 20 Hz ring
JOINT_VEL_LOWPASS_HZ = 21.0
JOINT_VEL_LOWPASS_JOINTS = [".*_hip_(yaw|pitch|roll)_joint", ".*_knee_joint", "torso_joint"]
# The velocity-tracking kernel curriculum (ModalVelocityCommand._judge_kernels): stage 0 is unitree_rl_gym's std 0.5,
# under which standing still against a 0.4 m/s command keeps 53% of the linear reward; narrowed as the errors fall.
LIN_VEL_STDS = (0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1)  # m/s
# the yaw kernel starts wide, so the gait's twist still leaves it a slope
ANG_VEL_STDS = (1.5, 1.0, 0.7, 0.5, 0.4, 0.3, 0.2)  # rad/s
# knee_valgus's bodies: hip, knee, ankle per leg, left then right
VALGUS_LINK_NAMES = [f"{side}_{link}_link" for side in ("left", "right") for link in ("hip_roll", "knee", "ankle_pitch")]
# The pre-pose resets (MarlEventCfg.prepose, mdp/prepose.py): their share, and each joint group's offset from the
# default pose (rad). Against the robot's pre-pose on 2026-11-20: hung, errors up to 0.12 (elbows +0.08, wrist pitch
# +0.075); lowered onto its feet under the hoist, ankle pitches -0.17 / -0.21, max error 0.215, torso 5 deg forward
PREPOSE_PROB = 1.0 / 3.0
PREPOSE_JOINT_RANGES = {
    ".*_ankle_pitch_joint": (-0.3, 0.15), ".*_ankle_roll_joint": (-0.1, 0.1), ".*_knee_joint": (-0.1, 0.2),
    ".*_hip_.*_joint": (-0.1, 0.1), "torso_joint": (-0.05, 0.05), ".*_(shoulder_.*|elbow)_joint": (-0.15, 0.15),
    ".*_wrist_.*_joint": (-0.15, 0.15)}
# The engage (2026-11-22): over its first ENGAGE_BLEND_S every episode's leg targets blend from the held one to the
# policy's, as lmg_deploy does at the engage (mdp.BoundedJointPositionAction); in the first ENGAGE_WINDOW_S after a
# pre-pose reset the policy's own targets earn engage_smooth for changing little. From a sagged pose LegsDeploy200k_s42
# and LegsFastEnv60k_s42 moved their mean targets 0.045-0.058 rad per joint per step in the first 0.5 s. The sampled
# targets' exploration noise (legs std ~0.5, scales 0.125-0.25) alone moves them ~0.14 rad per joint per step, a sum of
# squares ~0.26 over the 12 joints: at std ENGAGE_SMOOTH_STD it keeps ~60% of the kernel, which is then nearly linear
# in the mean's squared change, ~18x action_rate's charge on it during the window. Both off by default since 2026-11-24
# (ENGAGE_BLEND_S 0, engage_smooth 0): with them on, LegsSmoothOnly60k_s42 and LegsBlendOnly60k_s42 failed the engage
# grid, while LegsFastEnv60k_s42, trained without either, engaged well on the robot (2026-11-23)
ENGAGE_BLEND_S = 0.0
ENGAGE_WINDOW_S = 1.0
ENGAGE_SMOOTH_STD = 0.7
# The legs' targets through a one-pole low-pass at this cutoff (Hz) before their bounds (mdp.BoundedJointPositionAction;
# lmg_deploy's leg_action_lowpass_hz): 0.99 of the 1.4 Hz stride passes (8 deg lag), 0.40 at 20 Hz (35 deg). Since
# 2026-11-24: Coop300k_s42 @ 150k dithered its leg targets on the robot (hip roll 0.10-0.12 rad per step, 36-38% of the
# steps reversing, FastEnv60k 0.04 and 22%), which locked into a 20 Hz hip-roll loop the sim plants don't have.
# 0 (off) since 2026-11-26: at 8 Hz the legs never learn to step (AblLowpass60k_s42, only this on over Coop300k_s42's
# recipe: swing-height reward flat at 0.19 from 25k to 60k steps, cos 0.13; Coop300k_s42 1.58 and 0.79 by 60k)
LEGS_TARGET_LOWPASS_HZ = 0.0
# the motors' gain and strength draws (mdp.randomize_actuator_scales)
# The real ankles give about 0.2 rad under 13-17 Nm at kp 80 through their parallel linkage (2026-11-20's pre-pose):
# softer than the MJCF's, so their gains are drawn wider and lower than the rest's
ACTUATOR_SCALES = {"joint_gain_ranges": {".*_ankle_.*_joint": (0.5, 1.2)}, "gain_range": (0.8, 1.2), "strength_range": (0.85, 1.15)}


@configclass
class MarlCommandsCfg:
    # first: arm_targets zeroes and resamples it
    base_velocity = mdp.ModalVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),  # in training the navigation events resample it (nav_time_range)
        rel_standing_envs=0.25,  # so standing still under the stand/walk gate is learned as well as stepping
        heading_command=False,  # a yaw rate, like a joystick
        debug_vis=True,
        # sport mode's full stick
        ranges=mdp.ModalVelocityCommandCfg.Ranges(lin_vel_x=(-0.55, 0.55), lin_vel_y=(-0.54, 0.54),
                                                  ang_vel_z=(-0.97, 0.97)),
        arm_command_name=ARM_COMMAND,
        # uniform sampling almost never draws a turn in place or a pure sideways walk (of the moving commands, 20% turn
        # in place, 20% walk sideways, 20% in Nav2's box, 40% uniform over the full ranges)
        pure_turn_prob=0.2,
        pure_lateral_prob=0.2,
        # 20% of the moving commands in Nav2's box, and 30% of the resamples after a walk a 10-20 s stop (since
        # 2026-11-24: after its walks on the robot Coop300k_s42 @ 150k rocked heel to toe and stood 57-76% on the
        # right knee)
        nav2_walk_prob=0.2,
        stop_after_walk_prob=0.3,
        lin_vel_stds=LIN_VEL_STDS,
        ang_vel_stds=ANG_VEL_STDS,
    )
    arm_targets = mdp.ArmTargetsCommandCfg(
        asset_name="robot",
        velocity_command_name="base_velocity",
        body_names=[LEFT_EE_BODY, RIGHT_EE_BODY],
        joint_names=[LEFT_ARM_JOINT_NAMES, RIGHT_ARM_JOINT_NAMES],
        collision_body_names=[
            ["left_(shoulder|elbow|wrist)_.*", "lg_.*"],
            ["right_(shoulder|elbow|wrist)_.*", "rg_.*"],
        ],
        standing_height=TABLE_PELVIS_HEIGHT,
        resampling_time_range=(4.0, 4.0),
        # standing goals only: the depth curriculum stays at level 0 (no crouch goals), so the pelvis-height band holds
        fine_pos_stds=FINE_POS_STDS,
        rot_stds=ROT_STDS,
        table_file=ARM_TARGET_TABLE,
        debug_vis=True,
    )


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
        engage_blend_s=ENGAGE_BLEND_S,
        target_lowpass_hz=LEGS_TARGET_LOWPASS_HZ,
    )
    arm_pos = mdp.IKResidualArmActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINT_NAMES,
        scale=ARMS_RESIDUAL_SCALE,
        use_default_offset=False,
        preserve_order=True,
        body_names=[LEFT_EE_BODY, RIGHT_EE_BODY],
        arm_joint_names=[LEFT_ARM_JOINT_NAMES, RIGHT_ARM_JOINT_NAMES],
        command_name=ARM_COMMAND,
        residual_cutoff_hz=3.0,
        residual_ramp=True,  # the IK alone until the warm start ends, then the residual ramps in with the arm goals
        target_margin=-GOLEM_TARGET_CLIP,
        torque_headroom=TORQUE_HEADROOM,
    )


def _joints(func, noise=None) -> ObsTerm:
    return ObsTerm(
        func=func,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ALL_JOINTS_NAMES, preserve_order=True)},
        noise=noise,
    )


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
        arm_goal = ObsTerm(func=mdp.arm_goal_active, params={"command_name": ARM_COMMAND})
        ee_targets = ObsTerm(func=mdp.arm_targets_in_root_xyzw, params={"command_name": ARM_COMMAND})
        # the joint encoders as /lowstate reports them (joint_noise.py): the angles with each reset's encoder offsets
        # and a little noise, the speeds with noise that grows with the speed
        joint_pos = _joints(mdp.joint_pos_rel_measured, Unoise(n_min=-JOINT_POS_NOISE, n_max=JOINT_POS_NOISE))
        joint_vel = _joints(mdp.joint_vel_rel_reported, joint_vel_noise(ALL_JOINTS_NAMES))
        gait_phase = ObsTerm(func=mdp.gait_phase_sin, params={"command_name": "base_velocity"})
        # with the sin, each leg's phase without ambiguity (the legs' sins alone are negatives of each other)
        gait_phase_cos = ObsTerm(func=mdp.gait_phase_cos, params={"command_name": "base_velocity"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class LegsCfg(ProprioCfg):
        actions = ObsTerm(func=mdp.applied_action, params={"action_name": LEGS_ACTION})

    @configclass
    class ArmsCfg(ProprioCfg):
        actions = ObsTerm(func=mdp.applied_action, params={"action_name": ARMS_ACTION})
        wrist_poses = ObsTerm(func=mdp.body_pose_in_root_xyzw, params={"asset_cfg": _WRISTS},
                              noise=Unoise(n_min=-0.005, n_max=0.005))
        wrist_errors = ObsTerm(func=mdp.arm_target_error_in_root, params={"command_name": ARM_COMMAND},
                               noise=Unoise(n_min=-0.005, n_max=0.005))

    @configclass
    class CriticCfg(ObsGroup):
        """The env state both critics see: the actors' observations once each, as the true quantities (the pelvis's
        velocities and gravity for the torso IMU's readings, the true arm targets for the believed ones), no noise."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        arm_goal = ObsTerm(func=mdp.arm_goal_active, params={"command_name": ARM_COMMAND})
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
_FEET = SceneEntityCfg("robot", body_names=FOOT_LINK_NAMES)
_LEGS = SceneEntityCfg("robot", joint_names=LOWER_JOINT_NAMES)


def _golem(joint_names: list[str], quantity: str, weight: float, margin: float = 0.0,
           joint_margins: dict[str, float] | None = None) -> RewTerm:
    """mdp.golem_limits on joint_names (the agent's own joints)."""
    return RewTerm(func=mdp.golem_limits, weight=weight, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=joint_names, preserve_order=True),
        "quantity": quantity, "margin": margin, "joint_margins": joint_margins})


@configclass
class LegsRewardsCfg:
    """The legs' reward: unitree_rl_gym's H1-2 tracking (per step, on the gait-cycle mean velocity, kernels narrowed by
    the command's curriculum, at twice its weights) and the gait: ALMI-Open's gait clock, each swing foot lifted to
    sport mode's 6 cm sine reference over its 0.70 s stride and the leg joints' swing sport mode's (sport_gait; on
    foot height alone the policy reached 6 cm with the thigh vertical, the shin folded back and the toes down). A small
    reward for the feet, the knees and the pelvis height inside their bands, nothing outside. Then the costs: a steady
    torso, effort and smoothness, GOLEM's limits, joint limits, contact forces, self-contact, knee valgus and the yaw
    rate during arm goals. No alive, posture, hip or drift terms. Weights are per second (the manager multiplies by
    dt)."""

    # --- task
    track_lin_vel_xy = RewTerm(func=mdp.track_velocity_cycle_exp, weight=2.0,
                               params={"command_name": "base_velocity", "component": "lin_xy"})
    track_ang_vel_z = RewTerm(func=mdp.track_velocity_cycle_exp, weight=1.5,
                              params={"command_name": "base_velocity", "component": "ang_z"})
    # --- torso: sport mode's is steady (roll/pitch sd 0.83/0.75 deg while stepping). orientation -30 since 2026-11-23
    # (was -3: ALMI-Open's -0.25 charged a 3.4 deg sway about 0.001 per second; at -10 the first sport-mode run fell in
    # 40% of its episodes at 24k steps' worth of time, against 11% before). At -3 a 5.8 deg lean cost 0.03 per second and
    # LegsFastEnv60k_s42 stood wherever the plant left it: on the robot (2026-11-23 bags) back 3.4 and 5.8 deg after two
    # engages, tipping back to 10 deg as the walking stopped; in the MuJoCo engage grid -3 to -8 deg (RoboCasa) and
    # +3 to +4 (Isaac's MJCF). At -30 a 5 deg lean costs 0.23 per second, 8 deg 0.58
    lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.2)
    # standing (the stand/walk gate), the torso's pitch and roll rate once more, on top of ang_vel_xy: at -5 a 0.9 Hz
    # rock of +-2 deg (rate rms ~0.14 rad/s) costs 0.1 per second, ang_vel_xy 0.004. Since 2026-11-24: after a walk
    # Coop300k_s42 @ 150k rocked heel to toe at ~0.9 Hz on the robot and in MuJoCo (ankle-pitch targets +-0.9 rad)
    ang_vel_xy_standing = RewTerm(func=mdp.ang_vel_xy_standing_l2, weight=-5.0,
                                  params={"command_name": "base_velocity"})
    orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-30.0)
    # --- gait
    # each swing foot at the 6 cm sine reference: at most 0.57 per second at weight 1 (two feet, 45% of the stride
    # each, the lift-share weighting's mean 0.64), 0.15 of that for dragged feet. At 4.0 (2.3/s) the tracking's 2.1/s
    # for shuffling won and the feet stayed down (StepWalk_s42); at 12.0 (a full lift 6.9/s, twice the tracking's
    # maximum) the rear foot lifted in place and the stance staggered (LegsOnly_s42); at 8.0 a full lift pays 4.6/s
    feet_swing_height_tracking = RewTerm(func=mdp.feet_swing_height_tracking_exp, weight=8.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_LINK_NAMES, preserve_order=True),
        "rest_height": 0.045,  # the ankle's standing height
        "lift_height": 0.06,
        "command_name": "base_velocity",
        "above_ground": True,
        "std": 0.03,
        "loose_std": 0.1,
        "loose_weight": 0.0,  # the looser kernel's share: off at this lift height
    })
    # each foot's contact at the clock's stance or swing: at most 2 per second at weight 1, 1.1 with both feet down
    contact = RewTerm(func=mdp.contact_matches_phase, weight=0.5,
                      params={"sensor_cfg": _FEET_CONTACT, "command_name": "base_velocity"})
    # sport mode's swing (the bags' fit, less its cycle mean) at the gait phase and command, outside arm goals; its std
    # narrows 0.3 -> 0.17 rad over the first 96k steps. Without it no policy turned on its mean action (turn ratio
    # -0.03 at 20k steps; 0.23 with it); narrowed to 0.1 its pay fell to a third and the stride stopped stepping
    # through (LegsOnly_s42)
    sport_gait = RewTerm(func=mdp.sport_gait_exp, weight=1.5, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=LOWER_JOINT_NAMES, preserve_order=True),
        "command_name": "base_velocity", "arm_command_name": ARM_COMMAND, "std": 0.3, "std_end": 0.17,
        "std_steps": 96000, "reference_file": SPORT_GAIT_REFERENCE})
    # walking forward or backward, each foot ahead of the other by 5 cm once a cycle (step-through, not step-to): at
    # most 1 per second. sport_gait's swing left the feet's fore-aft centre free, and LegsSport_s42 walked with the
    # left foot always ahead
    feet_pass = RewTerm(func=mdp.feet_pass_cycle, weight=1.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_LINK_NAMES, preserve_order=True),
        "command_name": "base_velocity", "target": 0.05, "min_speed": 0.15})
    # --- the stance: 1 inside each band, 0.37 at 1 cm out, 0.05 at 3 cm (the distances horizontal, stride included).
    # Without the feet and knee bands the stance widened unchecked, the feet 1.31 m apart standing by 200k steps
    # (AlwaysStep200k_s42); sport mode's bags score 0.96-0.99 in them
    feet_distance = RewTerm(func=mdp.body_pair_distance_band, weight=0.5, params={
        "asset_cfg": _FEET, "min_dist": FEET_DISTANCE_RANGE[0], "max_dist": FEET_DISTANCE_RANGE[1]})
    knee_distance = RewTerm(func=mdp.body_pair_distance_band, weight=0.5, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=KNEE_LINK_NAMES), "min_dist": KNEE_DISTANCE_RANGE[0],
        "max_dist": KNEE_DISTANCE_RANGE[1]})
    base_height = RewTerm(func=mdp.base_height_band, weight=0.5, params={
        "min_height": BASE_HEIGHT_RANGE[0], "max_height": BASE_HEIGHT_RANGE[1]})
    # standing, the knees within KNEE_STANDING_OFFSET of the default pose: at most 1 per second. Without the height
    # band LegsEnergyDefault200k_s43 stood with knees at 1.46-1.61 rad (default 0.70); with it, LegsObs200k_s42 0.90
    knee_standing = RewTerm(func=mdp.joint_offset_band, weight=1.0, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*_knee_joint"), "max_offset": KNEE_STANDING_OFFSET,
        "command_name": "base_velocity"})
    # --- effort and smoothness. The rate terms are on raw actions: x4 for 100 Hz (a smooth trajectory's per-step
    # change halves) and x the mean squared ratio of the matched scales to the earlier ones (0.62), so a joint-target
    # change costs what it did
    torques = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5, params={"asset_cfg": _LEGS})
    dof_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-3, params={"asset_cfg": _LEGS})
    dof_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": _LEGS})
    # x4 since 2026-11-20 (was -0.025): the real loop amplified the targets' step-to-step changes ~2.5x over MuJoCo
    # (LegsEnergyDefault200k_s43's engage, 0.18 rad per step), so the trained ones must be that much tamer
    action_rate = RewTerm(func=mdp.action_term_rate_l2, weight=-0.1, params={"action_name": LEGS_ACTION})
    # the raw actions' second difference, |a_t - 2 a_t-1 + a_t-2|^2 (0 for the first two steps of an episode): a
    # reversal. Against action_rate's charge it costs 20 Hz content ~180x more than the 1.4 Hz stride's. Since
    # 2026-11-24 (LEGS_TARGET_LOWPASS_HZ): Coop300k_s42 reversed its targets on 36-38% of the robot's steps
    action_accel = RewTerm(func=mdp.action_term_accel_l2, weight=-0.1, params={"action_name": LEGS_ACTION})
    # the engage from the pre-pose (ENGAGE_SMOOTH_STD): at most 40 over its first second at weight 40, ~24 of it under
    # the noise; off by default (ENGAGE_BLEND_S)
    engage_smooth = RewTerm(func=mdp.engage_target_smooth_exp, weight=0.0, params={
        "action_name": LEGS_ACTION, "window_s": ENGAGE_WINDOW_S, "std": ENGAGE_SMOOTH_STD})
    ankle_torque = RewTerm(func=mdp.joint_torques_l2, weight=-5.0e-5,
                           params={"asset_cfg": SceneEntityCfg("robot", joint_names=ANKLE_JOINT_NAMES)})
    ankle_action_rate = RewTerm(func=mdp.ankle_action_rate_l2, weight=-0.05,
                                params={"asset_cfg": SceneEntityCfg("robot", joint_names=ANKLE_JOINT_NAMES)})
    # the legs' mechanical power (W); off by default, a run turns it on (env.rewards.legs.energy.weight=-1e-3: about
    # the torque term's size at 100-150 W of walking)
    energy = RewTerm(func=mdp.joint_power_l1, weight=0.0, params={"asset_cfg": _LEGS})
    # --- safety
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0, params={"asset_cfg": _LEGS})
    # the targets off their bounds (GOLEM's e-stop range): 1 per joint at a bound, falling to 0 TARGET_BOUND_MARGIN in,
    # the ankle rolls x3. LegsEnergyDefault200k_s43 rested its ankle roll targets on their +-0.22 rad bound 47% of its
    # real engage (96-99% in MuJoCo); golem_limits, on the measured joints, and action_beyond_clip didn't stop it
    target_near_bounds = RewTerm(func=mdp.target_near_bounds, weight=-1.0, params={
        "action_name": LEGS_ACTION, "margin": TARGET_BOUND_MARGIN, "joint_weights": {".*_ankle_roll_joint": 3.0}})
    feet_contact_forces = RewTerm(func=mdp.feet_contact_forces, weight=-0.01,
                                  params={"sensor_cfg": _FEET_CONTACT, "max_force": 1400.0, "window": 3})
    self_collision = RewTerm(func=mdp.self_contacts_involving, weight=-1.0,
                             params={**_SELF_CONTACT_PARAMS, "own_links": LEGS_OWN_LINKS})
    action_beyond_clip = RewTerm(func=mdp.action_beyond_clip, weight=-0.02,
                                 params={"agent": "legs", "action_name": LEGS_ACTION, "clip": CLIP_ACTIONS})
    knee_valgus = RewTerm(func=mdp.knee_valgus, weight=-10.0, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=VALGUS_LINK_NAMES, preserve_order=True),
        "margin": KNEE_VALGUS_MARGIN})
    golem_position = _golem(LOWER_JOINT_NAMES, "position", -40.0, GOLEM_POSITION_MARGIN,
                            {".*_knee_joint": GOLEM_KNEE_POSITION_MARGIN,
                             ".*_ankle_roll_joint": GOLEM_ANKLE_ROLL_POSITION_MARGIN})
    golem_velocity = _golem(LOWER_JOINT_NAMES, "velocity", -10.0, GOLEM_RATE_MARGIN)
    golem_torque = _golem(LOWER_JOINT_NAMES, "torque", -10.0, GOLEM_RATE_MARGIN)
    # --- arm goals: turning moves the world-fixed targets in the pelvis frame
    arm_goal_yaw_rate = RewTerm(func=mdp.yaw_rate_l2_during_arm_goal, weight=-1.0,
                                params={"arm_command_name": ARM_COMMAND})


def _arm_tracking_annealed(arm: int, func) -> RewTerm:
    """A tracking term whose std the arm command's kernel curriculum sets (FINE_POS_STDS, ROT_STDS)."""
    return RewTerm(func=func, weight=1.0, params={"command_name": ARM_COMMAND, "arm": arm})


def _arm_tracking(arm: int, func, std: float) -> RewTerm:
    return RewTerm(func=func, weight=1.0, params={"command_name": ARM_COMMAND, "arm": arm, "std": std})


def _arm_joints(func, weight: float) -> RewTerm:
    return RewTerm(func=func, weight=weight, params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES)})


@configclass
class ArmsRewardsCfg:
    # exp kernels: the per-step total stays positive. The coarse position kernel is fixed (a slope from afar); the fine
    # position and the rotation kernels narrow with the arm command's kernel curriculum.
    left_ee_pos = _arm_tracking(0, mdp.arm_target_pos_exp, 0.25)
    left_ee_pos_fine = _arm_tracking_annealed(0, mdp.arm_target_pos_exp_annealed)
    left_ee_quat = _arm_tracking_annealed(0, mdp.arm_target_quat_exp_annealed)
    right_ee_pos = _arm_tracking(1, mdp.arm_target_pos_exp, 0.25)
    right_ee_pos_fine = _arm_tracking_annealed(1, mdp.arm_target_pos_exp_annealed)
    right_ee_quat = _arm_tracking_annealed(1, mdp.arm_target_quat_exp_annealed)
    # cfg.goal_bonus per goal: sync_derived sets the per-second weight
    goal_reached = RewTerm(func=mdp.arm_goal_reached, weight=1.0, params={"command_name": ARM_COMMAND})
    alive = RewTerm(func=mdp.is_alive, weight=0.15)
    arm_goal_yaw_rate = RewTerm(
        func=mdp.yaw_rate_l2_during_arm_goal, weight=-2.0, params={"arm_command_name": ARM_COMMAND}
    )
    # speed and effort as shares of GOLEM's velocity and torque e-stops, squared; then the measured arms near them
    effort = _golem(ARM_JOINT_NAMES, "torque_l2", -1.0)
    speed = _golem(ARM_JOINT_NAMES, "velocity_l2", -2.0)
    golem_position = _golem(ARM_JOINT_NAMES, "position", -20.0, GOLEM_POSITION_MARGIN)
    golem_velocity = _golem(ARM_JOINT_NAMES, "velocity", -10.0, GOLEM_RATE_MARGIN)
    golem_torque = _golem(ARM_JOINT_NAMES, "torque", -10.0, GOLEM_RATE_MARGIN)
    dof_acc = _arm_joints(mdp.joint_acc_l2, -2.5e-7)
    # the residual's and the arm targets' rates, against reach jitter: -0.1 and -20 at 50 Hz halved the settled
    # wrists' jitter. The residual's -0.2 at 100 Hz: noise (an untrained policy's actions) costs the same per step
    # at any rate, a smooth motion 4x less per step; -0.89 (x4, x2.2 for the matched scales) charged the arms'
    # exploration about 8 per second, their reward sat on its floor of 0, and they never learned to hold the rest pose
    action_rate = RewTerm(func=mdp.action_term_rate_l2, weight=-0.2, params={"action_name": ARMS_ACTION})
    target_rate = RewTerm(func=mdp.arm_joint_target_rate_l2, weight=-80.0, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINT_NAMES, preserve_order=True),
        "arm_command_name": ARM_COMMAND})
    dof_pos_limits = _arm_joints(mdp.joint_pos_limits, -5.0)
    self_collision = RewTerm(
        func=mdp.self_contacts_involving, weight=-1.0, params={**_SELF_CONTACT_PARAMS, "own_links": ARMS_OWN_LINKS}
    )


@configclass
class MarlRewardsCfg:
    legs: LegsRewardsCfg = LegsRewardsCfg()
    arms: ArmsRewardsCfg = ArmsRewardsCfg()


@configclass
class MarlEventCfg:
    # friction (ALMI-Open's range) and torso mass, drawn once per env at startup (both uniform: the friction from 64
    # buckets evenly over its range, the mass added uniformly). Drawn at each reset until 2026-11-22, they were ~25 ms
    # of a 143 ms step at 4096 envs: PhysX's mass and material buffers are written and read through the CPU
    physics_material = EventTerm(func=mdp.randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
        "static_friction_range": (0.1, 1.25),
        "dynamic_friction_range": (0.1, 1.25),
        "restitution_range": (0.0, 0.0),
        "num_buckets": 64,
        "make_consistent": True,  # dynamic <= static
    })
    # from the default mass at every draw (Isaac Lab's term), so the additions don't accumulate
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
        "asset_cfg": SceneEntityCfg("robot", joint_names=LOWER_JOINT_NAMES + ARM_JOINT_NAMES, preserve_order=True),
        "position_range": (-0.05, 0.05), "velocity_range": (-0.1, 0.1)})
    # a share of the resets (PREPOSE_PROB) redrawn from the states lmg_deploy hands the real robot to the policy in:
    # its pre-pose, settled or not, on the floor, sagged under a hoist or hung from it (mdp/prepose.py). After
    # reset_base and reset_joints, whose draws it overrides; every task inherits it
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


@configclass
class MarlTerminationsCfg:
    # each episode's own drawn length (episode_length_range_s)
    time_out = DoneTerm(func=mdp.episode_limit_reached, time_out=True)
    # unitree_rl_gym's: pelvis contact, |roll| > 0.8 or |pitch| > 1.0 rad
    fell = DoneTerm(func=mdp.pelvis_contact_or_tilt, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names="pelvis"), "max_roll": 0.8, "max_pitch": 1.0})
    terrain_out_of_bounds = DoneTerm(func=mdp.terrain_out_of_bounds, params={"distance_buffer": 3.0}, time_out=True)
    golem_estop = DoneTerm(func=mdp.golem_estop)


@configclass
class MarlCurriculumCfg:
    # these two only log: the kernel stages move in the command terms. Flat ground, no pushes: no curriculum on them
    arm_kernels = CurrTerm(func=mdp.arm_kernels, params={"command_name": ARM_COMMAND})
    velocity_kernels = CurrTerm(func=mdp.velocity_kernels, params={"command_name": "base_velocity"})


@configclass
class LocoManipMarlEnvCfg(DirectMARLEnvCfg):
    decimation = DECIMATION
    episode_length_s = 300.0
    """s: the longest episode; each one's length is drawn (episode_length_range_s)."""
    possible_agents = ["legs", "arms"]
    # placeholders: the env sets all three from the managers
    action_spaces = {"legs": 12, "arms": 14}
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
    # GOLEM's e-stops. Every joint target is clipped 0.02 rad inside GOLEM's edges (the ankle rolls 0.04); trips are
    # logged under Safety/ and cost the agent whose joint tripped (the torso: both) golem_estop_penalty on the trip's
    # first step, without ending the episode (ending it stalled training: most episodes ended on a trip)
    golem_estop: GolemEstopCfg = GolemEstopCfg(
        position_margin=0.02,
        joint_position_margins={".*_ankle_roll_joint": (GOLEM_ANKLE_ROLL_TARGET_MARGIN, GOLEM_ANKLE_ROLL_TARGET_MARGIN)},
    )
    golem_estop_penalty: float = -1.0
    gyro_lowpass_hz: float = GYRO_LOWPASS_HZ
    """Hz: the policy's gyro low-pass (imu_filter.GyroLowpass, as lmg_deploy filters its IMU's gyro)."""
    joint_vel_lowpass_hz: float = JOINT_VEL_LOWPASS_HZ
    """Hz: the motor drivers' low-pass on the reported velocity of joint_vel_lowpass_joints (JOINT_VEL_LOWPASS_HZ;
    mdp.joint_vel_rel_reported); 0: none."""
    joint_vel_lowpass_joints: list[str] = JOINT_VEL_LOWPASS_JOINTS
    """Joint name patterns whose reported velocity is low-passed."""
    lowstate_imu: LowstateImuCfg = LowstateImuCfg()
    """The torso IMU's per-reset bias, noise, lag and vibration draws (lowstate_imu.py)."""

    episode_length_range_s: tuple[float, float] | None = (90.0, 300.0)
    """s: each episode's length is drawn at its reset uniformly from this range, at most episode_length_s
    (LocoManipMarlEnv.episode_limit). None: every episode episode_length_s."""

    # -- training
    training: bool = True
    """Training: the warm start holds the arm goals and the arms' residual back until the robot walks, and the
    curriculum state is saved under <log_dir>/curriculum. False (evaluation): both from the start."""
    state_checkpoint_path: str | None = None
    """A saved curriculum state to start from (the scripts fill it in from an skrl checkpoint)."""
    state_save_every: int = 9600
    """Policy steps between curriculum-state saves. scripts/skrl/train.py sets it to the run's skrl checkpoint
    interval: a checkpoint evaluated with another step's curriculum state is not the policy that was trained."""
    goal_bonus: float = 5.0
    """Paid once per reached arm goal (sync_derived sets rewards.arms.goal_reached's per-second weight from it)."""
    # While training, every task is navigation and the arms' residual is off until the robot walks well enough: the
    # sport-mode metrics on training's own navigation (ModalVelocityCommand.sport_metrics, sampled actions) within
    # these thresholds, warm_start_sport_checks checks in a row warm_start_sport_every steps apart; or at
    # warm_start_deadline_steps (0: none). The falls per minute over the ending episodes (exponential means,
    # warm_start_episode_decay per episode) and the speed and turn ratios are checked only when set. Then the arm goals
    # and the arms' residual ramp in. <log_dir>/warm_start_gate.yaml overrides any warm_start_* field while training
    # (LocoManipMarlEnv._read_gate_overrides).
    warm_start_max_falls_per_min: float | None = None
    warm_start_episode_decay: float = 0.999
    warm_start_min_turn_sense: float = 0.9
    warm_start_speed_ratio_range: tuple[float, float] | None = None
    warm_start_turn_ratio_range: tuple[float, float] | None = None
    warm_start_min_sport_cos: float = 0.8
    warm_start_max_ang_err: float = 0.15
    warm_start_max_lin_err: float = 0.2
    warm_start_sport_every: int = 100
    warm_start_sport_checks: int = 3
    warm_start_deadline_steps: int = 0
    # The legs' action_accel penalty (a reversal of the leg actions) ramps in once the robot walks: from 0 until the
    # sport-mode gate above passes (its thresholds, warm_start_sport_checks checks in a row; checked whether or not the
    # warm start is on) or at action_accel_start_deadline_steps, whichever comes first, then linearly to its full
    # weight over action_accel_ramp_steps. At its full weight from the start it held SmoothCoop300k_s42 in a shuffle
    # (both feet down 86%, cos 0.06 at 50k): it cost more than the swing reward a first step earns.
    action_accel_start_deadline_steps: int = 60000
    """Env steps: the action_accel ramp starts here at the latest (0: at the start, the full weight at once)."""
    action_accel_ramp_steps: int = 20000
    """Env steps from the ramp's start to action_accel's full weight (0: at once)."""
    policy_output_init_scale: dict[str, float] = {}
    """Per agent, its fresh actor's last layer at initialisation: the weights times this and the bias zeroed, so the
    actions start near 0 (scripts/skrl/train.py, before any checkpoint loads over them). Agents not listed keep skrl's
    initialisation."""
    policy_initial_std: dict[str, float] = {}
    """Per agent, its fresh actor's action std at initialisation (scripts/skrl/train.py, before any checkpoint loads
    over it). Agents not listed start at the agent yaml's initial_log_std."""
    policy_log_std_bounds: dict[str, tuple[float, float]] = {}
    """Per agent, its log_std's [low, high] over the agent yaml's log_std_bounds (scripts/skrl/train.py)."""

    agent_action_terms: dict[str, list[str]] = AGENT_ACTION_TERMS
    clip_actions: float = CLIP_ACTIONS
    # added after the rewards are floored at 0 on terminating (not timed-out) steps, i.e. falls: with less, falling
    # was the cheap way out of a hard reach
    termination_penalty: float = -20.0
    # soft limits as a share of the hard range, over the asset's 0.9: the knee and ankle pitch may use more of their
    # range before dof_pos_limits charges
    soft_joint_pos_limit_factors: dict[str, float] = {".*_knee_joint": 0.95, ".*_ankle_pitch_joint": 0.95}
    action_delay_range: tuple[int, int] | None = ACTION_DELAY_RANGE
    """Physics substeps each env's joint targets reach the robot late, drawn at each reset; None: on time."""
    encoder_offset_rad: dict[str, float] | None = ENCODER_OFFSET_RAD
    """rad: each named joint's encoder offset, uniform +- per reset (joint name pattern -> range; joint_noise.py): the
    actors' joint_pos reads angle + offset and the joint settles at target - offset. None: none."""
    gait_period: float = 0.7
    """s per full stride of the gait clock (mdp.leg_phase), sport mode's at every speed; the gait-cycle means of the
    tracking terms, sport_gait and the velocity command's metrics span one."""
    zero_cmd_eps: float = 0.03
    """The stand/walk gate: a command whose norm over (vx, vy, wz) is under this counts as standing (gait phase 0,
    both feet down); sport mode steps on any input."""

    def sync_derived(self):
        """What follows from other fields, for their values after the command line's overrides (__post_init__ runs
        before them, so train.py and the env call this again): the physics-rate settings, the goal bonus per second
        and the joint targets' limits. An override of a field written here is lost: train.py refuses the run."""
        self.sync_physics_rate()
        self.rewards.arms.goal_reached.weight = self.goal_bonus / (self.decimation * self.sim.dt)
        # every joint target inside GOLEM's position e-stop range (written to the cfg so params/env.yaml records it)
        envelope = {name: list(bounds) for name, bounds in position_envelope(self.golem_estop).items()}
        self.actions.joint_pos.joint_limits = envelope
        self.actions.arm_pos.joint_limits = envelope

    def sync_physics_rate(self):
        """The sensor periods and render interval for sim.dt and decimation."""
        self.sim.render_interval = self.decimation
        # contacts every physics step (the gait-phase terms read them), the IMU too (its finite-difference lin_acc
        # divides by the physics dt)
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = self.decimation  # the last policy step's substeps, no older
        self.scene.imu.update_period = self.sim.dt
        # the self-contact sensors once per policy step: they are slow; a contact shorter than that can be missed
        for name in SELF_CONTACT_SENSOR_NAMES:
            sensor = getattr(self.scene, name)
            sensor.update_period = self.decimation * self.sim.dt
            sensor.history_length = 1

    def __post_init__(self):
        self.sync_derived()
        self.viewer.eye = (4.0, 4.0, 2.5)
        self.viewer.lookat = (0.0, 0.0, 1.0)
