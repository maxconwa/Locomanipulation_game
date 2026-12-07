"""Pick and place at a table: LocoManip-Marl-Tabletop-v0, the paper task (locomanip_marl_env_cfg.py) with the
commands, rewards and disturbances that stacking blocks on a table asks of the two policies.

The policies' observations, actions, networks, lambdas, warm start, simulation and randomization are the paper
task's. The differences:
- arm goals (mdp.ArmTargetsCommand): half the fresh goals are top-down grasps at a virtual table (the tabletop
  family: the pinch point 2-30 cm over a table 0.70-1.00 m high, from 10 cm across the midline outward, the approach
  pitched 45-85 deg down and turned up to 45 deg, the fingers closing level), 80% are held fixed in the world while
  the velocity command is still, half of the goals that follow a goal are a small step from it (a sequence: 2-15 cm,
  1-4 s), half move one arm while the other holds, and long holds of 20-60 s;
- velocity commands (mdp.ModalVelocityCommand), once the warm start is over (its gate measures the paper task's
  commands): 45% stands, 40% of them held 20-90 s, and pulses: small displacements of the base realised as a slow
  constant command and a stop;
- the legs' reward: a pose target in stand and pulse commands (the pelvis's horizontal pose against the integral of
  the low-passed command), and a light cost on a leg joint near GOLEM's position e-stop while standing;
- disturbances: a payload in each gripper (half the envs none, else up to 1 kg) and pushes on a wrist while an arm
  goal is held (set-down contacts).
"""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from locomanipulation_game.assets.h1_2 import LOWER_JOINT_NAMES

from . import mdp
from .locomanip_marl_env_cfg import (
    ARM_COMMAND,
    LEFT_EE_BODY,
    RIGHT_EE_BODY,
    LegsRewardsCfg,
    LocoManipMarlEnvCfg,
    MarlEventCfg,
    MarlRewardsCfg,
)

# m, the wrist_yaw_link's frame: the Magpie gripper's pinch point, the URDF's <arm>_grasp_frame_joint (GOLEM's
# golem_upper_ik grasp_frames); the payload and the contact pushes act there
GRASP_OFFSET = (0.231991, 0.0, 0.000625)
# the velocity mixture after the warm start: of all commands 45% stands, 15% pulses and the paper's walking modes
# scaled to the other 40% (16% uniform over the box, 8% each along x, along y and a turn in place); the pure modes'
# and the pulses' shares are of the moving commands
LATE_STANDING = 0.45
LATE_PURE = 0.08 / (1.0 - LATE_STANDING)
LATE_PULSE = 0.15 / (1.0 - LATE_STANDING)


@configclass
class TabletopLegsRewardsCfg(LegsRewardsCfg):
    """The paper task's legs' reward plus the pose target and the standing joint margin."""

    # stand and pulse commands: the pelvis on the integral of the low-passed command (ModalVelocityCommand's pose
    # target), a kernel of 4 cm and 5 deg ...
    pose_target = RewTerm(func=mdp.pose_target_exp, weight=2.0, params={
        "command_name": "base_velocity", "pos_std": 0.04, "yaw_std": math.radians(5.0)})
    # ... and a slope outside it, 5 deg counted as 4 cm, capped at 30 cm and 0.5 rad
    pose_target_linear = RewTerm(func=mdp.pose_target_linear, weight=-2.0, params={
        "command_name": "base_velocity", "pos_cap": 0.3, "yaw_cap": 0.5, "yaw_scale": 0.04 / math.radians(5.0)})
    # standing, each leg joint within 0.10 rad of GOLEM's position e-stop, rad summed: light, so a crouch stays free
    golem_position_standing = RewTerm(func=mdp.golem_limits, weight=-1.0, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=LOWER_JOINT_NAMES, preserve_order=True),
        "quantity": "position", "margin": 0.10, "command_name": "base_velocity"})


@configclass
class TabletopRewardsCfg(MarlRewardsCfg):
    legs: TabletopLegsRewardsCfg = TabletopLegsRewardsCfg()


@configclass
class TabletopEventCfg(MarlEventCfg):
    """The paper task's events plus the hands' payload and contact pushes (mdp/payload.py)."""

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
class TabletopEnvCfg(LocoManipMarlEnvCfg):
    rewards: TabletopRewardsCfg = TabletopRewardsCfg()
    events: TabletopEventCfg = TabletopEventCfg()

    def __post_init__(self):
        super().__post_init__()
        velocity = self.commands.base_velocity
        velocity.late_rel_standing_envs = LATE_STANDING
        velocity.late_pure_probs = (LATE_PURE, LATE_PURE, LATE_PURE)
        velocity.pulse_prob = LATE_PULSE
        velocity.long_stand_prob = 0.4
        velocity.pose_target = True
        arm = self.commands.arm_targets
        arm.tabletop_prob = 0.5
        arm.sequence_prob = 0.5
        arm.one_arm_prob = 0.5
        # of the goals that are not sequence steps: about 10% of all goals
        arm.long_hold_prob = 0.2
        arm.world_frame_prob = 0.8
        self.sync_derived()
