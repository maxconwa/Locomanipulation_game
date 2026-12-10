"""Pick, place, and loco-manipulation: LocoManip-Marl-Tabletop-v0, the paper task (locomanip_marl_env_cfg.py) plus
tabletop rewards and contact/payload disturbances.

The policies' observations, actions, unified arm/velocity command distributions, 15-DoF upper body (with torso_joint),
networks, lambdas, warm start, simulation and randomization are inherited directly from the paper task. The tabletop
additions:
- velocity pose target tracking (`base_velocity.pose_target = True`) and the legs' pose-target and standing joint
  margin rewards (`TabletopLegsRewardsCfg`);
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
        self.commands.base_velocity.pose_target = True
        self.sync_derived()
