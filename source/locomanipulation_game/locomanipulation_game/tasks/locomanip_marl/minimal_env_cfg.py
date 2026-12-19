"""Stage-2 clock-free minimal-reward RL post-training task: `LocoManip-Marl-Minimal-v0`.

Subclasses `LocoManipMarlEnvCfg` (`LocoManip-Marl-Paper-v0`) with:
  - Exact `PaperV2_SysID` velocity mix (25/30/15/15/15), 15-DoF stance-frame arm goal pool
    (`goal_widen.enabled = False` matching `PaperV2g_narrow`), `lambda ~ U[0, 1]` reward sharing,
    payload/pushes, 1/3 pre-pose resets, and full 2026-12-16 SysID dynamics (`CL_Assets@71d1216`).
  - Strictly **clock-free** (ZERO gait-clock reward terms; `gait_phase` obs channels randomized so the
    policy ignores them while staying 100% byte-compatible with GOLEM `lmg_deploy` 94-D / 119-D).
  - Extended standing durations (`stand_time_range = (8.0, 16.0)` s) and `feet_slip_standing` to kill stand drift.
  - Finalized **20 active reward terms** (10 legs + 10 arms, down from 77 active in `Paper-v0` — 74% reduction).
  - Skips the warm-start actor freeze (uses a 2,000-step critic-only warmup instead) and anchors actors to the
    frozen Stage-1b clock-free distilled student via a decaying KL loss (`0.005 -> 0.0005` legs gated `0.2x` on
    crouch; `0.005 -> 0.0` arms over 50k steps).
"""

from __future__ import annotations

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from locomanipulation_game.assets.h1_2 import (
    FOOT_LINK_NAMES,
    LOWER_JOINT_NAMES,
    UPPER_JOINT_NAMES,
)

from . import mdp
from .locomanip_marl_env_cfg import (
    ARM_COMMAND,
    ARMS_ACTION,
    ARMS_OWN_LINKS,
    GOLEM_ANKLE_ROLL_POSITION_MARGIN,
    GOLEM_KNEE_POSITION_MARGIN,
    GOLEM_POSITION_MARGIN,
    GOLEM_RATE_MARGIN,
    LEGS_ACTION,
    LEGS_OWN_LINKS,
    SETTLE_POS,
    SETTLE_ROT,
    LocoManipMarlEnvCfg,
    MarlObservationsCfg,
    _FEET_CONTACT_ORDERED,
    _LEGS,
    _NEAR,
    _SELF_CONTACT_PARAMS,
)

MINIMAL_LEG_TRACKING_TERMS = ["track_lin_vel_xy", "track_ang_vel_z"]
MINIMAL_ARM_TRACKING_TERMS = ["ee_pos_coarse", "ee_pos_fine", "ee_quat", "goal_reached"]


@configclass
class ClockFreeLegsObsCfg(MarlObservationsCfg.LegsCfg):
    """Exact 94-D deployed `legs` obs with i.i.d. random gait phase so Stage-2 stays strictly clock-free."""

    gait_phase = ObsTerm(func=mdp.random_gait_phase_sin_obs, params={"command_name": "base_velocity"})
    gait_phase_cos = ObsTerm(func=mdp.random_gait_phase_cos_obs, params={"command_name": "base_velocity"})


@configclass
class MinimalObservationsCfg(MarlObservationsCfg):
    legs: ClockFreeLegsObsCfg = ClockFreeLegsObsCfg()


@configclass
class MinimalLegsRewardsCfg:
    """Stage-2 clock-free minimal lower-body reward: 10 active terms (ZERO gait clock; down from 39 in Paper-v0)."""

    # --- task (shared)
    track_lin_vel_xy = RewTerm(
        func=mdp.track_velocity_cycle_exp,
        weight=5.0,
        params={"command_name": "base_velocity", "component": "lin_xy"},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_velocity_cycle_exp,
        weight=3.0,
        params={"command_name": "base_velocity", "component": "ang_z"},
    )
    # --- standing hold, heading hold, upright posture & anti-drift (NO gait clock!)
    pose_target = RewTerm(
        func=mdp.pose_target_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "pos_std": 0.04, "yaw_std": 0.08726646259971647},  # 5 deg
    )
    heading_hold = RewTerm(
        func=mdp.heading_hold_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": 0.1},
    )
    feet_slip_standing = RewTerm(
        func=mdp.feet_slip_standing,
        weight=-2.0,
        params={
            "sensor_cfg": _FEET_CONTACT_ORDERED,
            "body_cfg": SceneEntityCfg("robot", body_names=FOOT_LINK_NAMES, preserve_order=True),
            "command_name": "base_velocity",
            "lift_weight": 0.5,
        },
    )
    orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    # --- alive
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    # --- hardware safety & self-collision (consolidated)
    golem_safety_legs = RewTerm(
        func=mdp.golem_safety_consolidated,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=LOWER_JOINT_NAMES, preserve_order=True),
            **_SELF_CONTACT_PARAMS,
            "own_links": LEGS_OWN_LINKS,
            "pos_weight": 40.0,
            "vel_weight": 10.0,
            "torque_weight": 10.0,
            "collision_weight": 1.0,
            "pos_margin": GOLEM_POSITION_MARGIN,
            "joint_margins": {
                ".*_knee_joint": GOLEM_KNEE_POSITION_MARGIN,
                ".*_ankle_roll_joint": GOLEM_ANKLE_ROLL_POSITION_MARGIN,
            },
            "rate_margin": GOLEM_RATE_MARGIN,
        },
    )
    # --- smoothness & physical efficiency
    action_rate = RewTerm(func=mdp.action_term_rate_l2, weight=-0.1, params={"action_name": LEGS_ACTION})
    energy = RewTerm(func=mdp.joint_power_l1, weight=-1.0e-3, params={"asset_cfg": _LEGS})


@configclass
class MinimalArmsRewardsCfg:
    """Stage-2 minimal upper-body reward: 10 active terms (down from 38 active in Paper-v0)."""

    # --- task (shared)
    ee_pos_coarse = RewTerm(
        func=mdp.ee_pos_mean_exp, weight=2.0, params={"command_name": ARM_COMMAND, "std": 0.15}
    )
    ee_pos_fine = RewTerm(
        func=mdp.ee_pos_mean_exp, weight=4.0, params={"command_name": ARM_COMMAND, "std": SETTLE_POS}
    )
    ee_quat = RewTerm(
        func=mdp.ee_quat_mean_exp, weight=2.0, params={"command_name": ARM_COMMAND, "std": 0.15}
    )
    # sync_derived sets per-second weight = goal_bonus / step_dt (500.0); aligned to GoalJudge (15 mm / 0.1 rad x 0.5 s)
    goal_reached = RewTerm(func=mdp.arm_goal_reached, weight=1.0, params={"command_name": ARM_COMMAND})
    # --- alive
    alive = RewTerm(func=mdp.is_alive, weight=0.15)
    # --- hardware safety & self-collision (consolidated)
    golem_safety_arms = RewTerm(
        func=mdp.golem_safety_consolidated,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_JOINT_NAMES, preserve_order=True),
            **_SELF_CONTACT_PARAMS,
            "own_links": ARMS_OWN_LINKS,
            "pos_weight": 20.0,
            "vel_weight": 10.0,
            "torque_weight": 10.0,
            "collision_weight": 1.0,
            "pos_margin": GOLEM_POSITION_MARGIN,
            "rate_margin": GOLEM_RATE_MARGIN,
        },
    )
    # --- smoothness & hold stability (confirmed by user review)
    action_rate = RewTerm(func=mdp.action_term_rate_l2, weight=-0.05, params={"action_name": ARMS_ACTION})
    near_goal_residual = RewTerm(
        func=mdp.arm_near_goal_residual_l2, weight=-0.25, params={**_NEAR, "action_name": ARMS_ACTION}
    )
    near_goal_velocity = RewTerm(func=mdp.arm_near_goal_velocity_l2, weight=-4.0, params=_NEAR)
    near_goal_torso = RewTerm(
        func=mdp.torso_near_goal_velocity_l2,
        weight=-1.0,
        params={**_NEAR, "asset_cfg": SceneEntityCfg("robot", joint_names=["torso_joint"])},
    )


@configclass
class MinimalRewardsCfg:
    legs: MinimalLegsRewardsCfg = MinimalLegsRewardsCfg()
    arms: MinimalArmsRewardsCfg = MinimalArmsRewardsCfg()


@configclass
class MinimalEnvCfg(LocoManipMarlEnvCfg):
    """LocoManip-Marl-Minimal-v0: Stage-2 clock-free simple-reward RL post-training on PaperV2_SysID's exact task."""

    observations: MinimalObservationsCfg = MinimalObservationsCfg()
    rewards: MinimalRewardsCfg = MinimalRewardsCfg()
    reward_share_terms: dict[str, list[str]] = {
        "legs": MINIMAL_LEG_TRACKING_TERMS,
        "arms": MINIMAL_ARM_TRACKING_TERMS,
    }
    reward_share_ramp_agents: list[str] = []
    warm_start_frozen_policies: list[str] = []
    start_with_arm_goals: bool = True
    action_accel_ramp_steps: int = 0

    # 2,000-step critic-only warmup so fresh 140-D two-head critics settle before moving pretrained actors
    critic_warmup_steps: int = 2000
    # Decaying KL anchor to frozen Stage-1b clock-free distilled walking student
    kl_anchor_checkpoint: str | None = None
    kl_anchor_weights: dict[str, tuple[float, float]] = {"legs": (0.005, 0.0005), "arms": (0.005, 0.0)}
    kl_anchor_decay_steps: int = 50000
    kl_anchor_crouch_scale: float = 0.2

    def __post_init__(self):
        # Match PaperV2g_narrow (goal_widen disabled -> prevents staging arm-drift falls), GoalJudge-aligned reach tolerance, extended stands
        self.commands.arm_targets.goal_widen.enabled = False
        self.commands.arm_targets.arm_goal_ramp_steps = 0
        self.commands.arm_targets.warm_start_torso_hold = False
        self.commands.arm_targets.reach_pos_tol = SETTLE_POS   # 15 mm
        self.commands.arm_targets.reach_rot_tol = SETTLE_ROT   # 0.1 rad
        self.commands.arm_targets.reach_hold_s = 0.5           # 0.5 s
        self.commands.base_velocity.stand_time_range = (8.0, 16.0)
        # Tighter starting velocity kernels than scratch Paper-v0 so standing still cannot farm ~78% walking reward
        self.commands.base_velocity.lin_vel_stds = (0.25, 0.20, 0.15, 0.10)
        self.commands.base_velocity.ang_vel_stds = (0.40, 0.30, 0.20)
        self.hip_roll_drive.warm_start_rigid = False
        super().__post_init__()
