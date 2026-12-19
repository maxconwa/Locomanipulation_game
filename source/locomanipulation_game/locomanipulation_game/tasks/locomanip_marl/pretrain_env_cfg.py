"""Stage-1 command-conditioned motion-imitation pretraining task: `LocoManip-Marl-Pretrain-v0`.

Subclasses `LocoManipMarlEnvCfg` so the physics (100 Hz control / 500 Hz physics, 2026-12-16 SysID
measured limits, 27-joint mode-1 friction DR, hip-roll SEA, 20 Hz dq low-pass, calibrated torso IMU,
0-20 ms action delay), the 15-DoF `IKPostureArmAction`, and the deployed actor observations
(`legs` 94-D, `arms` 119-D) are 100% identical to `LocoManip-Marl-Paper-v0` and GOLEM `lmg_deploy`.

Reference motion futures live ONLY inside the privileged critic group (`PretrainCriticCfg`, 234-D);
when loaded into Stage 2 (`LocoManip-Marl-Minimal-v0`), `RecurrentMAPPO.load()` automatically drops
the mismatched critic & optimizer and preserves the pretrained LSTM actors + observation scalers.
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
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
    LocoManipMarlEnvCfg,
    MarlCommandsCfg,
    MarlEventCfg,
    MarlObservationsCfg,
    MarlTerminationsCfg,
    _FEET_CONTACT_ORDERED,
    _LEGS,
    _SELF_CONTACT_PARAMS,
)


@configclass
class PretrainCommandsCfg(MarlCommandsCfg):
    """Paper-v0 command managers + `motion_ref` (registered LAST so it injects reference commands & phase)."""

    motion_ref: mdp.MotionReferenceCommandCfg = mdp.MotionReferenceCommandCfg(
        motion_file="logs/motion_cache/lafan1_100hz.pt",
        synthetic_share=0.12,
        discrete_hold_prob=0.50,
        lookahead_steps=5,
        hold_time_range=(1.0, 3.0),
    )


@configclass
class PretrainCriticCfg(MarlObservationsCfg.CriticCfg):
    """Privileged critic observations: Paper-v0 140-D critic + 94-D reference motion state (never seen by actors)."""

    ref_root_vel_err = ObsTerm(func=mdp.ref_root_vel_err_obs, params={"command_name": "motion_ref"})
    ref_pelvis_pose_err = ObsTerm(func=mdp.ref_pelvis_pose_err_obs, params={"command_name": "motion_ref"})
    ref_joint_pos_err = ObsTerm(func=mdp.ref_joint_pos_err_obs, params={"command_name": "motion_ref"})
    ref_future_cmd = ObsTerm(func=mdp.ref_future_cmd_obs, params={"command_name": "motion_ref", "offsets": (10, 30)})
    ref_future_q = ObsTerm(func=mdp.ref_future_q_obs, params={"command_name": "motion_ref", "offsets": (10, 30)})


@configclass
class PretrainObservationsCfg(MarlObservationsCfg):
    """Deployed 94-D `legs` & 119-D `arms` inherited unchanged; privileged `critic` extended with reference."""

    critic: PretrainCriticCfg = PretrainCriticCfg()


@configclass
class PretrainLegsRewardsCfg:
    """Stage-1 lower-body BeyondMimic / SuperMimic tracking + GOLEM safety."""

    # Shared task term
    ref_root_vel = RewTerm(
        func=mdp.ref_root_vel_exp,
        weight=4.0,
        params={"command_name": "motion_ref", "lin_std": 0.20, "ang_std": 0.30},
    )
    # Anchored world-XY tracking (prevents standing-still collapse on walking clips)
    ref_root_xy = RewTerm(
        func=mdp.ref_root_xy_exp,
        weight=2.0,
        params={"command_name": "motion_ref", "std": 0.25},
    )
    # Dense reference motion tracking
    ref_pelvis_pose = RewTerm(
        func=mdp.ref_pelvis_pose_exp,
        weight=1.5,
        params={"command_name": "motion_ref", "z_std": 0.10, "ori_std": 0.25},
    )
    ref_leg_joints = RewTerm(
        func=mdp.ref_leg_joints_exp,
        weight=2.0,
        params={"command_name": "motion_ref", "std": 0.25},
    )
    ref_leg_bodies_pos = RewTerm(
        func=mdp.ref_leg_bodies_pos_exp,
        weight=2.0,
        params={"command_name": "motion_ref", "std": 0.15},
    )
    ref_leg_bodies_vel = RewTerm(
        func=mdp.ref_leg_bodies_vel_exp,
        weight=1.0,
        params={"command_name": "motion_ref", "std": 0.80},
    )
    ref_foot_contact = RewTerm(
        func=mdp.ref_foot_contact_match,
        weight=1.0,
        params={"sensor_cfg": _FEET_CONTACT_ORDERED, "command_name": "motion_ref"},
    )
    ref_foot_slip = RewTerm(
        func=mdp.ref_foot_slip_l2,
        weight=-0.5,
        params={"sensor_cfg": _FEET_CONTACT_ORDERED, "command_name": "motion_ref"},
    )
    # Hardware safety + smoothness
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
    action_rate = RewTerm(func=mdp.action_term_rate_l2, weight=-0.1, params={"action_name": LEGS_ACTION})
    energy = RewTerm(func=mdp.joint_power_l1, weight=-1.0e-3, params={"asset_cfg": _LEGS})


@configclass
class PretrainArmsRewardsCfg:
    """Stage-1 upper-body pelvis-frame EE tracking + human null-space posture + GOLEM safety."""

    # Shared task terms (against active believed_b target: continuous lookahead in Mode A, discrete hold in Mode B)
    ee_pos_coarse = RewTerm(
        func=mdp.ee_pos_mean_exp, weight=2.0, params={"command_name": ARM_COMMAND, "std": 0.15}
    )
    ee_pos_fine = RewTerm(
        func=mdp.ee_pos_mean_exp, weight=3.0, params={"command_name": ARM_COMMAND, "std": 0.02}
    )
    ee_quat = RewTerm(
        func=mdp.ee_quat_mean_exp, weight=1.5, params={"command_name": ARM_COMMAND, "std": 0.20}
    )
    # Upper-body human posture tracking (1.0x in Mode A, 0.2x null-space prior in Mode B)
    ref_upper_joints = RewTerm(
        func=mdp.ref_upper_joints_exp,
        weight=1.0,
        params={"command_name": "motion_ref", "std": 0.35, "mode_b_scale": 0.20},
    )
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
    action_rate = RewTerm(func=mdp.action_term_rate_l2, weight=-0.05, params={"action_name": ARMS_ACTION})


@configclass
class PretrainRewardsCfg:
    legs: PretrainLegsRewardsCfg = PretrainLegsRewardsCfg()
    arms: PretrainArmsRewardsCfg = PretrainArmsRewardsCfg()


@configclass
class PretrainEventCfg(MarlEventCfg):
    """RSI reset directly onto reference clips; disables gantry prepose, payload, and wrist pushes during Stage 1."""

    reset_base = EventTerm(
        func=mdp.pretrain_reset_to_motion,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion_ref", "pos_noise": 0.02, "vel_noise": 0.05},
    )
    reset_joints = None
    prepose = None
    hand_payload = None
    wrist_contact = None


@configclass
class PretrainTerminationsCfg(MarlTerminationsCfg):
    """Fall + reference height deviation (0.25 m) + motion clip end time-out."""

    ref_height_dev = DoneTerm(
        func=mdp.ref_height_deviation,
        params={"command_name": "motion_ref", "max_dev": 0.30},
    )
    ref_xy_dev = DoneTerm(
        func=mdp.ref_xy_deviation,
        params={"command_name": "motion_ref", "max_dev": 0.60},
    )
    motion_end = DoneTerm(
        func=mdp.motion_clip_ended,
        time_out=True,
        params={"command_name": "motion_ref"},
    )


@configclass
class PretrainEnvCfg(LocoManipMarlEnvCfg):
    """LocoManip-Marl-Pretrain-v0: Stage-1 command-conditioned motion imitation on 2026-12-16 SysID physics."""

    episode_length_s: float = 20.0
    episode_length_range_s: tuple[float, float] | None = None
    # Gentle fall/height-deviation penalty (SuperMimic/BeyondMimic rely mainly on truncated positive tracking rewards)
    termination_penalty: float = -2.0

    commands: PretrainCommandsCfg = PretrainCommandsCfg()
    observations: PretrainObservationsCfg = PretrainObservationsCfg()
    rewards: PretrainRewardsCfg = PretrainRewardsCfg()
    events: PretrainEventCfg = PretrainEventCfg()
    terminations: PretrainTerminationsCfg = PretrainTerminationsCfg()

    reward_share_terms: dict[str, list[str]] = {
        "legs": ["ref_root_vel"],
        "arms": ["ee_pos_coarse", "ee_pos_fine", "ee_quat"],
    }
    reward_share_ramp_agents: list[str] = []
    warm_start_frozen_policies: list[str] = []
    start_with_arm_goals: bool = True
    action_accel_ramp_steps: int = 0

    def __post_init__(self):
        # Fast startup: MotionReferenceCommand drives arm_targets directly, so avoid building a 100k pool unless given.
        self.commands.arm_targets.pool_size = 256
        self.commands.arm_targets.curriculum = False
        self.commands.arm_targets.warm_start_torso_hold = False
        self.commands.arm_targets.arm_goal_ramp_steps = 0
        self.commands.arm_targets.goal_widen.enabled = False
        self.commands.base_velocity.resampling_time_range = (1e6, 1e6)
        self.commands.base_velocity.pose_target = False
        self.hip_roll_drive.warm_start_rigid = False
        super().__post_init__()


# ---------------------------------------------------------------------------
# Stage-1a True SuperMimic / BeyondMimic Reference-Conditioned Tracker
# ---------------------------------------------------------------------------

@configclass
class TrackerCommandsCfg(PretrainCommandsCfg):
    """Unified LAFAN1+AMASS motion library with 70% Mode-A continuous tracking / 30% Mode-B discrete arm holds."""

    motion_ref: mdp.MotionReferenceCommandCfg = mdp.MotionReferenceCommandCfg(
        motion_file="logs/motion_cache/lafan1_amass_100hz.pt",
        synthetic_share=0.12,
        start_zero_prob=0.15,
        canonical_start_foot=False,
        discrete_hold_prob=0.30,
        lookahead_steps=5,
        hold_time_range=(1.0, 3.0),
    )


@configclass
class TrackerLegsObsCfg(MarlObservationsCfg.LegsCfg):
    """Clock-free 141-D teacher `legs` obs: 94-D proprio (zeroed gait clock) + 47-D reference tracking state."""

    gait_phase = ObsTerm(func=mdp.zero_gait_phase_obs)
    gait_phase_cos = ObsTerm(func=mdp.zero_gait_phase_obs)
    ref_pelvis_pose_err = ObsTerm(func=mdp.ref_pelvis_pose_err_obs, params={"command_name": "motion_ref"})
    ref_root_xy_err_h = ObsTerm(func=mdp.ref_root_xy_err_h_obs, params={"command_name": "motion_ref"})
    ref_leg_joint_err = ObsTerm(func=mdp.ref_leg_joint_err_obs, params={"command_name": "motion_ref"})
    ref_leg_joint_vel = ObsTerm(func=mdp.ref_leg_joint_vel_obs, params={"command_name": "motion_ref"})
    ref_future_leg_q = ObsTerm(func=mdp.ref_future_leg_q_obs, params={"command_name": "motion_ref", "offset": 10})
    ref_foot_contact = ObsTerm(func=mdp.ref_foot_contact_obs, params={"command_name": "motion_ref"})
    ref_future_vel = ObsTerm(func=mdp.ref_future_vel_obs, params={"command_name": "motion_ref", "offset": 15})


@configclass
class TrackerArmsObsCfg(MarlObservationsCfg.ArmsCfg):
    """149-D teacher `arms` obs: 119-D proprio + 30-D upper-body reference state & lookahead."""

    ref_upper_joint_err = ObsTerm(func=mdp.ref_upper_joint_err_obs, params={"command_name": "motion_ref"})
    ref_future_upper_q = ObsTerm(func=mdp.ref_future_upper_q_obs, params={"command_name": "motion_ref", "offset": 10})


@configclass
class StudentLegsObsCfg(MarlObservationsCfg.LegsCfg):
    """Exact 94-D deployed `legs` obs with i.i.d. random gait phase so distilled student is strictly clock-free."""

    gait_phase = ObsTerm(func=mdp.random_gait_phase_sin_obs, params={"command_name": "base_velocity"})
    gait_phase_cos = ObsTerm(func=mdp.random_gait_phase_cos_obs, params={"command_name": "base_velocity"})


@configclass
class StudentArmsObsCfg(MarlObservationsCfg.ArmsCfg):
    """Exact 119-D deployed `arms` obs for Stage-1b DAgger distillation."""

    pass


@configclass
class TrackerObservationsCfg(PretrainObservationsCfg):
    """Teacher groups (`legs` 141-D, `arms` 149-D, `critic` 234-D) + on-demand student groups (`student_legs` 94-D, `student_arms` 119-D)."""

    legs: TrackerLegsObsCfg = TrackerLegsObsCfg()
    arms: TrackerArmsObsCfg = TrackerArmsObsCfg()
    critic: PretrainCriticCfg = PretrainCriticCfg()
    student_legs: StudentLegsObsCfg = StudentLegsObsCfg()
    student_arms: StudentArmsObsCfg = StudentArmsObsCfg()


@configclass
class TrackerLegsRewardsCfg(PretrainLegsRewardsCfg):
    """Sharp BeyondMimic / SuperMimic leg-joint, body & dedicated 4 cm feet-position tracking for crisp clearance."""

    ref_leg_joints = RewTerm(
        func=mdp.ref_leg_joints_exp,
        weight=3.0,
        params={"command_name": "motion_ref", "std": 0.15},
    )
    ref_leg_bodies_pos = RewTerm(
        func=mdp.ref_leg_bodies_pos_exp,
        weight=2.5,
        params={"command_name": "motion_ref", "std": 0.07},
    )
    ref_feet_pos = RewTerm(
        func=mdp.ref_feet_pos_exp,
        weight=4.0,
        params={"command_name": "motion_ref", "std": 0.04},
    )
    ref_foot_contact = RewTerm(
        func=mdp.ref_foot_contact_match,
        weight=2.0,
        params={"sensor_cfg": _FEET_CONTACT_ORDERED, "command_name": "motion_ref"},
    )


@configclass
class TrackerArmsRewardsCfg(PretrainArmsRewardsCfg):
    """Stronger upper-body human posture tracking alongside pelvis-frame EE targets."""

    ref_upper_joints = RewTerm(
        func=mdp.ref_upper_joints_exp,
        weight=1.5,
        params={"command_name": "motion_ref", "std": 0.35, "mode_b_scale": 0.20},
    )


@configclass
class TrackerRewardsCfg:
    legs: TrackerLegsRewardsCfg = TrackerLegsRewardsCfg()
    arms: TrackerArmsRewardsCfg = TrackerArmsRewardsCfg()


@configclass
class TrackerEnvCfg(PretrainEnvCfg):
    """LocoManip-Marl-Tracker-v0: Stage-1a True SuperMimic clock-free reference-conditioned tracking teacher."""

    commands: TrackerCommandsCfg = TrackerCommandsCfg()
    observations: TrackerObservationsCfg = TrackerObservationsCfg()
    rewards: TrackerRewardsCfg = TrackerRewardsCfg()
