"""Grasp and place: LocoManip-Marl-Skills-v0, the paper task (locomanip_marl_env_cfg.py) with the arm goals GOLEM's
grasp and pick_place skills send, and rewards for holding them still.

The policies' observations, actions, networks, lambdas, warm start, simulation and randomization are the paper
task's. The differences:
- arm goals (mdp.SkillTargetsCommand, mdp/skill_goals.py): 40% the paper pool's, 15% golem_upper_ik's named postures
  with small noise, 45% pick-and-place tasks (staging -> pre-grasp -> grasp -> lift -> carry -> pre-place -> place ->
  retreat at a 0.82-0.92 m table, one arm working while the other holds prep, moves in segments of at most 10 cm /
  0.35 rad, holds 0.5-50 s, 80% world-fixed while the command is slower than 0.3); ranges from the GOLEM sim's goals;
- the IK's joint margin 0.03 rad (the paper's 0.1), so the skills' postures are reached without the torso;
- velocity commands: 40% stands (the paper's 25%);
- the arms' reward: settling on a goal: a tight kernel (15 mm, 0.1 rad: lmg_deploy's GoalJudge), a bonus for being
  inside it that decays from the command's change (settle_early: enter sooner), and once within
  3 cm / 0.3 rad the wrists' speed relative to the goal's frame, the residual's rate and the torso's speed charged;
- the arms' reward also charges the integrated residual near the goal (the base controller alone is more accurate);
- the legs' reward: the ankle rolls kept off their e-stop (+-0.26 rad) and, standing, the pelvis at the stance height
  (when the goal needs no crouch) and the stance symmetric (paired leg joints mirrored, pelvis roll).
"""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from locomanipulation_game.assets.h1_2 import STANCE_PELVIS_HEIGHT

from . import mdp
from .hip_roll_drive import HipRollDriveCfg
from .locomanip_marl_env_cfg import (
    ARM_COMMAND,
    ARMS_ACTION,
    ArmsRewardsCfg,
    LegsRewardsCfg,
    LocoManipMarlEnvCfg,
    MarlCommandsCfg,
    MarlRewardsCfg,
)

# lmg_deploy's GoalJudge: each grasp frame within 15 mm / 0.1 rad, held 0.5 s
SETTLE_POS, SETTLE_ROT = 0.015, 0.1
# near a goal: where the stillness terms apply
NEAR_POS, NEAR_ROT = 0.03, 0.3
_NEAR = {"command_name": ARM_COMMAND, "pos_tol": NEAR_POS, "rot_tol": NEAR_ROT}
_LEG_PAIRS = ["hip_yaw", "hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll"]
_MIRROR = (-1.0, 1.0, -1.0, 1.0, 1.0, -1.0)  # q_left = mirror x q_right in a symmetric stance


def _side(side: str) -> SceneEntityCfg:
    return SceneEntityCfg("robot", joint_names=[f"{side}_{j}_joint" for j in _LEG_PAIRS], preserve_order=True)


@configclass
class SkillsCommandsCfg(MarlCommandsCfg):
    def __post_init__(self):
        # the paper task's arm command, every field kept, as a SkillTargetsCommandCfg
        paper, skills = self.arm_targets, mdp.SkillTargetsCommandCfg()
        for key in paper.to_dict():
            if key != "class_type":
                setattr(skills, key, getattr(paper, key))
        skills.segment_prob = 0.0  # the skills' moves are their task phases' segments
        skills.reach_random_starts = 3  # Skills-v0's pool (the paper task's since: 12)
        skills.warm_start_torso_hold = False  # Skills-v0's warm start: the torso free (the paper task's since: held)
        self.arm_targets = skills


@configclass
class SkillsArmsRewardsCfg(ArmsRewardsCfg):
    # both wrists inside lmg_deploy's GoalJudge, together: position and rotation in one kernel
    settle = RewTerm(func=mdp.arm_settle_exp, weight=2.0, params={
        "command_name": ARM_COMMAND, "pos_std": SETTLE_POS, "rot_std": SETTLE_ROT})
    # inside GoalJudge's tolerance soon after the command changes: exp(-age / 1 s), so entering at 0.5 s pays 0.61 s
    # of it, at 2 s 0.14 s (GOLEM's replay: the trajectory arrives in 0.14-0.28 s, the hand trails 0.4-3 s behind)
    settle_early = RewTerm(func=mdp.arm_settle_early, weight=4.0, params={
        "command_name": ARM_COMMAND, "pos_tol": SETTLE_POS, "rot_tol": SETTLE_ROT, "tau": 1.0})
    # near the goal, still: the wrists' speed in the goal's frame ((m/s)^2: 5 cm/s costs 0.05/s), the residual's
    # rate and the torso's speed (the wobble GOLEM's sim showed: 9.5 mm RMS, the torso swinging 0.3-0.5 rad)
    near_goal_velocity = RewTerm(func=mdp.arm_near_goal_velocity_l2, weight=-20.0, params=_NEAR)
    near_goal_action_rate = RewTerm(func=mdp.arm_near_goal_action_rate_l2, weight=-0.5, params={
        **_NEAR, "action_name": ARMS_ACTION})
    # ... and the residual itself: on the goal the base controller alone is the more accurate
    near_goal_residual = RewTerm(func=mdp.arm_near_goal_residual_l2, weight=-1.0, params={
        **_NEAR, "action_name": ARMS_ACTION})
    near_goal_torso = RewTerm(func=mdp.torso_near_goal_velocity_l2, weight=-1.0, params={
        **_NEAR, "asset_cfg": SceneEntityCfg("robot", joint_names=["torso_joint"])})
    near_goal_residual_aged = None  # the paper task's since (Skills2's), not Skills-v0's


@configclass
class SkillsLegsRewardsCfg(LegsRewardsCfg):
    # the ankle rolls off their e-stop (+-0.26 rad): from 0.12 rad inside it, 1 at it, each
    ankle_roll_margin = RewTerm(func=mdp.joint_near_limit_sq, weight=-5.0, params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_roll_joint"]), "limit": 0.2618, "margin": 0.12})
    # standing, goals within the standing reach: the pelvis at the stance height the goals are drawn for (GOLEM's
    # replay: 2.5 cm low free-standing, which puts prep out of reach and swings the torso)
    stance_height = RewTerm(func=mdp.stance_height_exp, weight=2.0, params={
        "height": STANCE_PELVIS_HEIGHT, "std": 0.02, "arm_command_name": ARM_COMMAND,
        "command_name": "base_velocity"})
    # standing: the legs mirrored and the pelvis level in roll (GOLEM's sim: knees 0.87 / 0.76, roll -4.3 deg)
    stance_symmetry = RewTerm(func=mdp.stance_symmetry_l2, weight=-5.0, params={
        "left_cfg": _side("left"), "right_cfg": _side("right"), "mirror": _MIRROR, "roll_weight": 4.0,
        "command_name": "base_velocity"})
    stance_pitch = None  # the paper task's since (Skills2's), not Skills-v0's
    heading_hold = None  # the paper task's since, not Skills-v0's or Skills2's


@configclass
class SkillsRewardsCfg(MarlRewardsCfg):
    legs: SkillsLegsRewardsCfg = SkillsLegsRewardsCfg()
    arms: SkillsArmsRewardsCfg = SkillsArmsRewardsCfg()


@configclass
class SkillsEnvCfg(LocoManipMarlEnvCfg):
    commands: SkillsCommandsCfg = SkillsCommandsCfg()
    rewards: SkillsRewardsCfg = SkillsRewardsCfg()
    # the paper task's since (Skills2's), not Skills-v0's: rigid hip rolls, smoothness on the sampled action
    hip_roll_drive: HipRollDriveCfg = HipRollDriveCfg()
    smoothness_on_mean_action: list[str] = []

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rel_standing_envs = 0.4
        # the solve's joint margin 0.03 rad (the paper's 0.1): prep's elbows (-0.70 rad) sit 0.06 rad outside the
        # 0.1 margin, so the 15-DoF solve swung the torso ~18 deg to reach prep; at 0.03 prep, staging and LMG prep
        # are reached exactly with the torso at 0 (offline, residual 0: skill goals + prep within 15 mm / 0.1 rad
        # 93.5% -> 95.5%, median error 12.9 -> 0.0 mm). The torso weights stay the paper's (0.05 / 1.0 reached less,
        # 89.7%, and swung further at worst, 55 vs 41 deg).
        self.commands.arm_targets.joint_range_margin = 0.03
        # ... and per joint, the named configs' angles inside the solve's bounds (0.05 rad pad), within the arm targets'
        # limits (GOLEM's e-stop envelope) less 0.03: home's shoulder roll 0 (bound 0.02 at the margin), prep's elbows
        # -0.70 (-0.714); staging's wrist yaw 1.263 lies beyond the target limit 1.169, so its bound stops at 1.139 and
        # the solve reaches staging with the other joints
        self.commands.arm_targets.solve_limit_overrides = {
            "left_shoulder_roll_joint": (-0.05, 3.191), "right_shoulder_roll_joint": (-3.191, 0.05),
            "left_elbow_joint": (-0.75, 2.944), "right_elbow_joint": (-0.75, 2.944),
            "left_wrist_yaw_joint": (-1.139, 1.139), "right_wrist_yaw_joint": (-1.139, 1.139)}
        # the postures the skills hold (prep, staging, LMG prep) weigh most; the other named configs keep the variety
        self.commands.arm_targets.posture_weights = {
            "prep": 4.0, "staging_left": 3.0, "staging_right": 3.0, "golem_skills_H12_LMG_PREP": 4.0, "init_3": 2.0,
            "home": 1.0, "init_1": 1.0, "init_2": 0.5, "t_pose": 0.5, "arms_overhead": 0.5, "arms_front_45": 1.0,
            "arms_asym": 0.5, "arms_front_yaw": 0.5}
        # the arm links' masses scaled 0.8-1.35 per env at startup, while the base controller's gravity offset keeps the
        # URDF's: in the MuJoCo plant the offset falls 25-35% short of the gravity load (skill replay, integral frozen),
        # and the real arms' masses are not known better, so the residual learns to close a gravity mismatch of either
        # sign instead of leaving it to the slow integral
        self.events.arm_link_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names=r"(left|right)_(shoulder_(pitch|roll|yaw)|elbow|wrist_(roll|pitch|yaw))_link"),
            "mass_distribution_params": (0.8, 1.35), "operation": "scale"})
        self.sync_derived()
