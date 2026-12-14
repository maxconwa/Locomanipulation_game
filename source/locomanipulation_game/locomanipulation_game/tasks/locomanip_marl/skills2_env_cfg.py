"""LocoManip-Marl-Skills2-v0: Skills-v0 (skills_env_cfg.py) with what its 200k run and the deploy gate showed.

- the hip rolls series-elastic (hip_roll_drive.py, GOLEM sim's drive), damping drawn 5-20 N m s/rad;
- the legs, standing: the pelvis level in pitch (the gate's prepose stance sat 4.5-11.7 deg pitched), gated as the
  stance height (standing commanded, the goal needing no crouch);
- the arms: settle_early doubled (4 -> 8) and the residual near the goal charged more the longer the goal is held
  (Skills200k's real-skills replay: at the recorded holds the residual reached 56% against the base controller's 64%,
  the wrists drifting out of the tolerance through the hold);
- the warm start's deadline at 80k env steps (Skills200k's arms switched on at its deadline, 80k);
- the legs' share of the arms' reward, lambda_legs, drawn in (0, 0.5) (the paper's (0, 1));
- the legs' smoothness terms (action rate, action accel, ankle action rate) charged on the policy's deterministic
  mean, not the sampled action (smoothness.py: the exploration noise is not taxed).

Skills-v0 stays as it was.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from . import mdp
from .hip_roll_drive import HipRollDriveCfg
from .locomanip_marl_env_cfg import ARM_COMMAND, ARMS_ACTION
from .skills_env_cfg import (
    _NEAR,
    SkillsArmsRewardsCfg,
    SkillsEnvCfg,
    SkillsLegsRewardsCfg,
    SkillsRewardsCfg,
)


@configclass
class Skills2ArmsRewardsCfg(SkillsArmsRewardsCfg):
    # near the goal, the residual charged by the time the goal has been held: goal_age / 1 s, up to 4x (at 1 s the
    # same as near_goal_residual, which stays)
    near_goal_residual_aged = RewTerm(func=mdp.arm_near_goal_residual_aged, weight=-1.0, params={
        **_NEAR, "action_name": ARMS_ACTION, "ramp_s": 1.0, "max_scale": 4.0})

    def __post_init__(self):
        self.settle_early.weight = 8.0


@configclass
class Skills2LegsRewardsCfg(SkillsLegsRewardsCfg):
    # standing, goals within the standing reach: the pelvis level in pitch (std 0.05 rad: 3 deg off pays 0.70)
    stance_pitch = RewTerm(func=mdp.stance_pitch_exp, weight=2.0, params={
        "std": 0.05, "arm_command_name": ARM_COMMAND, "command_name": "base_velocity"})


@configclass
class Skills2RewardsCfg(SkillsRewardsCfg):
    legs: Skills2LegsRewardsCfg = Skills2LegsRewardsCfg()
    arms: Skills2ArmsRewardsCfg = Skills2ArmsRewardsCfg()


@configclass
class Skills2EnvCfg(SkillsEnvCfg):
    rewards: Skills2RewardsCfg = Skills2RewardsCfg()

    def __post_init__(self):
        self.hip_roll_drive = HipRollDriveCfg(enabled=True, damping_range=(5.0, 20.0))
        self.warm_start_deadline_steps = 80_000
        self.smoothness_on_mean_action = ["legs"]
        super().__post_init__()  # its sync_derived puts the hip rolls in their drive's actuator group
        self.commands.reward_share.lambda_legs_range = (0.0, 0.5)
