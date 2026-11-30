"""The lower body alone: LocoManip-LegsOnly-v0, the paper task (locomanip_marl_env_cfg.py) with the upper body's side
switched off.

The legs have exactly the paper task's observations, actions, rewards and episodes. The differences:
- no arm goals: the arms hold their rest pose by their base controller alone (the residual's gain 0; the arms agent
  still runs, its actions unused), so the legs' wrist-goal observation is always the rest pose;
- no reward share: both lambdas are pinned at 0, so the legs' reward is their own terms alone.
"""

from isaaclab.utils import configclass

from .locomanip_marl_env_cfg import LocoManipMarlEnvCfg


@configclass
class LegsOnlyEnvCfg(LocoManipMarlEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.arm_targets.arm_goal_prob = 0.0
        self.actions.arm_pos.residual_gain = 0.0
        share = self.commands.reward_share
        share.lambda_legs_range = (0.0, 0.0)
        share.lambda_arms_range = (0.0, 0.0)
        self.sync_derived()
