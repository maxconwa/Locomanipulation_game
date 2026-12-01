"""The upper body alone: LocoManip-ArmsOnly-v0, the paper task (locomanip_marl_env_cfg.py) with the lower body's side
switched off.

The arms have exactly the paper task's observations, actions and rewards. The differences:
- the pelvis is pinned in the world at the stance height (fix_root_link), so nothing has to balance; resets place it
  upright (x, y and yaw drawn as the paper task's);
- the legs hold their default pose: their action scale is 0 and their reward terms are off (the legs agent still
  runs, on the e-stop penalty of its own joints alone);
- arm goals from the first step: no warm start (it waits for walking, which a pinned robot never does) and no ramp;
- no goal curriculum and no world-fixed goals: on a pinned pelvis the two frames are one, and a goal past the
  standing reach cannot be reached;
- no reward share: both lambdas are pinned at 0 and the legs have no task terms to share.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from .locomanip_marl_env_cfg import ARM_TRACKING_TERMS, LocoManipMarlEnvCfg


@configclass
class ArmsOnlyEnvCfg(LocoManipMarlEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # the pelvis pinned, upright at the stance height
        self.scene.robot.spawn.articulation_props.fix_root_link = True
        pose = self.events.reset_base.params["pose_range"]
        pose["z"], pose["roll"], pose["pitch"] = (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
        # the legs at their default pose, their reward terms off
        self.actions.joint_pos.scale = 0.0
        for name, term in list(vars(self.rewards.legs).items()):
            if isinstance(term, RewTerm):
                setattr(self.rewards.legs, name, None)
        # arm goals from the first step, at full residual
        self.warm_start_deadline_steps = 1
        arm = self.commands.arm_targets
        arm.arm_goal_ramp_steps = 0
        arm.curriculum = False
        arm.curriculum_drop = 0.0  # the pool: the standing reach only
        arm.world_frame_prob = 0.0
        arm.wait_for_release = False
        # no reward share
        share = self.commands.reward_share
        share.lambda_legs_range = (0.0, 0.0)
        share.lambda_arms_range = (0.0, 0.0)
        self.reward_share_terms = {"legs": [], "arms": ARM_TRACKING_TERMS}
        self.sync_derived()
