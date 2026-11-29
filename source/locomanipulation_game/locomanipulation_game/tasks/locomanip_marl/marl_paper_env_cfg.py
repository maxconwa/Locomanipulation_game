"""The paper's recipe: LocoManip-Marl-Direct-v0 (the reward share, marl_direct_env_cfg.py) with the legs seeing the arm
goals and helping reach them: LocoManip-Marl-Paper-v0.

On top of Marl-Direct (2026-11-29, user decisions):
- no explicit stance-height terms in the legs' reward: base_height (the pelvis-height band) and knee_standing (the
  knees near the default pose while standing) are off. Without them earlier legs-only runs crouched (AlwaysStepBand_s42:
  pelvis 0.77 m by 200k); here the arm goals that need the legs are the point;
- the legs' actor sees the arm goals: ee_targets (both wrists' pelvis-frame commands) and the arm_goal flag (0 while a
  pre-pose gantry holds the robot), the critic the flag too;
- the arms' actor sees the torso IMU (gyro, gravity) as the legs do, so it can see the base move;
- the arm goals (mdp.ArmTargetsCommand): half carry a hidden world flag (world_frame_prob; no observation, the critic's
  neither), world-fixed while the velocity command is still and riding on the pelvis while it walks; the first goal
  waits for a pre-pose gantry's release (wait_for_release); and the goal curriculum, level 1 (goals 10% of the way from
  the rest pose) to 10 (the full draw, and flagged goals drawn still at heights 0.6-1.8 m, past what standing reaches),
  moved by the share of goals reached at 5 cm / 20 deg.
"""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from . import mdp
from .locomanip_marl_env_cfg import ARM_COMMAND
from .marl_direct_env_cfg import MarlDirectEnvCfg

PAPER_WORLD_FRAME_PROB = 0.5


@configclass
class MarlPaperEnvCfg(MarlDirectEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # -- the legs' reward: no stance-height terms
        self.rewards.legs.base_height = None
        self.rewards.legs.knee_standing = None
        # -- the legs see the arm goals (set_legs_task and ArmsOnly dropped them)
        obs = self.observations
        obs.legs.arm_goal = ObsTerm(func=mdp.arm_goal_active, params={"command_name": ARM_COMMAND})
        obs.legs.ee_targets = ObsTerm(func=mdp.arm_targets_in_root_xyzw, params={"command_name": ARM_COMMAND})
        obs.critic.arm_goal = ObsTerm(func=mdp.arm_goal_active, params={"command_name": ARM_COMMAND})
        # -- the arms see the torso IMU, as the legs do (ARMS_DROPPED_OBS dropped it for the pinned pelvis)
        obs.arms.base_ang_vel = ObsTerm(func=mdp.lowstate_gyro)
        obs.arms.projected_gravity = ObsTerm(func=mdp.lowstate_projected_gravity)
        # -- the arm goals: the hidden world flag, the wait for the gantry's release, the goal curriculum
        arm = self.commands.arm_targets
        arm.world_frame_prob = PAPER_WORLD_FRAME_PROB
        arm.wait_for_release = True
        arm.curriculum = True
        self.sync_derived()


@configclass
class MarlPaperHeightEnvCfg(MarlPaperEnvCfg):
    """Ablation (2026-11-29, Paperv1_s42 never learned to step): the paper's recipe with the legs' stance-height terms
    (base_height, knee_standing) back as Marl-Direct has them. LocoManip-Marl-PaperHeight-v0."""

    def __post_init__(self):
        super().__post_init__()
        ref = MarlDirectEnvCfg()
        self.rewards.legs.base_height = ref.rewards.legs.base_height
        self.rewards.legs.knee_standing = ref.rewards.legs.knee_standing
        self.sync_derived()
