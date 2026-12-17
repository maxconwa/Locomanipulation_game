"""The paper's recipe: LocoManip-Marl-Direct-v0 (the reward share, marl_direct_env_cfg.py) with the legs seeing the arm
goals and helping reach them: LocoManip-Marl-Paper-v0.

On top of Marl-Direct (2026-11-29, user decisions):
- no pelvis-height term in the legs' reward: base_height (the pelvis-height band) is off, so the legs may lower the
  pelvis for the arm goals that need it. knee_standing (the knees near the default pose while standing) stays: with
  both off (Paperv1, 11-29) neither seed learned to step (cos 0.23-0.27 at 45k vs 0.82, a deep crouch), and the user
  put knee_standing back;
- the legs' actor sees the arm goals: ee_targets (both wrists' pelvis-frame commands; the wrists' rest pose while a
  pre-pose gantry lowers the robot and between goals). No arm_goal flag for the legs or the critic (user, 11-29);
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
        # -- the legs' reward: no pelvis-height band (knee_standing stays)
        self.rewards.legs.base_height = None
        # -- the legs see the arm goals (set_legs_task dropped them); no arm_goal flag: the goal is the rest pose then
        obs = self.observations
        obs.legs.ee_targets = ObsTerm(func=mdp.arm_targets_in_root_xyzw, params={"command_name": ARM_COMMAND})
        # -- the arms see the torso IMU, as the legs do (ARMS_DROPPED_OBS dropped it for the pinned pelvis)
        obs.arms.base_ang_vel = ObsTerm(func=mdp.lowstate_gyro)
        obs.arms.projected_gravity = ObsTerm(func=mdp.lowstate_projected_gravity)
        # -- the arm goals and the wrists' errors to them are given exactly: no observation noise on either (user
        # 2026-11-29; ArmsOnly keeps the walking task's uniform +-0.005 on wrist_errors)
        obs.arms.wrist_errors.noise = None
        # -- the arm goals: the hidden world flag, the wait for the gantry's release, the goal curriculum
        arm = self.commands.arm_targets
        arm.world_frame_prob = PAPER_WORLD_FRAME_PROB
        arm.wait_for_release = True
        arm.curriculum = True
        self.sync_derived()


@configclass
class MarlPaperHeightEnvCfg(MarlPaperEnvCfg):
    """Ablation (2026-11-29, Paperv1_s42 never learned to step): the paper's recipe with the pelvis-height band
    (base_height) back too, as Marl-Direct has it. LocoManip-Marl-PaperHeight-v0."""

    def __post_init__(self):
        super().__post_init__()
        ref = MarlDirectEnvCfg()
        self.rewards.legs.base_height = ref.rewards.legs.base_height
        self.sync_derived()
