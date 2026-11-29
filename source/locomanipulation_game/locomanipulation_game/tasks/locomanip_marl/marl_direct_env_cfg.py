"""The legs and the arms on one free-standing H1-2, each on its own task: LocoManip-Marl-Direct-v0.

The two agents coexist. Each has exactly the MDP of its own task, and nothing in either's task depends on the other's:
- the legs': LocoManip-LegsOnly-v0's (legs_only_env_cfg.py). The velocity command runs on its own timer, a fresh one
  every drawn 4-8 s as LegsOnly's navigation events draw it, and no arm goal zeroes it; the legs' observation, action
  and reward terms are LegsOnly's, none of them reading the arms' goals;
- the arms': LocoManip-ArmsOnly-v0's (arms_only_env_cfg.py): an arm goal every drawn 4-8 s from the first step, its
  trajectory, gravity offset, integral and residual, and ArmsOnly's observation and reward terms. The pelvis is free
  here and a goal rides on it (as every arm goal does, mdp.ArmTargetsCommand): the pose drawn is the pelvis-frame
  command for the whole goal, as on ArmsOnly's pinned pelvis, whatever the legs do.

On top of its own task's reward each agent gets a share of the other's command-following reward, with a weight drawn
per env at every episode reset (mdp.RewardShareCommand, commands.reward_share; uniform [0, 1] each, a range (v, v)
pins it): the legs lambda_legs times the arms' wrist tracking terms (ARM_TRACKING_TERMS, as the arms weigh them, the
goal bonus included), the arms lambda_arms times the legs' velocity tracking terms (LEG_TRACKING_TERMS). Each agent's
reward is R_i = O_i + lambda_i T_j (LocoManipMarlEnv._get_rewards): O_i its own task's reward as in its own task
(floored at 0, plus the fall and trip costs), T_j the other's tracking terms as the other's reward manager computed
them this step, floored at 0. Each actor observes its own lambda, both critics both; each critic has a second head
for its agent's T_i, and agent i's advantage uses V_O_i + lambda_i V_T_j, the other agent's second head
(recurrent.RewardShareMAPPO). Logged as Episode_Reward/legs/share_of_arms_tracking,
Episode_Reward/arms/share_of_legs_tracking, Episode_Reward/tracking/{legs,arms} and RewardShare/lambda_*. At 0 and 0
the two rewards are exactly LegsOnly's and ArmsOnly's.

What the two share besides is the robot: the physics and a fall (it ends the episode and costs both
termination_penalty). A GOLEM e-stop trip costs only the agent whose joint tripped. Each actor's joint observation is
all 27 joints, and the critics' state is the whole robot's, as in both tasks.

The class extends ArmsOnlyEnvCfg for its arms' settings, frees the pelvis and gives the legs LegsOnly's task back.
"""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from locomanipulation_game.assets.h1_2 import LEGS_ACTION_SCALE

from . import mdp
from .arms_only_env_cfg import ArmsOnlyArmsRewardsCfg, ArmsOnlyEnvCfg
from .legs_only_env_cfg import LegsOnlyLegsRewardsCfg, set_legs_task
from .locomanip_marl_env_cfg import MarlCommandsCfg, MarlEventCfg, MarlObservationsCfg, MarlRewardsCfg


# each agent's command-following terms (its own reward manager's), which the other gets its lambda of
ARM_TRACKING_TERMS = [f"{side}_ee_{kind}" for side in ("left", "right") for kind in (
    "pos", "pos_k20", "pos_k5", "pos_k2", "quat_k200", "quat_k50", "pos_linear")] + ["goal_reached"]
LEG_TRACKING_TERMS = ["track_lin_vel_xy", "track_ang_vel_z"]
REWARD_SHARE = "reward_share"


def _lambdas(agents: list[str]) -> ObsTerm:
    return ObsTerm(func=mdp.reward_share_lambdas, params={"command_name": REWARD_SHARE, "agents": agents})


@configclass
class MarlDirectCommandsCfg(MarlCommandsCfg):
    reward_share = mdp.RewardShareCommandCfg()


@configclass
class MarlDirectObservationsCfg(MarlObservationsCfg):
    """Each actor sees its own lambda, the critics' state both."""

    @configclass
    class LegsCfg(MarlObservationsCfg.LegsCfg):
        reward_share = _lambdas(["legs"])

    @configclass
    class ArmsCfg(MarlObservationsCfg.ArmsCfg):
        reward_share = _lambdas(["arms"])

    @configclass
    class CriticCfg(MarlObservationsCfg.CriticCfg):
        reward_share = _lambdas(["legs", "arms"])

    legs: LegsCfg = LegsCfg()
    arms: ArmsCfg = ArmsCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class MarlDirectRewardsCfg(MarlRewardsCfg):
    legs: LegsOnlyLegsRewardsCfg = LegsOnlyLegsRewardsCfg()
    arms: ArmsOnlyArmsRewardsCfg = ArmsOnlyArmsRewardsCfg()


@configclass
class MarlDirectEnvCfg(ArmsOnlyEnvCfg):
    rewards: MarlDirectRewardsCfg = MarlDirectRewardsCfg()

    commands: MarlDirectCommandsCfg = MarlDirectCommandsCfg()
    observations: MarlDirectObservationsCfg = MarlDirectObservationsCfg()

    reward_share_terms: dict[str, list[str]] = {"legs": LEG_TRACKING_TERMS, "arms": ARM_TRACKING_TERMS}
    """Per agent, its command-following terms in its own reward manager: their sum (T_i, floored at 0) is what the
    other agent gets its share lambda of (the env reads it when commands.reward_share is there)."""

    def __post_init__(self):
        super().__post_init__()
        # the pelvis free, reset as the walking task's
        self.scene.robot.spawn.articulation_props.fix_root_link = False
        self.events.reset_base.params["pose_range"] = dict(MarlEventCfg().reset_base.params["pose_range"])
        # -- the legs: LegsOnly's task
        self.actions.joint_pos.scale = dict(LEGS_ACTION_SCALE)
        set_legs_task(self)
        # the velocity command on its own timer, LegsOnly's navigation events'
        arm = self.commands.arm_targets
        self.commands.base_velocity.resampling_time_range = arm.nav_time_range
        # -- the arms: ArmsOnly's task (the super class), its goals on the free pelvis and apart from the legs' task
        arm.independent_of_legs = True
        self.sync_derived()
