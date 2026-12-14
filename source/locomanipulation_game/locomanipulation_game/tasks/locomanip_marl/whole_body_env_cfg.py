"""The whole body as one agent: LocoManip-WholeBody-v0, the paper's monolithic baseline pi_wb.

The paper task (locomanip_marl_env_cfg.py) with one agent, "whole", for all 27 joints:
- its actions are the legs' 12 then the arms' 15, interpreted as the two agents' (the legs' joint targets about the
  standing pose, the arms' residual on their base controller);
- its observations are both agents' combined: the shared vector once, the legs' gait phase, both bodies' last
  actions, the wrists' poses and their errors to the goals; no lambdas;
- its reward is the sum of both bodies' rewards with lambda_U = lambda_L = 0: each body's own terms floored at 0,
  each body's fall and e-stop costs (env cfg.agent_bodies). Through the warm start it is the legs' reward alone,
  as the two-agent legs': the arms' reward (terms and costs) ramps in after the gate with the arms' residual
  (env cfg.warm_start_ramp_bodies). The run with the arms' reward in the sum from the first step never passed the
  gate (paper_results/200k_whole_body_final);
- through the warm start its policy is updated on its 12 leg action dimensions alone: the log-probability (the
  rollout's and the update's ratio, clipped surrogate and KL) is summed over them, and the 15 arm dimensions, which
  have no gain until the gate, are sampled and sent to the env but get no gradient, as the two-agent arms' frozen
  actor's (env cfg.warm_start_policy_action_dims). From the first rollout after the warm start's end it is updated
  on all 27;
- its critic sees the paper task's env state less the lambdas, one value head (no reward share).
Commands, curriculum (warm start included: the arm goals on the base controller alone until the legs follow their
commands), episodes,
randomization and the network sizes (agents/skrl_mappo_wholebody_cfg.yaml) are the paper task's.
"""

import math

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from . import mdp
from .locomanip_marl_env_cfg import (
    ARM_COMMAND,
    ARMS_ACTION,
    ARMS_INITIAL_STD,
    ARMS_MIN_STD,
    ARMS_OUTPUT_INIT_SCALE,
    LEGS_ACTION,
    LocoManipMarlEnvCfg,
    MarlObservationsCfg,
    _WRISTS,
)

LEG_DIMS, ARM_DIMS = 12, 15
# the legs' log std bounds (agents/skrl_mappo_cfg.yaml: std 0.05 .. 0.6), the arms' (std ARMS_MIN_STD .. 1.0)
LEGS_LOG_STD_BOUNDS = (-3.0, -0.51)
ARMS_LOG_STD_BOUNDS = (math.log(ARMS_MIN_STD), 0.0)


@configclass
class WholeBodyObservationsCfg:
    @configclass
    class WholeCfg(MarlObservationsCfg.ProprioCfg):
        """Both actors' observations: the shared vector once, then the legs' and the arms' own terms, no lambdas."""

        gait_phase = ObsTerm(func=mdp.gait_phase_sin, params={"command_name": "base_velocity"})
        gait_phase_cos = ObsTerm(func=mdp.gait_phase_cos, params={"command_name": "base_velocity"})
        legs_actions = ObsTerm(func=mdp.applied_action, params={"action_name": LEGS_ACTION})
        arms_actions = ObsTerm(func=mdp.applied_action, params={"action_name": ARMS_ACTION})
        wrist_poses = ObsTerm(func=mdp.body_pose_in_root_xyzw, params={"asset_cfg": _WRISTS})
        wrist_errors = ObsTerm(func=mdp.arm_target_error_in_root, params={"command_name": ARM_COMMAND})

    @configclass
    class CriticCfg(MarlObservationsCfg.CriticCfg):
        """The paper task's env state less the lambdas (pinned at 0)."""

        def __post_init__(self):
            super().__post_init__()
            self.reward_share = None

    whole: WholeCfg = WholeCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class WholeBodyEnvCfg(LocoManipMarlEnvCfg):
    possible_agents = ["whole"]
    action_spaces = {"whole": LEG_DIMS + ARM_DIMS}
    observation_spaces = {"whole": 1}
    observations: WholeBodyObservationsCfg = WholeBodyObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.agent_action_terms = {"whole": [LEGS_ACTION, ARMS_ACTION]}
        self.agent_bodies = {"whole": ["legs", "arms"]}
        self.warm_start_ramp_bodies = ["arms"]  # the legs' reward alone until the gate
        # and the policy updated on the legs' action dimensions alone until the gate
        self.warm_start_policy_action_dims = {"whole": [[1, LEG_DIMS], [0, ARM_DIMS]]}
        # the smoothness terms on the policy's mean action, as the two-agent legs' (one agent: the arms' too)
        self.smoothness_on_mean_action = ["whole"]
        # no reward share: both bodies' rewards are their own terms
        share = self.commands.reward_share
        share.lambda_legs_range = (0.0, 0.0)
        share.lambda_arms_range = (0.0, 0.0)
        # the two agents' initialisations and std bounds, per run of action dimensions (legs then arms; [value, count]
        # or [low, high, count]; scripts/skrl/train.py, recurrent.MarlRunner)
        self.policy_output_init_scale = {"whole": [[1.0, LEG_DIMS], [ARMS_OUTPUT_INIT_SCALE, ARM_DIMS]]}
        self.policy_initial_std = {"whole": [[None, LEG_DIMS], [ARMS_INITIAL_STD, ARM_DIMS]]}
        self.policy_log_std_bounds = {"whole": [[*LEGS_LOG_STD_BOUNDS, LEG_DIMS], [*ARMS_LOG_STD_BOUNDS, ARM_DIMS]]}
        self.sync_derived()
