"""LocoManip-Marl-TabletopPose-v0: the Tabletop task (tabletop_env_cfg.py) with the legs' pose target made observable
and agreed with by the velocity tracking.

- The legs observe the pose target relative to the pelvis in its heading frame (dx, dy, dyaw), as a lidar odometry on
  the robot would give it: 10 Hz, 20-60 ms late, an offset per command of 1 cm and 0.5 deg, a little white noise; zero
  in the walking modes (mdp.ModalVelocityCommand's pose observation). It is the last term of the legs' observations;
  the critics see the true one, as their last term. The arms' observations are the Tabletop task's.
- In stand and pulse commands the tracking rewards' reference is the low-passed command plus 1.5 /s times the pose
  error in the pelvis's heading frame, bounded at 0.2 m/s and 0.4 rad/s: stepping back onto the target pays as
  tracking does. The policies, the gait clock and the warm-start gate's metrics keep the low-passed command.

The legs' observation layout differs from the paper's and Tabletop's: an export needs a deploy that builds the new term
(README.md's "The TabletopPose task"). scripts/skrl/widen_checkpoint.py turns a Tabletop checkpoint into one this task
can start from.
"""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from . import mdp
from .locomanip_marl_env_cfg import MarlObservationsCfg
from .tabletop_env_cfg import TabletopEnvCfg


@configclass
class TabletopPoseObservationsCfg(MarlObservationsCfg):
    @configclass
    class LegsCfg(MarlObservationsCfg.LegsCfg):
        # last, so a Tabletop checkpoint widens by appending (scripts/skrl/widen_checkpoint.py)
        pose_target = ObsTerm(func=mdp.pose_target_obs, params={"command_name": "base_velocity"})

    @configclass
    class CriticCfg(MarlObservationsCfg.CriticCfg):
        true_pose_target = ObsTerm(func=mdp.true_pose_target_error, params={"command_name": "base_velocity"})

    legs: LegsCfg = LegsCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TabletopPoseEnvCfg(TabletopEnvCfg):
    observations: TabletopPoseObservationsCfg = TabletopPoseObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        velocity = self.commands.base_velocity
        velocity.pose_obs = True
        velocity.pose_feedback_gain = 1.5
        self.sync_derived()
