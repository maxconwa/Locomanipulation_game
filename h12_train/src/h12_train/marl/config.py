"""The two-agent split of the H1-2 and every reward weight, kernel width and command range.

The legs agent drives the 12 leg joints (entity indices 0-11), the arms agent the torso
and the 14 arm joints (12-26), so the concatenated action ``[legs, arms]`` is the
entity's (Unitree's) joint order, which the world model and the env's single
``joint_pos`` action term take as is.
"""

from __future__ import annotations

from dataclasses import dataclass

from h12_train.tasks import TRACKED_BODIES

AGENTS = ("legs", "arms")
NUM_JOINTS = 27
LEG_JOINTS = slice(0, 12)
ARM_JOINTS = slice(12, 27)  # torso_joint, then the left and right arm
ACTION_DIMS = {"legs": 12, "arms": 15}
JOINT_SLICES = {"legs": LEG_JOINTS, "arms": ARM_JOINTS}

# Tracked bodies (tasks.TRACKED_BODIES) by role, as indices into that tuple.
PELVIS = TRACKED_BODIES.index("pelvis")
LEG_BODIES = tuple(
  TRACKED_BODIES.index(n)
  for n in (
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
  )
)
UPPER_BODIES = tuple(
  TRACKED_BODIES.index(n)
  for n in (
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
  )
)
WRISTS = (
  TRACKED_BODIES.index("left_wrist_yaw_link"),
  TRACKED_BODIES.index("right_wrist_yaw_link"),
)
# m, wrist_yaw_link frame: the Magpie tool frame (site <side>_grasp_frame), the arms'
# end effector. Its orientation is the wrist link's.
GRASP_OFFSET = (0.231991, 0.0, 0.000625)
EE_DIM = 9  # per end effector: position (3, m) then rot6d (6)


@dataclass(frozen=True)
class Kernel:
  """One Gaussian-kernel reward term, ``weight * exp(-err^2 / std^2)``."""

  weight: float
  std: float


@dataclass(frozen=True)
class EstopPenaltyCfg:
  """Soft penalties that keep each agent's own joints inside golem_safety's estop limits.

  Per joint, the excess of ``|dq| / dq_estop`` and of the PD torque demand
  ``|kp (target - q) - kd dq| / tau_estop`` over ``margin`` (``robot.h12_constants.ESTOP_LIMITS``)
  is summed over the agent's joints and weighted. The velocity is the predicted next
  state's; the torque demand is the first substep's: the state before the step and the
  clamped target of the step's action.
  """

  margin: float = 0.9  # share of the estop limit where the penalties start
  velocity: float = -5.0  # per unit of |dq| / dq_estop past the margin
  torque: float = -5.0  # per unit of the torque demand / tau_estop past the margin


@dataclass(frozen=True)
class ImitationRewardCfg:
  """Stage-1 per-agent reward terms; each agent also gets SuperMimic's tracking reward.

  The team reward is ``supermimic.utils.tracking_reward`` unchanged (pelvis 0.5/0.3 m,
  0.5/0.4 rad; all bodies 1.0 each at 0.3 m, 0.4 rad, 1 m/s, 3.14 rad/s; action rate
  -0.1, joint limits -2.0). The legs' terms are its kernels on the pelvis and the six
  leg bodies; the arms' are kernels on the torso and arm bodies and the two tool frames
  in the pelvis frame.
  """

  legs_root_pos: Kernel = Kernel(0.5, 0.3)
  legs_root_ori: Kernel = Kernel(0.5, 0.4)
  legs_body_pos: Kernel = Kernel(1.0, 0.3)
  legs_body_ori: Kernel = Kernel(1.0, 0.4)
  legs_body_lin_vel: Kernel = Kernel(1.0, 1.0)
  legs_body_ang_vel: Kernel = Kernel(1.0, 3.14)
  arms_body_pos: Kernel = Kernel(1.0, 0.15)
  arms_body_ori: Kernel = Kernel(1.0, 0.4)
  arms_ee_pos: Kernel = Kernel(1.0, 0.1)
  arms_ee_ori: Kernel = Kernel(0.5, 0.4)
  estop: EstopPenaltyCfg = EstopPenaltyCfg()


@dataclass(frozen=True)
class CommandRewardCfg:
  """Stage-2 per-agent reward terms: the command error itself, plus penalties."""

  legs_lin_vel_xy: Kernel = Kernel(1.0, 0.5)  # m/s, pelvis frame
  legs_ang_vel_z: Kernel = Kernel(1.0, 0.5)  # rad/s
  arms_ee_pos: Kernel = Kernel(1.0, 0.1)  # m, pelvis frame
  arms_ee_ori: Kernel = Kernel(1.0, 0.4)  # rad
  action_rate: float = -0.1  # per agent, on its own raw action
  joint_limit: float = -2.0  # per agent, rad past its joints' soft limits
  estop: EstopPenaltyCfg = EstopPenaltyCfg()


@dataclass(frozen=True)
class CommandSamplingCfg:
  """The stage-2 command law, one for the world model and the sim (``goals.CommandProcess``).

  Each env's commands come in segments. A segment starts at an episode start (in the
  sim) or a rollout start (in the world model) and ends with probability
  ``dt / resample_s`` every step, a geometric duration of mean ``resample_s``, when a
  new one starts. A new segment is, with probability ``clip_command_prob``, a clip
  segment: its commands are the clip's own (velocity and tool-frame poses at the env's
  current motion frame, every step), and on its rows the command latent is pulled toward
  the stage-1 encoder's latent (the prior). Otherwise it samples one velocity (uniform in
  the ranges, zero with ``stand_prob``) and the tool-frame poses of a random clip frame,
  held for the segment. Clip velocity commands are clamped to the same ranges.
  """

  lin_vel_x: tuple[float, float] = (-0.5, 1.5)  # m/s
  lin_vel_y: tuple[float, float] = (-0.5, 0.5)  # m/s
  ang_vel_z: tuple[float, float] = (-1.0, 1.0)  # rad/s
  stand_prob: float = 0.1  # share of sampled velocity commands set to zero
  resample_s: float = 3.0  # mean segment length, s
  clip_command_prob: float = 0.25  # share of segments that follow the clip
  prior_weight: float = 0.1  # latent-BC weight, as supermimic's latent_bc_weight
  fall_height: float = 0.6  # m, pelvis height below which an episode ends
  fall_tilt: float = 1.0  # rad, pelvis tilt past which an episode ends
