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
FEET = (
  TRACKED_BODIES.index("left_ankle_roll_link"),
  TRACKED_BODIES.index("right_ankle_roll_link"),
)
# m: the ankle_roll_link frame's height above the floor with the sole flat on it (the
# MJCF's foot geometry: measured on the training model at the knees-bent keyframe, whose
# height puts the soles on the floor).
ANKLE_GROUND_HEIGHT = 0.0455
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

  The position term is on the predicted next ``q``: per joint, how deep it is inside the
  band of ``position_margin`` rad before the nearer estop position limit, as a share of
  the band (0 outside the band, 1 at the limit, more past it), summed and weighted. The
  estop range is 0.1 mm inside the MJCF's joint range, so a joint resting on its stop
  latches the estop.
  """

  margin: float = 0.9  # share of the estop limit where the penalties start
  velocity: float = -5.0  # per unit of |dq| / dq_estop past the margin
  torque: float = -5.0  # per unit of the torque demand / tau_estop past the margin
  position: float = 0.0  # per joint at its estop position limit; 0 turns the term off
  position_margin: float = 0.05  # rad before the limit where the position term starts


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
  # Second, narrow kernels on the same errors: the wide ones barely tell a 0.2 m/s
  # error from none, which is the whole of a slow command. Weight 0: off.
  legs_lin_vel_xy_fine: Kernel = Kernel(0.0, 0.15)  # m/s
  legs_ang_vel_z_fine: Kernel = Kernel(0.0, 0.15)  # rad/s
  arms_ee_pos: Kernel = Kernel(1.0, 0.1)  # m, pelvis frame
  arms_ee_ori: Kernel = Kernel(1.0, 0.4)  # rad
  action_rate: float = -0.1  # per agent, on its own raw action
  joint_limit: float = -2.0  # per agent, rad past its joints' soft limits
  estop: EstopPenaltyCfg = EstopPenaltyCfg()
  foot_clearance: float = 0.0
  """Legs: weight (negative to penalise) of the foot-clearance term, summed over the
  feet: ``(deficit / foot_clearance_height)^2 * speed``, where ``deficit`` is how far
  the ankle is below ``foot_clearance_height`` above its flat-footed height (0 once it
  is that high) and ``speed`` the ankle's horizontal speed (m/s) plus
  ``foot_yaw_radius`` times its yaw rate. A foot that slides or pivots on the floor pays
  its full speed; one that is planted, or lifted to the height, pays nothing."""
  foot_clearance_height: float = 0.08  # m above the flat-footed ankle height
  stand_still: float = 0.0
  """Legs: weight (negative to penalise) of both ankles' speed (m/s, summed) on the rows
  whose velocity command is exactly zero: a robot told to stand keeps its feet planted."""
  foot_yaw_radius: float = 0.1  # m per rad/s of foot yaw rate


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
  slow_prob: float = 0.0
  """Share of sampled velocity commands drawn from the slow ranges instead: uniform in
  +-``slow_lin_vel`` (x and y) and +-``slow_ang_vel`` (yaw), each axis then set to zero
  with probability ``slow_axis_zero_prob`` (a planner's commands are slow and often on
  one or two axes). ``stand_prob`` applies after it."""
  slow_lin_vel: float = 0.3  # m/s
  slow_ang_vel: float = 0.5  # rad/s
  slow_axis_zero_prob: float = 0.3
  resample_s: float = 3.0  # mean segment length, s
  clip_command_prob: float = 0.25  # share of segments that follow the clip
  prior_weight: float = 0.1  # latent-BC weight, as supermimic's latent_bc_weight
  distill_share: float = 0.0
  """Share of the sim envs that follow the clip for whole episodes (SuperMimic's
  distillation objective, its §4.5 and Appendix G): their commands are always the
  clip's, they end as stage 1's episodes do (pelvis height and tilt off the reference)
  or ``distill_reset_radius`` from the reference, and imagined rollouts that start
  within ``distill_radius`` of the reference keep the clip's commands and are scored by
  the stage-1 rewards (``ImitationRewardCfg``) and termination, not the command
  rewards. 0: every env and rollout follows the command law above."""
  distill_radius: float = 0.3  # m, pelvis to reference pelvis, at a rollout's start
  distill_reset_radius: float = 0.6  # m, ends a distillation env's episode in the sim
  residual_weight: float = 0.0
  """With a latent prior (``TwoAgentRunnerCfg.command_prior``): weight of the command
  encoder's mean squared residual on the prior's pre-tanh latent, on every row."""
  ee_front_x: float | None = None
  """m, pelvis frame. Sampled tool-frame commands come only from clip frames where both
  tool frames are at least this far in front of the pelvis (clip poses, so reachable);
  None: any clip frame. Clip segments keep the clip's own poses."""
  ee_collision_mask: str | None = None
  """A file from ``scripts/ee_collision_mask.py``: sampled tool-frame commands skip the
  clip frames whose arm pose self-collides on a standing robot. None: no such filter."""
  fall_height: float = 0.6  # m, pelvis height below which an episode ends
  fall_tilt: float = 1.0  # rad, pelvis tilt past which an episode ends


@dataclass(frozen=True)
class RandomisationCfg:
  """Stage-2 sim randomisation on top of the task's own; every default is off.

  The task already randomises foot friction, the torso's COM and the encoder bias, which
  the world model reads as its sim context. What this adds, the world model does not
  see: it fits the mean over them and the spread stays in its error. Gains and inertia
  are drawn per env at startup. The delay is on the position target, between the action
  term and the actuator: each env holds one lag for ``action_delay_hold_s`` and then
  draws another.
  """

  action_delay_steps: tuple[int, int] = (0, 0)  # physics steps (5 ms) a target is late
  action_delay_hold_s: float = 5.0  # s an env keeps one lag
  kp_scale: tuple[float, float] = (1.0, 1.0)  # of every actuator's kp
  kd_scale: tuple[float, float] = (1.0, 1.0)  # of every actuator's kd
  mass_scale: tuple[float, float] = (1.0, 1.0)  # of every body's mass and inertia

  @property
  def active(self) -> bool:
    """Whether any term differs from the nominal sim."""
    return self != RandomisationCfg(action_delay_hold_s=self.action_delay_hold_s)
