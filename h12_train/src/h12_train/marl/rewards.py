"""Differentiable per-agent rewards on the world model's predicted state.

Every reward is ``dt * sum(terms)`` like ``supermimic.utils.tracking_reward``; kernels are
``weight * exp(-err / std^2)`` with ``err`` a squared error averaged over bodies. Each
agent's reward also carries its estop penalties (``estop_penalties``) on its own joints,
in both stages.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.utils.lab_api.math import matrix_from_quat
from supermimic.utils.helpers import rot6d_to_matrix, rotation_error_magnitude
from supermimic.utils.tracking_reward import _reanchor_targets, tracking_reward

from h12_train.marl.config import (
  AGENTS,
  ANKLE_GROUND_HEIGHT,
  FEET,
  JOINT_SLICES,
  LEG_BODIES,
  PELVIS,
  UPPER_BODIES,
  CommandRewardCfg,
  EstopPenaltyCfg,
  ImitationRewardCfg,
  Kernel,
)
from h12_train.marl.goals import ee_in_pelvis


@dataclass(frozen=True)
class JointLimits:
  """Per-joint tensors (entity order) of the PD gains and golem_safety's estop limits."""

  kp: torch.Tensor  # N m/rad
  kd: torch.Tensor  # N m s/rad
  dq: torch.Tensor  # rad/s, estop |dq|
  tau: torch.Tensor  # N m, estop |tau|
  effort: torch.Tensor  # N m, the actuator's force limit
  q_low: torch.Tensor  # rad, estop position range
  q_high: torch.Tensor

  @staticmethod
  def for_joints(names, device) -> JointLimits:
    """Return the limits of joints ``names`` from ``robot.h12_constants``."""
    from h12_train.robot.h12_constants import ESTOP_LIMITS, actuator

    def t(values):
      """Return ``values`` as a float tensor on ``device``."""
      return torch.tensor(values, dtype=torch.float32, device=device)

    acts = [actuator(n) for n in names]
    return JointLimits(
      kp=t([a.kp for a in acts]),
      kd=t([a.kd for a in acts]),
      dq=t([ESTOP_LIMITS[n].dq for n in names]),
      tau=t([ESTOP_LIMITS[n].tau for n in names]),
      effort=t([a.effort for a in acts]),
      q_low=t([ESTOP_LIMITS[n].q_low for n in names]),
      q_high=t([ESTOP_LIMITS[n].q_high for n in names]),
    )


def estop_ratios(
  limits: JointLimits,
  q: torch.Tensor,
  dq: torch.Tensor,
  dq_next: torch.Tensor,
  target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return ``|dq_next| / dq_estop`` and the PD torque demand ``|kp (target - q) - kd dq| / tau_estop``, per joint.

  ``q``, ``dq`` are the state before the step (the first substep's), ``dq_next`` the
  state after it, ``target`` the clamped position target of the step (rad).
  """
  demand = limits.kp * (target - q) - limits.kd * dq
  return dq_next.abs() / limits.dq, demand.abs() / limits.tau


def estop_position_depth(
  limits: JointLimits, q: torch.Tensor, margin: float
) -> torch.Tensor:
  """Return, per joint, how deep ``q`` is in the ``margin`` rad band before its nearer estop position limit.

  0 when the joint is more than ``margin`` inside the range, 1 at the limit, above 1 past it.
  """
  room = torch.minimum(q - limits.q_low, limits.q_high - q)
  return (margin - room).clamp(min=0) / margin


def estop_penalties(
  cfg: EstopPenaltyCfg,
  vel_ratio: torch.Tensor,
  tau_ratio: torch.Tensor,
  pos_depth: torch.Tensor | None = None,
) -> torch.Tensor:
  """Return each agent's estop penalty (B, 2), on its own joints: weighted excess past the margin.

  ``pos_depth`` is ``estop_position_depth`` of the predicted next positions (None: no position term).
  """
  vel = (vel_ratio - cfg.margin).clamp(min=0)
  tau = (tau_ratio - cfg.margin).clamp(min=0)
  cost = cfg.velocity * vel + cfg.torque * tau
  if pos_depth is not None and cfg.position != 0.0:
    cost = cost + cfg.position * pos_depth
  return torch.stack([cost[..., JOINT_SLICES[a]].sum(-1) for a in AGENTS], dim=-1)


def _k(err: torch.Tensor, kernel: Kernel) -> torch.Tensor:
  """Return ``weight * exp(-err / std^2)``."""
  return kernel.weight * torch.exp(-err / kernel.std**2)


def _in_pelvis(pos: torch.Tensor, rot: torch.Tensor, ids: tuple[int, ...]):
  """Return bodies ``ids`` in the pelvis frame: positions (..., n, 3), rotations (..., n, 3, 3)."""
  rp_t = rot[..., PELVIS, :, :].transpose(-1, -2).unsqueeze(-3)
  rel_p = (
    rp_t @ (pos[..., list(ids), :] - pos[..., PELVIS : PELVIS + 1, :]).unsqueeze(-1)
  )[..., 0]
  return rel_p, rp_t @ rot[..., list(ids), :, :]


def imitation_rewards(
  cfg: ImitationRewardCfg,
  aux_state: torch.Tensor,
  pos: torch.Tensor,
  rot: torch.Tensor,
  lin_vel: torch.Tensor,
  ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  estop: torch.Tensor | None = None,
) -> torch.Tensor:
  """Return ``(B, 3)``: the legs', arms' and team (SuperMimic tracking) rewards.

  ``pos``/``rot``/``lin_vel``/``ang_vel`` are the predicted tracked bodies (world), the
  ``target_*`` the reference's; ``aux_state`` is the predicted root pose; ``estop``
  (B, 2) each agent's ``estop_penalties``, added to its own reward.
  """
  team = tracking_reward(
    aux_state,
    pos,
    rot,
    lin_vel,
    ang_vel,
    joint_state,
    action,
    last_action,
    target_pos,
    target_quat,
    target_lin_vel,
    target_ang_vel,
    soft_joint_pos_limits,
    dt,
  )
  tgt_pos, tgt_rot = _reanchor_targets(
    target_pos, target_quat, aux_state[..., :3], aux_state[..., 3:7]
  )
  ref_rot = matrix_from_quat(target_quat)
  legs = list(LEG_BODIES)
  legs_r = (
    _k(
      torch.sum((pos[..., PELVIS, :] - target_pos[..., PELVIS, :]) ** 2, -1),
      cfg.legs_root_pos,
    )
    + _k(
      rotation_error_magnitude(rot[..., PELVIS, :, :], ref_rot[..., PELVIS, :, :]) ** 2,
      cfg.legs_root_ori,
    )
    + _k(
      torch.sum((pos[..., legs, :] - tgt_pos[..., legs, :]) ** 2, -1).mean(-1),
      cfg.legs_body_pos,
    )
    + _k(
      (
        rotation_error_magnitude(rot[..., legs, :, :], tgt_rot[..., legs, :, :]) ** 2
      ).mean(-1),
      cfg.legs_body_ori,
    )
    + _k(
      torch.sum((lin_vel[..., legs, :] - target_lin_vel[..., legs, :]) ** 2, -1).mean(
        -1
      ),
      cfg.legs_body_lin_vel,
    )
    + _k(
      torch.sum((ang_vel[..., legs, :] - target_ang_vel[..., legs, :]) ** 2, -1).mean(
        -1
      ),
      cfg.legs_body_ang_vel,
    )
  )
  rob_p, rob_r = _in_pelvis(pos, rot, UPPER_BODIES)
  ref_p, ref_r = _in_pelvis(target_pos, ref_rot, UPPER_BODIES)
  rob_ee_p, rob_ee_r = ee_in_pelvis(pos, rot)
  ref_ee_p, ref_ee_r = ee_in_pelvis(target_pos, ref_rot)
  arms_r = (
    _k(torch.sum((rob_p - ref_p) ** 2, -1).mean(-1), cfg.arms_body_pos)
    + _k((rotation_error_magnitude(rob_r, ref_r) ** 2).mean(-1), cfg.arms_body_ori)
    + _k(torch.sum((rob_ee_p - ref_ee_p) ** 2, -1).mean(-1), cfg.arms_ee_pos)
    + _k((rotation_error_magnitude(rob_ee_r, ref_ee_r) ** 2).mean(-1), cfg.arms_ee_ori)
  )
  if estop is not None:
    legs_r = legs_r + estop[..., 0]
    arms_r = arms_r + estop[..., 1]
  return torch.stack([dt * legs_r, dt * arms_r, team], dim=-1)


def _penalties(
  cfg: CommandRewardCfg,
  agent: str,
  joint_pos: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
) -> torch.Tensor:
  """Return one agent's action-rate and joint-limit penalty on its own joints (negative)."""
  sl = JOINT_SLICES[agent]
  rate = torch.sum((action[..., sl] - last_action[..., sl]) ** 2, -1)
  lo, hi = soft_joint_pos_limits[sl].unbind(-1)
  q = joint_pos[..., sl]
  limit = ((lo - q).clamp(min=0) + (q - hi).clamp(min=0)).sum(-1)
  return cfg.action_rate * rate + cfg.joint_limit * limit


def command_rewards(
  cfg: CommandRewardCfg,
  v_b: torch.Tensor,
  w_b: torch.Tensor,
  pos: torch.Tensor,
  rot: torch.Tensor,
  joint_pos: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  vel_command: torch.Tensor,
  ee_command: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  estop: torch.Tensor | None = None,
  lin_vel: torch.Tensor | None = None,
  ang_vel: torch.Tensor | None = None,
) -> torch.Tensor:
  """Return ``(B, 3)``: the legs', arms' and (zero) team rewards on the command error.

  ``v_b``/``w_b`` are the pelvis twist in the pelvis frame; ``pos``/``rot`` the tracked
  bodies; ``ee_command`` (B, 18) the tool-frame goals as position + rot6d per arm;
  ``estop`` (B, 2) each agent's ``estop_penalties``; ``lin_vel``/``ang_vel`` the tracked
  bodies' world velocities, needed when ``cfg.foot_clearance`` or ``cfg.stand_still`` is nonzero.
  """
  legs = (
    _k(torch.sum((v_b[..., :2] - vel_command[..., :2]) ** 2, -1), cfg.legs_lin_vel_xy)
    + _k((w_b[..., 2] - vel_command[..., 2]) ** 2, cfg.legs_ang_vel_z)
    + _k(
      torch.sum((v_b[..., :2] - vel_command[..., :2]) ** 2, -1),
      cfg.legs_lin_vel_xy_fine,
    )
    + _k((w_b[..., 2] - vel_command[..., 2]) ** 2, cfg.legs_ang_vel_z_fine)
    + _penalties(cfg, "legs", joint_pos, action, last_action, soft_joint_pos_limits)
  )
  goal = ee_command.unflatten(-1, (2, 9))
  goal_rot = rot6d_to_matrix(goal[..., 3:])
  ee_p, ee_r = ee_in_pelvis(pos, rot)
  arms = (
    _k(torch.sum((ee_p - goal[..., :3]) ** 2, -1).mean(-1), cfg.arms_ee_pos)
    + _k((rotation_error_magnitude(ee_r, goal_rot) ** 2).mean(-1), cfg.arms_ee_ori)
    + _penalties(cfg, "arms", joint_pos, action, last_action, soft_joint_pos_limits)
  )
  if cfg.foot_clearance != 0.0:
    assert lin_vel is not None and ang_vel is not None
    legs = legs + cfg.foot_clearance * foot_clearance_cost(cfg, pos, lin_vel, ang_vel)
  if cfg.stand_still != 0.0:
    assert lin_vel is not None
    standing = (vel_command.abs().sum(-1) == 0).float()
    speed = torch.sqrt((lin_vel[..., list(FEET), :] ** 2).sum(-1) + 1.0e-6).sum(-1)
    legs = legs + cfg.stand_still * standing * speed
  if estop is not None:
    legs = legs + estop[..., 0]
    arms = arms + estop[..., 1]
  return torch.stack([dt * legs, dt * arms, torch.zeros_like(legs)], dim=-1)


def foot_clearance_cost(
  cfg: CommandRewardCfg, pos: torch.Tensor, lin_vel: torch.Tensor, ang_vel: torch.Tensor
) -> torch.Tensor:
  """Return the foot-clearance cost (B,), summed over the feet (``CommandRewardCfg.foot_clearance``).

  ``pos``, ``lin_vel`` and ``ang_vel`` are the tracked bodies' world positions and
  velocities; the floor is z = 0.
  """
  feet = list(FEET)
  height = pos[..., feet, 2] - ANKLE_GROUND_HEIGHT
  deficit = (cfg.foot_clearance_height - height).clamp(
    min=0.0, max=cfg.foot_clearance_height
  )
  # sqrt(. + eps): the norm's gradient is undefined at a foot at rest.
  speed = (
    torch.sqrt((lin_vel[..., feet, :2] ** 2).sum(-1) + 1.0e-6)
    + cfg.foot_yaw_radius * ang_vel[..., feet, 2].abs()
  )
  return ((deficit / cfg.foot_clearance_height) ** 2 * speed).sum(-1)


def max_step_rewards(
  imitation: ImitationRewardCfg | None, command: CommandRewardCfg | None, dt: float
) -> torch.Tensor:
  """Return the analytic per-step reward ceiling of each agent's return (own + team), (2,)."""
  if imitation is not None:
    team = 0.5 + 0.5 + 4 * 1.0
    legs = sum(
      getattr(imitation, f).weight
      for f in imitation.__dataclass_fields__
      if f.startswith("legs")
    )
    arms = sum(
      getattr(imitation, f).weight
      for f in imitation.__dataclass_fields__
      if f.startswith("arms")
    )
    return dt * torch.tensor([legs + team, arms + team])
  assert command is not None
  legs = (
    command.legs_lin_vel_xy.weight
    + command.legs_ang_vel_z.weight
    + command.legs_lin_vel_xy_fine.weight
    + command.legs_ang_vel_z_fine.weight
  )
  arms = command.arms_ee_pos.weight + command.arms_ee_ori.weight
  return dt * torch.tensor([legs, arms])


def command_errors(
  motion_cmd,
  v_b: torch.Tensor,
  w_b: torch.Tensor,
  vel_command: torch.Tensor,
  ee_command: torch.Tensor,
) -> dict[str, torch.Tensor]:
  """Return the sim robots' per-env command errors: velocity (m/s), yaw rate (rad/s), tool-frame position (m) and orientation (rad).

  ``motion_cmd`` is mjlab's motion command, whose ``robot_body_*`` are the robot's
  tracked bodies; ``v_b``/``w_b`` the pelvis twist in the pelvis frame.
  """
  pos = motion_cmd.robot_body_pos_w
  rot = matrix_from_quat(motion_cmd.robot_body_quat_w)
  ee_p, ee_r = ee_in_pelvis(pos, rot)
  goal = ee_command.unflatten(-1, (2, 9))
  return {
    "vel_error": torch.norm(v_b[..., :2] - vel_command[..., :2], dim=-1),
    "yaw_rate_error": (w_b[..., 2] - vel_command[..., 2]).abs(),
    "ee_pos_error": torch.norm(ee_p - goal[..., :3], dim=-1).mean(-1),
    "ee_ori_error": rotation_error_magnitude(ee_r, rot6d_to_matrix(goal[..., 3:])).mean(
      -1
    ),
  }
