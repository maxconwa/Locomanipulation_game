"""Each agent's goal (stage 1) and command (stage 2), from the clip or sampled.

Stage-1 goals use SuperMimic's goal window (``NUM_GOAL_FRAMES`` reference frames
``GOAL_FRAME_STRIDE`` steps apart, clamped to the clip's last frame):

- legs: per frame the 12 leg joints' targets ``[pos, vel]``, then the reference pelvis
  orientation relative to the robot's (rot6d per frame), as SuperMimic's actor goal;
- arms: per frame the torso's and 14 arm joints' targets ``[pos, vel]``, then per frame
  both tool frames' reference poses in the reference pelvis frame (position + rot6d).

Stage-2 commands: legs ``[vx, vy, wz]`` (pelvis frame, m/s, rad/s); arms both tool
frames' poses in the pelvis frame (position + rot6d each, 18). ``CommandProcess`` is
their law (``config.CommandSamplingCfg``), run by the world model and the sim alike.

The clip's velocity command at frame ``t`` of a clip spanning frames ``[s, e)`` of the
concatenated motion is the mean of the reference root's world linear and angular
velocity over frames ``clamp(t + k, s, e - 1)``, ``k = -12 ... 12`` (edge frames
repeated, never another clip's), rotated into the reference pelvis frame at ``t``:
``[v_x, v_y, w_z]``, then clamped to the sampled command ranges.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse
from supermimic.representations import (
  assemble_anchor_window,
  goal_window_indices,
  motion_anchor_window,
)

from h12_train.marl.config import (
  ARM_JOINTS,
  EE_DIM,
  GRASP_OFFSET,
  LEG_JOINTS,
  PELVIS,
  WRISTS,
  CommandSamplingCfg,
)

if TYPE_CHECKING:
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

_FK_CHUNK = 4096  # frames per forward-kinematics batch when tabulating
_VEL_CHUNK = 65536  # frames per batch of the velocity window mean
# Frames in the clip velocity command's centred window, as SuperMimic's VelocityTaskCfg.
CLIP_VEL_WINDOW = 25


def rot6d_from_matrix(mat: torch.Tensor) -> torch.Tensor:
  """Return the first two columns of each rotation matrix, row-major, (..., 6)."""
  return mat[..., :2].flatten(-2)


def ee_in_pelvis(
  body_pos: torch.Tensor, body_rot: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return both tool frames' positions (..., 2, 3) and rotations (..., 2, 3, 3) in the pelvis frame.

  ``body_pos`` (..., B, 3) and ``body_rot`` (..., B, 3, 3) are the tracked bodies in any
  common frame (world for the robot or the reference).
  """
  rp = body_rot[..., PELVIS, :, :]
  pp = body_pos[..., PELVIS, :]
  rw = body_rot[..., list(WRISTS), :, :]
  pw = body_pos[..., list(WRISTS), :]
  offset = torch.tensor(GRASP_OFFSET, device=body_pos.device, dtype=body_pos.dtype)
  p_ee = pw + (rw @ offset)
  rel_p = (
    rp.transpose(-1, -2).unsqueeze(-3) @ (p_ee - pp.unsqueeze(-2)).unsqueeze(-1)
  )[..., 0]
  rel_r = rp.transpose(-1, -2).unsqueeze(-3) @ rw
  return rel_p, rel_r


def ee_features(rel_p: torch.Tensor, rel_r: torch.Tensor) -> torch.Tensor:
  """Return tool-frame poses as position + rot6d, (..., 2, 9)."""
  return torch.cat([rel_p, rot6d_from_matrix(rel_r)], dim=-1)


def clip_bounds(
  motion: MotionLoader, frames: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return each frame's clip's first and last frame in the concatenated motion."""
  ends = motion.motion_ends  # exclusive, sorted
  clip = torch.searchsorted(ends, frames, right=True)
  starts = torch.cat([ends.new_zeros(1), ends[:-1]])
  return starts[clip], ends[clip] - 1


def clip_velocity(motion: MotionLoader, window: int = CLIP_VEL_WINDOW) -> torch.Tensor:
  """Return the clip velocity command ``[v_x, v_y, w_z]`` of every frame (module docstring), unclamped."""
  device = motion.root_lin_vel_w.device
  offsets = torch.arange(window, device=device) - window // 2
  out = []
  for start in range(0, motion.time_step_total, _VEL_CHUNK):
    t = torch.arange(
      start, min(start + _VEL_CHUNK, motion.time_step_total), device=device
    )
    lo, hi = clip_bounds(motion, t)
    idx = torch.minimum(torch.maximum(t[:, None] + offsets, lo[:, None]), hi[:, None])
    quat = motion.root_quat_w[t]
    v_b = quat_apply_inverse(quat, motion.root_lin_vel_w[idx].mean(1))
    w_b = quat_apply_inverse(quat, motion.root_ang_vel_w[idx].mean(1))
    out.append(torch.stack([v_b[:, 0], v_b[:, 1], w_b[:, 2]], dim=-1))
  return torch.cat(out)


def velocity_bounds(
  cfg: CommandSamplingCfg, device
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return the sampled velocity command range ``(low, high)``, each (3,)."""
  lo = torch.tensor(
    [cfg.lin_vel_x[0], cfg.lin_vel_y[0], cfg.ang_vel_z[0]], device=device
  )
  hi = torch.tensor(
    [cfg.lin_vel_x[1], cfg.lin_vel_y[1], cfg.ang_vel_z[1]], device=device
  )
  return lo, hi


class ClipTables:
  """Per-frame tables of the motion: tool-frame poses and the clip velocity command."""

  def __init__(
    self,
    motion: MotionLoader,
    sampling: CommandSamplingCfg | None = None,
    exclude: torch.Tensor | None = None,
  ):
    """Tabulate both over every frame of ``motion``; velocities clamped to ``sampling``'s ranges.

    ``exclude`` (T,) bool marks frames never used as sampled tool-frame commands
    (``collision_mask``).
    """
    self.motion = motion
    device = motion.joint_pos.device
    chunks = []
    for start in range(0, motion.time_step_total, _FK_CHUNK):
      frames = torch.arange(
        start, min(start + _FK_CHUNK, motion.time_step_total), device=device
      )
      pos, quat, _, _ = motion.body_state(frames)
      chunks.append(ee_features(*ee_in_pelvis(pos, matrix_from_quat(quat))))
    self.ee = torch.cat(chunks)  # (T, 2, 9)
    # The frames sampled tool-frame commands are drawn from (``sample_commands``).
    front_x = None if sampling is None else sampling.ee_front_x
    keep = (
      torch.ones(self.ee.shape[0], dtype=torch.bool, device=device)
      if front_x is None
      else (self.ee[..., 0] >= front_x).all(-1)
    )
    self.ee_excluded_share = 0.0  # of the frames that pass ``ee_front_x``
    if exclude is not None:
      if exclude.shape[0] != keep.shape[0]:
        raise ValueError(
          f"the collision mask has {exclude.shape[0]} frames, the motion {keep.shape[0]}"
        )
      bad = keep & exclude.to(device)
      self.ee_excluded_share = float(bad.sum()) / max(float(keep.sum()), 1.0)
      keep = keep & ~bad
    self.ee_frames = keep.nonzero()[:, 0]
    if self.ee_frames.numel() == 0:
      raise ValueError(f"no clip frame has both tool frames {front_x} m in front")
    lo, hi = velocity_bounds(sampling or CommandSamplingCfg(), device)
    self.velocity = torch.minimum(
      torch.maximum(clip_velocity(motion), lo), hi
    )  # (T, 3)


def collision_mask(path: str, motion_files: list[str]) -> torch.Tensor:
  """Return the per-frame self-collision flags (bool) of ``motion_files`` concatenated in that order.

  ``path`` is a file from ``scripts/ee_collision_mask.py``; every motion file must be in it.
  """
  import numpy as np
  from pathlib import Path

  with np.load(path) as data:  # each access of an npz entry decompresses it again
    names, lengths, collide = data["names"], data["lengths"], data["collide"]
  ends = np.cumsum(lengths)
  where = {str(n): (e - k, e) for n, k, e in zip(names, lengths, ends)}
  parts = []
  for f in motion_files:
    stem = Path(f).stem
    if stem not in where:
      raise ValueError(f"{path} has no entry for {stem}")
    a, b = where[stem]
    parts.append(collide[a:b])
  return torch.from_numpy(np.concatenate(parts).astype(bool))


def reference_aux_state(motion: MotionLoader, times: torch.Tensor) -> torch.Tensor:
  """Return the reference root pose ``[pos, quat]`` (7) at ``times``, as stage 1's robot on the clip."""
  return torch.cat([motion.root_pos_w[times], motion.root_quat_w[times]], dim=-1)


def legs_goal(
  motion: MotionLoader, times: torch.Tensor, aux_state: torch.Tensor
) -> torch.Tensor:
  """Return the legs' stage-1 goal at ``times`` for robots at ``aux_state`` (root pose)."""
  idx = goal_window_indices(motion, times)
  content = torch.cat(
    [motion.joint_pos[idx][..., LEG_JOINTS], motion.joint_vel[idx][..., LEG_JOINTS]],
    dim=-1,
  ).flatten(1)
  target_pos, target_quat = motion_anchor_window(motion, times)
  _, rel_ori = assemble_anchor_window(
    aux_state[..., :3], aux_state[..., 3:7], target_pos, target_quat
  )
  return torch.cat([content, rel_ori], dim=-1)


def arms_goal(tables: ClipTables, times: torch.Tensor) -> torch.Tensor:
  """Return the arms' stage-1 goal at ``times``: torso and arm targets, tool-frame poses."""
  motion = tables.motion
  idx = goal_window_indices(motion, times)
  content = torch.cat(
    [motion.joint_pos[idx][..., ARM_JOINTS], motion.joint_vel[idx][..., ARM_JOINTS]],
    dim=-1,
  ).flatten(1)
  return torch.cat([content, tables.ee[idx].flatten(1)], dim=-1)


def ee_window(tables: ClipTables, times: torch.Tensor) -> torch.Tensor:
  """Return the reference tool-frame poses over the goal window, flattened."""
  return tables.ee[goal_window_indices(tables.motion, times)].flatten(1)


def clip_commands(
  tables: ClipTables, times: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Return the clip's own stage-2 commands at ``times``: velocity (3) and tool frames (18)."""
  return tables.velocity[times], tables.ee[times].flatten(1)


def sample_commands(
  tables: ClipTables, n: int, cfg: CommandSamplingCfg, device: str | torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
  """Sample ``n`` stage-2 commands: velocities uniform in range (some zero), tool-frame
  poses of a random clip frame of ``tables.ee_frames`` (both arms from the same frame)."""
  lo, hi = velocity_bounds(cfg, device)
  vel = lo + (hi - lo) * torch.rand(n, 3, device=device)
  if cfg.slow_prob > 0.0:
    span = torch.tensor(
      [cfg.slow_lin_vel, cfg.slow_lin_vel, cfg.slow_ang_vel], device=device
    )
    slow = span * (2 * torch.rand(n, 3, device=device) - 1)
    slow = torch.maximum(torch.minimum(slow, hi), lo)
    slow = torch.where(
      torch.rand(n, 3, device=device) < cfg.slow_axis_zero_prob, 0.0, slow
    )
    vel = torch.where(torch.rand(n, 1, device=device) < cfg.slow_prob, slow, vel)
  vel = torch.where(torch.rand(n, 1, device=device) < cfg.stand_prob, 0.0, vel)
  frames = tables.ee_frames[
    torch.randint(0, tables.ee_frames.shape[0], (n,), device=device)
  ]
  return vel, tables.ee[frames].flatten(1)


COMMAND_DIMS = {"legs": 3, "arms": 2 * EE_DIM}


class CommandProcess:
  """The stage-2 command law of ``n`` envs (``config.CommandSamplingCfg``), in place.

  ``vel`` (n, 3) and ``ee`` (n, 18) are the commands, ``clip`` (n,) 1.0 on the rows of a
  clip segment. Rows are selected by masks, not indices, so the world model's compiled
  step can run it. Rows where ``always_clip`` (n,) is 1.0 are clip rows in every
  segment (the distillation rows, ``CommandSamplingCfg.distill_share``).
  """

  def __init__(
    self, tables: ClipTables, cfg: CommandSamplingCfg, n: int, dt: float, device
  ):
    """Start a segment on every row; ``dt`` is the control step, s."""
    self.tables, self.cfg, self.n, self.device = tables, cfg, n, device
    self.end_prob = dt / cfg.resample_s
    self.always_clip = torch.zeros(n, device=device)
    self.start_all()

  def start_all(self) -> None:
    """Start a new segment on every row, without reading the previous commands.

    The world model's captured update calls this first in each rollout, so nothing it
    reads predates the capture.
    """
    self.vel, self.ee = sample_commands(self.tables, self.n, self.cfg, self.device)
    self.clip = torch.maximum(
      (torch.rand(self.n, device=self.device) < self.cfg.clip_command_prob).float(),
      self.always_clip,
    )

  def start(self, mask: torch.Tensor) -> None:
    """Start a new segment on the rows where ``mask`` (n,) is nonzero."""
    m = (mask > 0).float()
    vel, ee = sample_commands(self.tables, self.n, self.cfg, self.device)
    clip = torch.maximum(
      (torch.rand(self.n, device=self.device) < self.cfg.clip_command_prob).float(),
      self.always_clip,
    )
    self.clip = m * clip + (1 - m) * self.clip
    self.vel = m[:, None] * vel + (1 - m[:, None]) * self.vel
    self.ee = m[:, None] * ee + (1 - m[:, None]) * self.ee

  def tick(self) -> None:
    """End each row's segment with probability ``dt / resample_s`` and start a new one there."""
    self.start((torch.rand(self.n, device=self.device) < self.end_prob).float())

  def refresh(self, times: torch.Tensor) -> None:
    """Set the clip rows' commands to the clip's own at motion frames ``times``."""
    clip_vel, clip_ee = clip_commands(self.tables, times)
    c = self.clip[:, None]
    self.vel = c * clip_vel + (1 - c) * self.vel
    self.ee = c * clip_ee + (1 - c) * self.ee
