"""Export the stage-2 actors as TorchScript, with an export.yaml describing their I/O.

Each ``<agent>.pt`` is ``forward(history, command) -> action``: ``history`` (B, H, 87)
is the proprio of the last H control steps, oldest first (index H - 1 the newest),
``command`` the agent's command; the proprio and command normalisers are inside. No
action clamp. ``export_yaml`` states the rest (``scripts/deploy_reference.py``).
"""

from __future__ import annotations

import copy
import datetime as dt

import torch
import torch.nn as nn

from h12_train.marl.actors import CommandActor
from h12_train.marl.config import (
  ACTION_DIMS,
  AGENTS,
  EE_DIM,
  GRASP_OFFSET,
  JOINT_SLICES,
  WRISTS,
  CommandSamplingCfg,
)
from h12_train.robot.h12_constants import (
  ESTOP_LIMITS,
  GOLEM_TARGET_LIMITS,
  H12_ACTION_SCALE,
  KNEES_BENT_KEYFRAME,
  actuator,
)
from h12_train.tasks import TRACKED_BODIES


class ExportedCommandActor(nn.Module):
  """A TorchScript-able copy of a ``CommandActor``'s deterministic path."""

  def __init__(self, actor: CommandActor):
    """Copy the normalisers, the command encoder and the frozen decoder to CPU."""
    super().__init__()
    self.obs_normalizer = copy.deepcopy(actor.imitation.obs_normalizer).cpu()
    self.decoder = copy.deepcopy(actor.imitation.decoder).cpu()
    self.command_normalizer = copy.deepcopy(actor.command_normalizer).cpu()
    self.command_encoder = copy.deepcopy(actor.command_encoder).cpu()
    self.proprio = bool(actor.proprio)
    self.decoder_cols = int(actor._decoder_cols)
    self.has_prior = actor.latent_prior is not None
    self.latent_prior = (
      copy.deepcopy(actor.latent_prior).cpu() if self.has_prior else nn.Identity()
    )

  def forward(self, history: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
    """Return the action for the proprio history (B, H, obs) and the command (B, C)."""
    hist = self.obs_normalizer(history).flatten(1)
    x = self.command_normalizer(command)
    if self.proprio:
      x = torch.cat([x, hist], dim=-1)
    u = self.command_encoder(x)
    recent = hist[:, hist.shape[1] - self.decoder_cols :]
    if self.has_prior:
      u = u + self.latent_prior(recent)
    z = torch.tanh(u)
    return self.decoder(torch.cat([z, recent], dim=-1))


def script_actor(actor: CommandActor) -> torch.jit.ScriptModule:
  """Return the actor's deterministic path as TorchScript on CPU."""
  return torch.jit.script(ExportedCommandActor(actor).eval())


def max_abs_diff(
  actor: CommandActor, scripted, history: torch.Tensor, command: torch.Tensor
) -> float:
  """Return the largest |difference| between the torch actor and its export."""
  from tensordict import TensorDict

  device = next(actor.parameters()).device
  actor.eval()
  with torch.no_grad():
    td = TensorDict(
      {"history": history.to(device), "goal_command": command.to(device)},
      batch_size=[history.shape[0]],
      device=device,
    )
    ref = actor(td).cpu()
    out = scripted(history.cpu(), command.cpu())
  return float((ref - out).abs().max())


def export_yaml(
  joint_names: list[str],
  default_joint_pos: list[float],
  control_dt: float,
  history_length: int,
  sampling: CommandSamplingCfg,
  source: dict,
) -> dict:
  """Return export.yaml's content: everything a robot-side controller needs besides the two actors.

  ``scripts/deploy_reference.py`` is a controller built from it alone.
  """
  acts = [actuator(n) for n in joint_names]
  agents = {}
  for a in AGENTS:
    sl = JOINT_SLICES[a]
    agents[a] = {
      "policy": f"{a}.pt",
      "joint_names": joint_names[sl],
      "joint_indices": list(range(sl.start, sl.stop)),
      "num_actions": ACTION_DIMS[a],
    }
  agents["legs"]["command"] = {
    "terms": ["lin_vel_x", "lin_vel_y", "ang_vel_z"],
    "units": "m/s, m/s, rad/s",
    "frame": "pelvis (root link) frame: x forward, y left, z up; the pelvis's own twist",
    "trained_ranges": {
      "lin_vel_x": list(sampling.lin_vel_x),
      "lin_vel_y": list(sampling.lin_vel_y),
      "ang_vel_z": list(sampling.ang_vel_z),
    },
    "stand_command": [0.0, 0.0, 0.0],
  }
  agents["arms"]["command"] = {
    "terms": ["left_ee_pos", "left_ee_rot6d", "right_ee_pos", "right_ee_rot6d"],
    "dim": 2 * EE_DIM,
    "layout": "[left x, y, z (m), left rot6d (6), right x, y, z (m), right rot6d (6)]",
    "frame": "pelvis (root link) frame",
    "end_effector": {
      "body": [TRACKED_BODIES[w] for w in WRISTS],
      "offset_m": list(GRASP_OFFSET),
      "site": ["left_grasp_frame", "right_grasp_frame"],
      "chain": "pelvis -> torso_joint -> torso_link -> <side>_shoulder_pitch/roll/yaw -> <side>_elbow -> "
      "<side>_wrist_roll/pitch/yaw -> <side>_wrist_yaw_link -> offset_m (in the wrist_yaw_link frame)",
      "orientation": "the <side>_wrist_yaw_link frame's rotation relative to the pelvis",
      "model": "h12_train/src/h12_train/robot/xmls/h1_2_magpie.xml (deploy_reference.tool_frames_in_pelvis)",
    },
    "rot6d": "first two columns of the rotation matrix R (pelvis from tool), row-major [R00, R01, R10, R11, R20, R21]",
    "trained_distribution": "tool-frame poses of frames of the training clips",
  }
  return {
    "control_dt": control_dt,
    "joint_names": joint_names,
    "default_joint_pos": [round(q, 6) for q in default_joint_pos],
    "start_state": {
      "pose": "default_joint_pos (knees bent, feet flat), standing on flat ground, at rest",
      "root_height_m": float(KNEES_BENT_KEYFRAME.pos[2]),
      "note": "training episodes start from clip frames; the policies were not trained from other poses",
    },
    "kp": [a.kp for a in acts],
    "kd": [a.kd for a in acts],
    "effort_limits": [a.effort for a in acts],
    "pd_law": "tau = kp * (target - q) + kd * (0 - dq): velocity target 0, feed-forward torque 0",
    "action_scale": [round(H12_ACTION_SCALE[n], 6) for n in joint_names],
    "action_scale_rule": "min(0.25, 0.25 * effort / kp) rad per unit action, per joint",
    "action_rule": "target = clip(default_joint_pos + action_scale * action, target_limits); "
    "action is legs.pt's then arms.pt's output, joint_names order, unclamped",
    "target_limits": {
      j: [round(lo, 6), round(hi, 6)] for j, (lo, hi) in GOLEM_TARGET_LIMITS.items()
    },
    "estop_limits": {
      "source": "golem_safety relax_safety_split limits.estop on robots/h12.yaml: it latches on a measured q "
      "outside [q_low, q_high], |dq| above dq or |tau_est| above tau",
      **{
        j: {
          "q": [round(e.q_low, 6), round(e.q_high, 6)],
          "dq": round(e.dq, 6),
          "tau": round(e.tau, 6),
        }
        for j, e in ESTOP_LIMITS.items()
      },
    },
    "history_length": history_length,
    "proprio_terms": [
      {
        "name": "projected_gravity",
        "dim": 3,
        "note": "R^T (0, 0, -1), R the torso IMU's orientation (world from IMU) from its quaternion; "
        "upright = (0, 0, -1)",
      },
      {"name": "base_ang_vel", "dim": 3, "note": "torso IMU gyro, rad/s, IMU frame"},
      {
        "name": "joint_pos",
        "dim": 27,
        "note": "q - default_joint_pos, rad, joint_names order (the encoders)",
      },
      {"name": "joint_vel", "dim": 27, "note": "dq, rad/s"},
      {
        "name": "actions",
        "dim": 27,
        "note": "both agents' raw actions of the previous step, legs then arms",
      },
    ],
    "history_layout": "history has shape (B, history_length, 87); history[:, k] is one proprio frame, oldest "
    "first: index history_length - 1 is the newest (this step's readings), index 0 the oldest",
    "history_startup": "at start (and after any reset), history is history_length copies of the first frame, "
    "whose actions term is 0; each later step drops index 0 and appends the new frame",
    "imu": {
      "site": "imu_in_torso",
      "frame": "torso_link's orientation, at (-0.04452, -0.01891, 0.27756) m in torso_link (CL_Assets URDF "
      "imu_link): where the real rt/lowstate IMU is",
      "mounting_trim": "none applied in training: the sim's IMU is exactly aligned with torso_link. GOLEM's "
      "golem_lowerbody_rl config/h12/real.yaml rotates the real IMU by imu_trim_deg [roll, pitch, yaw] before "
      "its leg policies read it; a controller should apply its calibrated mounting trim the same way",
    },
    "legs": agents["legs"],
    "arms": agents["arms"],
    "source": {**source, "exported": dt.datetime.now().isoformat(timespec="seconds")},
  }
