"""The sim env cfgs of both stages, on the H1-2 SuperMimic GenCoord task.

Stage 1 is ``tasks.h12_gencoord_env_cfg`` as is. Stage 2 ends episodes on the absolute
pelvis height and tilt instead of on the distance to the reference, since no clip
drives the robot; episodes still start from clip states and end at a clip's end. Its
sim computes no reward: the tracking rewards would score a clip the robot does not
follow, and the stage-2 rewards are the world model's (``rewards.command_rewards``).
"""

from __future__ import annotations

import math

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg

from h12_train.marl.config import CommandSamplingCfg
from h12_train.tasks import h12_gencoord_env_cfg


def pelvis_below(env: ManagerBasedRlEnv, height: float) -> torch.Tensor:
  """Return whether the pelvis is below ``height`` (m) above the env origin."""
  robot = env.scene["robot"]
  return robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] < height


def pelvis_tilted(env: ManagerBasedRlEnv, angle: float) -> torch.Tensor:
  """Return whether the pelvis is tilted past ``angle`` (rad) from upright."""
  return env.scene["robot"].data.projected_gravity_b[:, 2] > -math.cos(angle)


def imitation_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Return the stage-1 sim env cfg."""
  return h12_gencoord_env_cfg(play=play)


def command_env_cfg(
  sampling: CommandSamplingCfg, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """Return the stage-2 sim env cfg: absolute fall terminations, no reference ones, no rewards."""
  cfg = h12_gencoord_env_cfg(play=play)
  cfg.rewards = {}
  cfg.terminations.pop("anchor_pos")
  cfg.terminations.pop("anchor_ori")
  cfg.terminations["fall_height"] = TerminationTermCfg(
    func=pelvis_below, params={"height": sampling.fall_height}
  )
  cfg.terminations["fall_tilt"] = TerminationTermCfg(
    func=pelvis_tilted, params={"angle": sampling.fall_tilt}
  )
  return cfg
