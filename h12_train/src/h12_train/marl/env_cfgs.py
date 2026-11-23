"""The sim env cfgs of both stages, on the H1-2 SuperMimic GenCoord task.

Stage 1 is ``tasks.h12_gencoord_env_cfg`` as is. Stage 2 ends episodes on the absolute
pelvis height and tilt instead of on the distance to the reference, since no clip
drives the robot; episodes still start from clip states and end at a clip's end. Its
sim computes no reward: the tracking rewards would score a clip the robot does not
follow, and the stage-2 rewards are the world model's (``rewards.command_rewards``).
With ``CommandSamplingCfg.distill_share`` the first envs of the sim are distillation
envs: they keep stage 1's reference terminations and also end when the pelvis is
``distill_reset_radius`` from the reference's. Stage 2 can also delay the position targets and randomise the actuator gains and the
bodies' inertia (``config.RandomisationCfg``, ``apply_randomisation``).
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.tasks.tracking.mdp.terminations import bad_anchor_pos

from h12_train.marl.config import CommandSamplingCfg, RandomisationCfg
from h12_train.tasks import h12_gencoord_env_cfg


def pelvis_below(env: ManagerBasedRlEnv, height: float) -> torch.Tensor:
  """Return whether the pelvis is below ``height`` (m) above the env origin."""
  robot = env.scene["robot"]
  return robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] < height


def pelvis_tilted(env: ManagerBasedRlEnv, angle: float) -> torch.Tensor:
  """Return whether the pelvis is tilted past ``angle`` (rad) from upright."""
  return env.scene["robot"].data.projected_gravity_b[:, 2] > -math.cos(angle)


def distill_envs(env: ManagerBasedRlEnv, share: float) -> torch.Tensor:
  """Return the mask (num_envs,) of the distillation envs: the first ``share`` of them."""
  return torch.arange(env.num_envs, device=env.device) < round(share * env.num_envs)


def on_distill_envs(
  env: ManagerBasedRlEnv, func, share: float, **params
) -> torch.Tensor:
  """Return termination ``func``'s result on the distillation envs, False on the others."""
  return func(env, **params) & distill_envs(env, share)


def imitation_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Return the stage-1 sim env cfg."""
  return h12_gencoord_env_cfg(play=play)


def apply_randomisation(
  cfg: ManagerBasedRlEnvCfg, rand: RandomisationCfg
) -> ManagerBasedRlEnvCfg:
  """Add ``rand``'s target delay and startup randomisation to ``cfg`` in place.

  The robot's actuator cfgs are replaced by copies (the module-level ones are shared).
  """
  lo, hi = rand.action_delay_steps
  if hi > 0:
    robot = cfg.scene.entities["robot"]
    period = max(1, round(rand.action_delay_hold_s / cfg.sim.mujoco.timestep))
    robot.articulation = replace(
      robot.articulation,
      actuators=tuple(
        replace(a, delay_min_lag=lo, delay_max_lag=hi, delay_update_period=period)
        for a in robot.articulation.actuators
      ),
    )
  if rand.kp_scale != (1.0, 1.0) or rand.kd_scale != (1.0, 1.0):
    cfg.events["actuator_gains"] = EventTermCfg(
      mode="startup",
      func=dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": rand.kp_scale,
        "kd_range": rand.kd_scale,
        "operation": "scale",
      },
    )
  if rand.mass_scale != (1.0, 1.0):
    # pseudo_inertia scales mass and inertia by exp(2 alpha).
    cfg.events["body_inertia"] = EventTermCfg(
      mode="startup",
      func=dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "alpha_range": tuple(0.5 * math.log(v) for v in rand.mass_scale),
      },
    )
  return cfg


def command_env_cfg(
  sampling: CommandSamplingCfg,
  play: bool = False,
  randomisation: RandomisationCfg | None = None,
) -> ManagerBasedRlEnvCfg:
  """Return the stage-2 sim env cfg: absolute fall terminations, no reference ones, no rewards."""
  cfg = h12_gencoord_env_cfg(play=play)
  if randomisation is not None:
    apply_randomisation(cfg, randomisation)
  cfg.rewards = {}
  share = sampling.distill_share
  for name in ("anchor_pos", "anchor_ori"):
    term = cfg.terminations.pop(name)
    if share > 0.0:
      # The original term stays readable (the world-model env reads its threshold).
      cfg.terminations[name] = TerminationTermCfg(
        func=on_distill_envs,
        params={"func": term.func, "share": share, **term.params},
      )
  if share > 0.0:
    cfg.terminations["off_clip"] = TerminationTermCfg(
      func=on_distill_envs,
      params={
        "func": bad_anchor_pos,
        "share": share,
        "command_name": "motion",
        "threshold": sampling.distill_reset_radius,
      },
    )
  cfg.terminations["fall_height"] = TerminationTermCfg(
    func=pelvis_below, params={"height": sampling.fall_height}
  )
  cfg.terminations["fall_tilt"] = TerminationTermCfg(
    func=pelvis_tilted, params={"angle": sampling.fall_tilt}
  )
  return cfg
