"""The two-agent world-model envs of both stages, on SuperMimic's ``WorldModelEnv``.

Both agents observe the same synthesised proprio history (torso IMU, all joints, the
whole last action) and each its own goal; ``step`` returns rewards ``(B, 3)``: legs,
arms, team, each agent's with its estop penalties (``rewards.estop_penalties``) on the
predicted velocity and the PD torque demand of the clamped target. Observations are
``{"legs": {history, goal_*}, "arms": {...}, "critic": x}``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.utils.gencoord_helpers import decompose_rep_state
from tensordict import TensorDict

from h12_train.marl import goals
from h12_train.marl.config import (
  CommandRewardCfg,
  CommandSamplingCfg,
  ImitationRewardCfg,
)
from h12_train.marl.rewards import (
  JointLimits,
  command_rewards,
  estop_penalties,
  estop_position_depth,
  estop_ratios,
  imitation_rewards,
)


class _TwoAgentWorldModelEnv(WorldModelEnv):
  """Shared state of both stages' world-model envs."""

  def __init__(
    self,
    dynamics,
    representation,
    env: Any,
    batch_size: int,
    replay_buffer,
    tables: goals.ClipTables,
    history_length: int,
    termination_softness: float,
    max_step_reward: torch.Tensor,
    joint_limits: JointLimits,
    device: str = "cpu",
  ) -> None:
    """Hold the world model, the replay buffer, the clip tables and the joints' limits.

    ``WorldModelEnv.__init__`` is not called: it reads the motion-relative termination
    thresholds, which stage 2 does not have; this sets the same fields it does.
    """
    if termination_softness <= 0.0:
      raise ValueError(
        f"termination_softness must be positive, got {termination_softness}"
      )
    self.device = device
    self.dynamics = dynamics
    self.representation = representation
    self.num_envs = batch_size
    self.replay_buffer = replay_buffer
    self.history_length = history_length
    self._num_actions = env.num_actions
    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    self._anchor_index = motion_cmd.motion_anchor_body_index
    self._termination_softness = termination_softness
    self.tables = tables
    self.max_step_reward = max_step_reward.to(device)  # (2,): legs, arms (own + team)
    self.dt = env.unwrapped.step_dt
    self.joint_limits = joint_limits

  def _estop(self, cfg, rep_state, next_joint, action) -> torch.Tensor:
    """Return each agent's estop penalties (B, 2) for one predicted step.

    The target is the clamped one less the encoder bias, as the sim's actuator applies it.
    """
    q, dq = self.representation.joint_state(rep_state).chunk(2, dim=-1)
    target = self.dynamics.proc(action) - self.representation.encoder_bias(self.sim_ctx)
    q_next, dq_next = next_joint.chunk(2, dim=-1)
    vel, tau = estop_ratios(self.joint_limits, q, dq, dq_next, target)
    depth = estop_position_depth(self.joint_limits, q_next, cfg.position_margin)
    return estop_penalties(cfg, vel, tau, depth)

  def _agent_td(
    self, goal_key: str, goal: torch.Tensor, history: torch.Tensor, **extra
  ) -> TensorDict:
    """Return one agent's actor input."""
    return TensorDict(
      {"history": history, goal_key: goal, **extra},
      batch_size=[self.num_envs],
      device=self.device,
    )


class ImitationWorldModelEnv(_TwoAgentWorldModelEnv):
  """Stage 1: both agents track the clip; the termination is the tracking task's."""

  def __init__(self, *args, rewards: ImitationRewardCfg, env: Any, **kwargs) -> None:
    """Read the tracking task's pelvis height and tilt thresholds."""
    super().__init__(*args, env=env, **kwargs)
    self.reward_cfg = rewards
    terms = env.cfg.terminations
    self._anchor_pos_threshold = terms["anchor_pos"].params["threshold"]
    self._anchor_ori_threshold = terms["anchor_ori"].params["threshold"]

  def _wm_step(self, rep_state, aux_state, action, last_action, sim_ctx):
    """Predict the next state, its termination probability and the three rewards."""
    next_aux, next_rep = self.dynamics(rep_state, action, aux_state, sim_ctx)
    next_joint = self.representation.joint_state(next_rep)
    ref_pos, ref_quat, ref_lin, ref_ang = self._ref_body_state
    term_prob = self._compute_term_prob(next_aux, ref_pos, ref_quat)
    pos, rot, lin, ang = self.representation.world_frame_bodies(next_aux, next_rep)
    reward = imitation_rewards(
      self.reward_cfg,
      next_aux,
      pos,
      rot,
      lin,
      ang,
      next_joint,
      action,
      last_action,
      ref_pos,
      ref_quat,
      ref_lin,
      ref_ang,
      self.representation._soft_joint_pos_limits,
      self.dt,
      estop=self._estop(self.reward_cfg.estop, rep_state, next_joint, action),
    )
    return next_aux, next_rep, next_joint, term_prob, reward

  def _build_task_goals(self) -> None:
    """Build both agents' goals and the critic's reference tool-frame window."""
    self._legs_goal = goals.legs_goal(self.motion, self.motion_times, self.aux_state)
    self._arms_goal = goals.arms_goal(self.tables, self.motion_times)
    self._ee_window = goals.ee_window(self.tables, self.motion_times)

  def _critic_obs(self) -> torch.Tensor:
    """Return the full WM state, SuperMimic's whole-body goal, the tool-frame window, the sim context."""
    return torch.cat(
      [self.rep_state, self._wm_goal_obs, self._ee_window, self.sim_ctx], dim=-1
    )

  def get_observations(self) -> TensorDict:
    """Return both agents' inputs and the critic's."""
    history = self._sensor_history()
    return TensorDict(
      {
        "legs": self._agent_td("goal_motion", self._legs_goal, history),
        "arms": self._agent_td("goal_motion", self._arms_goal, history),
        "critic": self._critic_obs(),
      },
      batch_size=[self.num_envs],
      device=self.device,
    )


class CommandWorldModelEnv(_TwoAgentWorldModelEnv):
  """Stage 2: commands follow ``goals.CommandProcess``, as in the sim; the clip drives nothing.

  The motion frame still advances from each start state so the clip segments' commands
  and the stage-1 goals (the prior's input) can be read. The prior goals are built as
  stage 1 sees them on the clip: the legs' relative to the reference root pose at the
  motion frame (``goals.reference_aux_state``), not the drifting predicted one; the arms'
  stage-1 goal is in the reference pelvis frame already. The termination is on the
  absolute pelvis height and tilt.

  With ``sampling.distill_share`` a rollout that starts within ``distill_radius`` of the
  reference is a distillation rollout (``self.distill`` 1.0): its commands stay the
  clip's and its rewards and termination are stage 1's (``imitation``), so the command
  encoders are also trained to reproduce the clip from its commands.
  """

  def __init__(
    self,
    *args,
    rewards: CommandRewardCfg,
    sampling: CommandSamplingCfg,
    env: Any,
    imitation: ImitationRewardCfg | None = None,
    **kwargs,
  ) -> None:
    """Hold the reward settings and the command law of the batch."""
    super().__init__(*args, env=env, **kwargs)
    self.reward_cfg = rewards
    self.sampling = sampling
    self.imitation_cfg = imitation or ImitationRewardCfg()
    self._distill = sampling.distill_share > 0.0
    self.distill = torch.zeros(self.num_envs, device=self.device)
    if self._distill:
      terms = env.cfg.terminations
      self._anchor_pos_threshold = terms["anchor_pos"].params["threshold"]
      self._anchor_ori_threshold = terms["anchor_ori"].params["threshold"]
    self.commands = goals.CommandProcess(
      self.tables, sampling, self.num_envs, self.dt, self.device
    )

  def _wm_step(self, rep_state, aux_state, action, last_action, sim_ctx):
    """Predict the next state, its termination probability and the three rewards."""
    next_aux, next_rep = self.dynamics(rep_state, action, aux_state, sim_ctx)
    next_joint = self.representation.joint_state(next_rep)
    _, g_b, v_b, w_b, qj, _ = decompose_rep_state(next_rep)
    term_prob = fall_probability(
      next_aux[..., 2], g_b, self.sampling, self._termination_softness
    )
    pos, rot, lin, ang = self.representation.world_frame_bodies(next_aux, next_rep)
    estop = self._estop(self.reward_cfg.estop, rep_state, next_joint, action)
    reward = command_rewards(
      self.reward_cfg,
      v_b,
      w_b,
      pos,
      rot,
      qj,
      action,
      last_action,
      self.commands.vel,
      self.commands.ee,
      self.representation._soft_joint_pos_limits,
      self.dt,
      estop=estop,
      lin_vel=lin,
      ang_vel=ang,
    )
    if self._distill:
      ref_pos, ref_quat, ref_lin, ref_ang = self._ref_body_state
      tracking = imitation_rewards(
        self.imitation_cfg,
        next_aux,
        pos,
        rot,
        lin,
        ang,
        next_joint,
        action,
        last_action,
        ref_pos,
        ref_quat,
        ref_lin,
        ref_ang,
        self.representation._soft_joint_pos_limits,
        self.dt,
        estop=estop,
      )
      d = self.distill
      reward = d[:, None] * tracking + (1 - d[:, None]) * reward
      term_prob = (
        d * self._compute_term_prob(next_aux, ref_pos, ref_quat) + (1 - d) * term_prob
      )
    return next_aux, next_rep, next_joint, term_prob, reward

  def _on_reset(self, batch: TensorDict) -> None:
    """Start a command segment on every row (a rollout start is a segment start).

    The rows that start within ``distill_radius`` of the reference become distillation
    rows for the rollout.
    """
    if self._distill:
      ref_pos = self.motion.body_state(batch["motion_time"])[0][:, self._anchor_index]
      near = torch.norm(self.aux_state[..., :3] - ref_pos, dim=-1)
      self.distill = (near < self.sampling.distill_radius).float()
      self.commands.always_clip = self.distill
    self.commands.start_all()
    super()._on_reset(batch)

  def _compute_commands(self) -> None:
    """End segments at the law's rate, then advance the clip frame and refresh the goals."""
    self.commands.tick()
    super()._compute_commands()

  def _build_task_goals(self) -> None:
    """Refresh the clip segments' commands and build the prior goals on the clip."""
    self.commands.refresh(self.motion_times)
    ref_aux = goals.reference_aux_state(self.motion, self.motion_times)
    self._legs_prior = goals.legs_goal(self.motion, self.motion_times, ref_aux)
    self._arms_prior = goals.arms_goal(self.tables, self.motion_times)

  @property
  def prior_mask(self) -> torch.Tensor:
    """Return 1.0 on the rows of a clip segment, where the prior applies."""
    return self.commands.clip

  def _critic_obs(self) -> torch.Tensor:
    """Return the full WM state, both commands and the sim context (and, with distillation, its flag)."""
    parts = [self.rep_state, self.commands.vel, self.commands.ee, self.sim_ctx]
    if self._distill:
      parts.append(self.distill[:, None])
    return torch.cat(parts, dim=-1)

  def get_observations(self) -> TensorDict:
    """Return both agents' inputs (command, and the prior's goal and mask) and the critic's."""
    history = self._sensor_history()
    mask = self.prior_mask
    return TensorDict(
      {
        "legs": self._agent_td(
          "goal_command",
          self.commands.vel,
          history,
          goal_motion=self._legs_prior,
          prior_mask=mask,
        ),
        "arms": self._agent_td(
          "goal_command",
          self.commands.ee,
          history,
          goal_motion=self._arms_prior,
          prior_mask=mask,
        ),
        "critic": self._critic_obs(),
      },
      batch_size=[self.num_envs],
      device=self.device,
    )


def fall_probability(
  height: torch.Tensor, g_b: torch.Tensor, cfg: CommandSamplingCfg, softness: float
) -> torch.Tensor:
  """Return the soft probability that the pelvis is below ``fall_height`` or tilted past ``fall_tilt``.

  ``height`` is the pelvis height (m), ``g_b`` the unit gravity in the pelvis frame. Each
  error is normalised to 1 at its threshold (height from a nominal 1.0 m stance), and the
  sigmoid of the larger one's excess, scaled by ``softness``, is the probability.
  """
  height_error = (1.0 - height) / (1.0 - cfg.fall_height)
  tilt_error = (1.0 + g_b[..., 2]) / (1.0 - math.cos(cfg.fall_tilt))
  return torch.sigmoid((torch.maximum(height_error, tilt_error) - 1.0) / softness)
