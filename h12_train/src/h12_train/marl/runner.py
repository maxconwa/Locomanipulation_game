"""The two-agent SuperMimic runner: sim collection, world model, BPTT actors, both stages.

Built on ``supermimic.runners.supermimic_runner.BaseRunner`` (replay buffer, world-model
learner, logger, history ring, transition storage) with the H1-2 torso-IMU world model
(``representation.build_world_model``). Each iteration steps every sim env once with
both actors on a shared proprio history and their own goals, stores the transition and,
at ``replay_ratio``, fits the world model on replayed windows and runs one
``TwoAgentLearner`` update, as ``SuperMimicRunner.run`` does.

``ImitationRunner`` (stage 1) tracks the clips. ``CommandRunner`` (stage 2) loads a
stage-1 run, freezes its decoders and trains command encoders under the command law
(``goals.CommandProcess``), collecting sim data with them.

Runs are resumable (``load_checkpoint``): the checkpoint holds the world model and sim
context, actors and critics with their normalisers, every optimiser's state, the stage-1
reset sampler's statistics, the iteration and the elapsed wall time. The replay buffer
is not saved: a resumed run collects ``resume_warmup`` iterations before it updates again.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import wandb
from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearner
from supermimic.models import build_mlp
from supermimic.replay_buffer import ReplayBuffer
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.runners.supermimic_runner import BaseRunner, BaseRunnerCfg, Ratio
from supermimic.utils.gencoord_helpers import decompose_rep_state
from tensordict import TensorDict

from h12_train.marl import goals
from h12_train.marl.actors import (
  CommandActor,
  build_imitation_actor,
  build_latent_prior,
)
from h12_train.marl.config import (
  ACTION_DIMS,
  AGENTS,
  JOINT_SLICES,
  CommandRewardCfg,
  CommandSamplingCfg,
  ImitationRewardCfg,
)
from h12_train.marl.learner import TwoAgentLearner
from h12_train.marl.representation import build_world_model
from h12_train.marl.rewards import (
  JointLimits,
  command_errors,
  estop_ratios,
  max_step_rewards,
)
from h12_train.marl.runs import (
  ProgressCsv,
  atomic_save,
  atomic_write_text,
  config_from_dict,
  default_runs_dir,
  from_repo_path,
  keep_last,
  read_checkpoint_info,
)
from h12_train.marl.wm_env import CommandWorldModelEnv, ImitationWorldModelEnv

# Shares of golem_safety's estop limits whose crossing the sim logs (``Safety/*``).
ESTOP_LOG_LEVELS = (0.9, 1.0)
# rad: the sim also logs how often a joint is this close to its estop position limit.
ESTOP_POSITION_BAND = 0.05
# |qfrc_actuator| at or above this share of the effort limit counts as saturated.
SATURATED = 0.999


@dataclass
class TwoAgentRunnerCfg(BaseRunnerCfg):
  """Runner settings; the defaults not set here are ``BaseRunnerCfg``'s (SuperMimic's)."""

  actor_obs: str = "proprio"
  max_iterations: int = 1_000_000  # SuperMimicRunnerCfg's
  replay_ratio: int = 16
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  command_hidden_dims: tuple[int, ...] = (512, 256)
  command_proprio: bool = False
  """Stage 2: the command encoders also read the proprio history (``actors.CommandActor``)."""
  decoder_history_length: int = 0
  """Stage 2: the stage-1 actors' history length when the command encoders read a
  longer one (``history_length`` is then the command encoders' and the buffers');
  0: the same as ``history_length``."""
  command_prior: str = ""
  """Stage 2: a latent prior file of ``scripts/fit_prior.py`` (``{agent: state dict}``);
  the command encoders then output residuals on it. Empty: no prior."""
  command_prior_hidden_dims: tuple[int, ...] = (512, 256)
  policy: ActorCriticPolicyLearnerCfg = field(
    default_factory=ActorCriticPolicyLearnerCfg
  )
  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  """Reset-frame distribution. 'uniform' and stage 1's default 'return' start from a
  frame drawn per frame (or per 0.2 s bin) of the concatenated motion, as mjlab and
  SuperMimic do, so a clip is drawn in proportion to its length; 'start' always starts
  at frame 0."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)
  runs_dir: str = field(default_factory=default_runs_dir)
  max_seconds: float = 0.0
  """Stop once the run's wall time (s, summed over resumed segments) passes this,
  saving a checkpoint; 0: run max_iterations."""
  seed: int | None = None
  """Seed of torch, numpy, random and the sim (mjlab's ``seed_rng``); the scripts draw
  one when unset and record it here. A resumed segment seeds with seed + its first
  iteration."""
  checkpoint_interval_s: float = 1800.0
  """Wall time (s) between checkpoints, besides every ``save_interval`` iterations."""
  keep_checkpoints: int = 3
  """Periodic checkpoints kept in ``checkpoints/``; ``checkpoint.pt`` is the newest."""
  resume_warmup: int = 50
  """Iterations a resumed run collects into its empty replay buffer before updating."""


class TwoAgentRunner(BaseRunner[TwoAgentRunnerCfg]):
  """Sim collection and the training loop shared by both stages."""

  stage: str
  wm_env: ImitationWorldModelEnv | CommandWorldModelEnv
  learner: TwoAgentLearner
  actors: dict[str, nn.Module]
  critics: dict[str, nn.Module]

  def _init_common(self) -> None:
    """Do ``BaseRunner._init_common``'s set-up with the torso-IMU world model."""
    wm = build_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions
    self.action_manager = self.env.unwrapped.action_manager
    self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    self.motion = self.motion_cmd.motion
    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics, self._representation, self.cfg.wm, device=self.device
    )
    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None
    self.joint_limits = JointLimits.for_joints(
      self.env.unwrapped.scene["robot"].joint_names, self.device
    )
    self._safety: dict[str, torch.Tensor] = {}
    self._safety_steps = torch.zeros((), device=self.device)
    self.start_iteration = 0
    self._wall_offset = 0.0

  def _sampling(self) -> CommandSamplingCfg:
    """Return the command law's settings (ranges clamp the clip velocity table)."""
    return CommandSamplingCfg()

  def _make_tables(self) -> None:
    """Tabulate the clips' tool-frame poses and velocity commands."""
    sampling, exclude = self._sampling(), None
    if sampling.ee_collision_mask is not None:
      files = self.env.unwrapped.cfg.commands["motion"].motion_file
      exclude = goals.collision_mask(
        str(from_repo_path(sampling.ee_collision_mask)),
        [files] if isinstance(files, str) else list(files),
      )
    self.tables = goals.ClipTables(self.motion, sampling, exclude)
    if exclude is not None:
      print(
        f"[INFO] tool-frame commands: {self.tables.ee_frames.numel()} source frames, "
        f"{100 * self.tables.ee_excluded_share:.2f}% dropped as self-colliding"
      )
    self.obs_dim = self._representation.proprio_obs_dim(self._num_actions)

  def _build_critics(self, critic_dim: int) -> None:
    """Build one critic per agent on the privileged input."""
    self.critics = {
      a: build_mlp(critic_dim, self.cfg.critic_hidden_dims, output_dim=1).to(
        self.device
      )
      for a in AGENTS
    }

  def _finish_policy(self, wm_env) -> None:
    """Compile the WM env's step and reset (as SuperMimic does) and build the learner."""
    if torch.cuda.is_available():
      wm_env.step = torch.compile(wm_env.step)
      wm_env.reset = torch.compile(wm_env.reset)
    self.wm_env = wm_env
    self.learner = TwoAgentLearner(
      self.actors, self.critics, wm_env, self.cfg.policy, device=self.device
    )
    self._sampler: ReturnSampler | None = None
    if self.cfg.sampling_mode == "return":
      self._sampler = ReturnSampler(
        cfg=self.cfg.return_sampler,
        bin_count=self.motion_cmd.bin_count,
        frame_count=self.motion.time_step_total,
        num_envs=self.env.num_envs,
        max_step_reward=self.env.unwrapped.step_dt
        * sum(t.weight for t in self.env.cfg.rewards.values() if t.weight > 0.0),
        device=self.device,
      )

  def _goals(
    self, motion_times: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, dict[str, torch.Tensor]]:
    """Return each agent's goal keys for the sim envs."""
    raise NotImplementedError

  def act(
    self, history: torch.Tensor, agent_goals: dict[str, dict[str, torch.Tensor]]
  ) -> tuple[torch.Tensor, TensorDict]:
    """Return both agents' concatenated action and their inputs."""
    n = history.shape[0]
    tds = {
      a: TensorDict(
        {"history": history, **agent_goals[a]}, batch_size=[n], device=self.device
      )
      for a in AGENTS
    }
    actions = torch.cat([self.actors[a](tds[a]) for a in AGENTS], dim=-1)
    return actions, TensorDict(tds, batch_size=[n], device=self.device)

  def step(self) -> int:
    """Step every sim env once with both actors and store the transition."""
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)
      motion_times = self.motion_cmd.time_steps.to(self.device).clone()
      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      sensor = self._representation.compute_actor_sensor(
        rep_state, sim_ctx, aux_state=aux_state, sim_actor_obs=sim_actor_obs, noisy=True
      )
      actions, actor_td = self.act(
        self._collection_history(sensor), self._goals(motion_times, aux_state)
      )
      extra = {"sim_ctx": sim_ctx}
      if self._stores_actor_obs:
        extra["actor_obs"] = sim_actor_obs
      next_obs, rewards, dones, extras = self._step_and_store(
        actions, curr_states, actor_td=actor_td, extra_fields=extra
      )
      self._advance_sim_history(next_obs["actor"].to(self.device), dones)
      terminated = self.env.unwrapped.termination_manager.terminated
      next_states = next_obs["full_state"].to(self.device)
      self._record_safety(curr_states, next_states, dones)
      self.logger.process_env_step(rewards, terminated, self._log_extras(extras))
      self._after_step(next_states, dones, motion_times, rewards, terminated)
    self._flush_normalization()
    return self.env.num_envs

  def _log_extras(self, extras: dict) -> dict:
    """Return the env's episode extras to log; stage 2 drops the clip's tracking metrics."""
    return extras

  def _record_safety(
    self, curr_states: torch.Tensor, next_states: torch.Tensor, dones: torch.Tensor
  ) -> None:
    """Accumulate, per joint group, how often the step crossed golem_safety's estop limits.

    Velocity: the post-step ``|dq|``; torque: the PD demand of the clipped target on the
    pre-step state (the first substep's, as the world model's penalty); force: the
    actuator's joint-space force at the step's last substep at its effort limit. Rows
    that reset in the step are not counted.
    """
    n = self._num_actions
    q, dq = curr_states[:, 7 : 7 + n], curr_states[:, 13 + n :]
    q_next, dq_next = next_states[:, 7 : 7 + n], next_states[:, 13 + n :]
    robot = self.env.unwrapped.scene["robot"]
    # The actuator's target: the clipped processed action less the encoder bias.
    target = (
      self.action_manager.get_term("joint_pos")._processed_actions
      - robot.data.encoder_bias
    )
    vel, tau = estop_ratios(self.joint_limits, q, dq, dq_next, target)
    force = robot.data.qfrc_actuator.abs() / self.joint_limits.effort
    # Room (rad) to the nearer estop position limit; negative past it.
    room = torch.minimum(
      q_next - self.joint_limits.q_low, self.joint_limits.q_high - q_next
    )
    alive = (~dones.bool()).float()
    for a in AGENTS:
      sl = JOINT_SLICES[a]
      counts = {f"{a}_force_saturated": force[:, sl].max(-1).values >= SATURATED}
      least = room[:, sl].min(-1).values
      counts[f"{a}_q_over_estop"] = least < 0.0
      counts[f"{a}_q_within_{ESTOP_POSITION_BAND}"] = least < ESTOP_POSITION_BAND
      for level in ESTOP_LOG_LEVELS:
        counts[f"{a}_dq_over_{level}"] = vel[:, sl].max(-1).values > level
        counts[f"{a}_tau_demand_over_{level}"] = tau[:, sl].max(-1).values > level
      for k, v in counts.items():
        self._safety[k] = self._safety.get(k, 0.0) + (v.float() * alive).sum()
    self._safety_steps = self._safety_steps + alive.sum()

  def _after_step(self, next_states, dones, motion_times, rewards, terminated) -> None:
    """Update the reset sampler from the step (stage 1); stage 2 runs its command law."""
    if self._sampler is None:
      return
    manager = self.env.unwrapped.termination_manager
    truncated = manager.time_outs.to(self.device, torch.bool)
    clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
    weights = self._sampler.record(
      motion_times,
      rewards,
      terminated.to(self.device, torch.bool) & ~truncated,
      clip_end,
      truncated & ~clip_end,
    )
    if weights is not None:
      self.motion_cmd.set_sampling_distribution(weights)

  def _on_sim_reset(self) -> None:
    """Prepare stage-specific sim state after the env's first reset."""

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    """Update each actor's normalisers from the collected inputs."""
    for a in AGENTS:
      self.actors[a].train()
      for td in actor_inputs:
        self.actors[a].update_normalization(td[a])

  def _sim_metrics(self) -> dict[str, float]:
    """Return the sim's metrics since the last log (estop crossings; stage 2's command errors), and reset them."""
    steps = float(self._safety_steps)
    out = {f"Safety/{k}": float(v) / max(steps, 1.0) for k, v in self._safety.items()}
    self._safety.clear()
    self._safety_steps = torch.zeros((), device=self.device)
    return out

  # Checkpoints and resume.

  def _optimizers(self) -> dict[str, list[torch.optim.Optimizer]]:
    """Return every optimiser of the run by name."""
    out = {"world_model": self.world_model_learner.optimizers}
    for a in AGENTS:
      out[f"actor_{a}"] = self.learner.actor_optimizers[a]
      out[f"critic_{a}"] = self.learner.critic_optimizers[a]
    return out

  def training_state(self, iteration: int, wall_s: float) -> dict:
    """Return everything a resumed run needs except the replay buffer."""
    state = {
      "iteration": iteration,
      "wall_s": wall_s,
      "world_model": self._wm.bundle(),
      "actors": {a: m.state_dict() for a, m in self.actors.items()},
      "critics": {a: m.state_dict() for a, m in self.critics.items()},
      "optimizers": {
        k: [o.state_dict() for o in opts] for k, opts in self._optimizers().items()
      },
    }
    if self._sampler is not None:
      state["return_sampler"] = {
        k: getattr(self._sampler, k) for k in ("value", "count", "effort")
      }
    return state

  def load_checkpoint(self, path: Path) -> None:
    """Load a ``training_state`` into this runner, before its first update.

    The optimisers' learning rates stay device tensors (the captured updates read them).
    """
    state = torch.load(path, map_location=self.device, weights_only=False)
    self._load_world_model(state["world_model"])
    for a in AGENTS:
      self.actors[a].load_state_dict(state["actors"][a])
      self.critics[a].load_state_dict(state["critics"][a])
    for name, opts in self._optimizers().items():
      for opt, sd in zip(opts, state["optimizers"][name], strict=True):
        opt.load_state_dict(sd)
        for group in opt.param_groups:
          if torch.is_tensor(group["lr"]):
            group["lr"] = group["lr"].to(self.device)
    if self._sampler is not None and "return_sampler" in state:
      for k, v in state["return_sampler"].items():
        setattr(self._sampler, k, v.to(self.device))
    self.start_iteration = int(state["iteration"]) + 1
    self._wall_offset = float(state["wall_s"])

  def _load_world_model(self, bundle: dict) -> None:
    """Load a world-model bundle; refuse one whose action scale or offset differs from the env's."""
    for key in ("action_scale", "action_offset"):
      saved = bundle["dynamics"][key].to(self.device)
      if not torch.allclose(saved, getattr(self._dynamics, key)):
        raise ValueError(
          f"the saved world model's {key} differs from this env's: the run was trained with "
          "another action space (h12_train/README.md)"
        )
    self._wm.load_bundle(bundle)

  def save(
    self, log_dir: Path, iteration: int, wall_s: float, periodic: bool = False
  ) -> None:
    """Write the deploy files and ``checkpoint.pt`` atomically; ``periodic`` also keeps a numbered copy."""
    atomic_save(self._wm.bundle(), log_dir / "world_model.pt")
    atomic_save(
      {a: m.state_dict() for a, m in self.actors.items()}, log_dir / "actors.pt"
    )
    atomic_save(
      {a: m.state_dict() for a, m in self.critics.items()}, log_dir / "critics.pt"
    )
    state = self.training_state(iteration, wall_s)
    atomic_save(state, log_dir / "checkpoint.pt")
    if periodic:
      (log_dir / "checkpoints").mkdir(exist_ok=True)
      atomic_save(state, log_dir / "checkpoints" / f"it_{iteration:08d}.pt")
      keep_last(log_dir / "checkpoints", "it_*.pt", self.cfg.keep_checkpoints)
    atomic_write_text(
      log_dir / "checkpoint.json",
      json.dumps({"iteration": iteration, "wall_s": wall_s}) + "\n",
    )

  # The training loop.

  def run(self, meta: dict, resume: bool = False) -> Path:
    """Train until ``max_iterations`` or ``max_seconds``; return the run directory.

    A new run refuses an existing run directory; ``resume`` continues one (after
    ``load_checkpoint``). ``meta`` (motion files, stage-1 run, reward cfg, ...) is
    written to ``run.json`` with the cfg on a new run; its paths are repository-relative
    (``runs.to_repo_path``). Every log interval appends a row to ``progress.csv``: timings,
    losses, sim episode statistics, estop crossings and the peak GPU memory.
    """
    log_dir = Path(self.cfg.runs_dir) / (self.cfg.run_name or self.stage)
    if resume:
      run_json = json.loads((log_dir / "run.json").read_text())
      run_json.setdefault("resumed", []).append(
        {"iteration": self.start_iteration, "wall_s": self._wall_offset}
      )
      progress = ProgressCsv(
        log_dir / "progress.csv", keep_through_iteration=self.start_iteration - 1
      )
    else:
      if log_dir.exists():
        raise FileExistsError(
          f"{log_dir} exists; choose another --runner.run-name or resume it"
        )
      log_dir.mkdir(parents=True)
      run_json = {
        "stage": self.stage,
        "runner": asdict(self.cfg),
        **meta,
        "wandb_id": uuid.uuid4().hex[:8],
      }
      progress = ProgressCsv(log_dir / "progress.csv")
    atomic_write_text(log_dir / "run.json", json.dumps(run_json, indent=2, default=str))
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name,
      id=run_json.setdefault("wandb_id", uuid.uuid4().hex[:8]),
      resume="allow",
      dir=str(log_dir),
      config={k: v for k, v in run_json.items() if k != "resumed"},
      mode=os.environ.get("WANDB_MODE", "offline"),
    )
    self.env.reset()
    self._seed_sim_history()
    self._on_sim_reset()
    wm = self.cfg.wm
    should_train = Ratio(
      self.env.num_envs
      / wm.num_batches
      / wm.batch_size
      / wm.horizon
      * self.cfg.replay_ratio
    )
    first_update = self.start_iteration + (self.cfg.resume_warmup if resume else 0)
    run_start = time.time() - self._wall_offset
    last_checkpoint = time.time()
    t0 = time.time()
    wm_time = policy_time = 0.0
    collected = updates = 0
    loss_dict: dict[str, torch.Tensor] = {}
    log_count = 0
    it = self.start_iteration
    for it in range(self.start_iteration, self.cfg.max_iterations):
      collected += self.step()
      for _ in range(should_train(it)):
        if self.replay_buffer.num_transitions < wm.horizon or it < first_update:
          continue
        data = (
          self.replay_buffer.sample(wm.horizon, wm.batch_size)
          for _ in range(wm.num_batches)
        )
        t = time.time()
        loss_dict.update(self.world_model_learner.update(data))
        wm_time += time.time() - t
        t = time.time()
        loss_dict.update(self.learner.update())
        policy_time += time.time() - t
        updates += 1
      wall = time.time() - run_start
      out_of_time = self.cfg.max_seconds > 0 and wall > self.cfg.max_seconds
      if it % self.cfg.log_interval == 0 or out_of_time:
        elapsed = time.time() - t0
        extras = self.logger._episode_extras()
        losses = {k: float(v) for k, v in loss_dict.items()}
        row = {
          "iteration": it,
          "wall_s": wall,
          "interval_s": elapsed,
          "s_per_iteration": elapsed
          / max(self.cfg.log_interval if it > self.start_iteration else 1, 1),
          "env_steps_per_s": collected / max(elapsed, 1e-6),
          "collect_s": elapsed - wm_time - policy_time,
          "wm_s": wm_time,
          "policy_s": policy_time,
          "updates": updates,
          "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9
          if torch.cuda.is_available()
          else 0.0,
          "mean_episode_length": sum(self.logger.lenbuffer)
          / max(len(self.logger.lenbuffer), 1),
          **losses,
          **self._sim_metrics(),
          **{
            k: v
            for k, v in extras.items()
            if k.startswith(("Episode_Termination", "Metrics/motion/error"))
          },
        }
        self.logger.log(
          it=log_count,
          total_it=self.cfg.max_iterations // self.cfg.log_interval,
          collect_time=row["collect_s"],
          wm_learn_time=wm_time,
          policy_learn_time=policy_time,
          loss_dict=loss_dict,
          num_collected_steps=collected,
        )
        progress.append(row)
        log_count += 1
        t0 = time.time()
        wm_time = policy_time = 0.0
        collected = updates = 0
      by_iteration = it > self.start_iteration and it % self.cfg.save_interval == 0
      by_clock = time.time() - last_checkpoint > self.cfg.checkpoint_interval_s
      if by_iteration or by_clock or out_of_time:
        self.save(log_dir, it, wall, periodic=not out_of_time)
        last_checkpoint = time.time()
      if out_of_time:
        break
    else:
      self.save(log_dir, it, time.time() - run_start)
    self._cleanup()
    return log_dir


class ImitationRunner(TwoAgentRunner):
  """Stage 1: both agents track the clips; one world model for the whole body."""

  stage = "imitation"

  def __init__(self, *args, rewards: ImitationRewardCfg | None = None, **kwargs):
    """Hold the reward cfg, then build everything."""
    self.reward_cfg = rewards or ImitationRewardCfg()
    super().__init__(*args, **kwargs)

  def _goals(self, motion_times, aux_state):
    """Return both agents' stage-1 goals from the clip."""
    return {
      "legs": {"goal_motion": goals.legs_goal(self.motion, motion_times, aux_state)},
      "arms": {"goal_motion": goals.arms_goal(self.tables, motion_times)},
    }

  def _init_policy(self) -> None:
    """Build both actors, both critics and the stage-1 world-model env."""
    self._make_tables()
    dims = imitation_goal_dims(self)
    self.actors = {
      a: build_imitation_actor(
        self.obs_dim,
        ACTION_DIMS[a],
        dims[a],
        self.cfg.latent_dim,
        self.cfg.actor_hidden_dims,
        self.cfg.history_length,
      ).to(self.device)
      for a in AGENTS
    }
    ee = goals.ee_window(
      self.tables, torch.zeros(1, dtype=torch.long, device=self.device)
    ).shape[-1]
    self._build_critics(
      self._representation.rep_state_dim
      + self._num_goals
      + ee
      + self._sim_context.output_dim
    )
    wm_env = ImitationWorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      batch_size=self.cfg.policy.batch_size,
      replay_buffer=self.replay_buffer,
      tables=self.tables,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      max_step_reward=max_step_rewards(
        self.reward_cfg, None, self.env.unwrapped.step_dt
      ),
      joint_limits=self.joint_limits,
      rewards=self.reward_cfg,
      device=self.device,
    )
    self._finish_policy(wm_env)


def imitation_goal_dims(runner: TwoAgentRunner) -> dict[str, int]:
  """Return each agent's stage-1 goal width, measured on frame 0."""
  t = torch.zeros(1, dtype=torch.long, device=runner.device)
  aux = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]], device=runner.device)
  return {
    "legs": goals.legs_goal(runner.motion, t, aux).shape[-1],
    "arms": goals.arms_goal(runner.tables, t).shape[-1],
  }


class CommandRunner(TwoAgentRunner):
  """Stage 2: command encoders into the frozen stage-1 decoders, under the command law."""

  stage = "commands"

  def __init__(
    self,
    *args,
    stage1_dir: Path,
    rewards: CommandRewardCfg | None = None,
    sampling: CommandSamplingCfg | None = None,
    **kwargs,
  ):
    """Hold the stage-1 run and the stage-2 settings, then build everything."""
    self.stage1_dir = Path(stage1_dir)
    self.reward_cfg = rewards or CommandRewardCfg()
    self.sampling = sampling or CommandSamplingCfg()
    super().__init__(*args, **kwargs)

  def _sampling(self) -> CommandSamplingCfg:
    """Return the run's command law."""
    return self.sampling

  def _init_policy(self) -> None:
    """Load the stage-1 world model and actors; build command actors, critics and the WM env."""
    self._make_tables()
    self._load_world_model(
      torch.load(self.stage1_dir / "world_model.pt", map_location=self.device)
    )
    stage1 = torch.load(self.stage1_dir / "actors.pt", map_location=self.device)
    dims = imitation_goal_dims(self)
    decoder_history = self.cfg.decoder_history_length or self.cfg.history_length
    self.actors = {}
    for a in AGENTS:
      imitation = build_imitation_actor(
        self.obs_dim,
        ACTION_DIMS[a],
        dims[a],
        self.cfg.latent_dim,
        self.cfg.actor_hidden_dims,
        decoder_history,
      ).to(self.device)
      imitation.load_state_dict(stage1[a])
      prior = None
      if self.cfg.command_prior:
        prior = build_latent_prior(
          self.obs_dim,
          decoder_history,
          self.cfg.command_prior_hidden_dims,
          self.cfg.latent_dim,
        ).to(self.device)
        prior.load_state_dict(
          torch.load(from_repo_path(self.cfg.command_prior), map_location=self.device)[
            a
          ]
        )
      self.actors[a] = CommandActor(
        imitation,
        goals.COMMAND_DIMS[a],
        self.cfg.command_hidden_dims,
        self.sampling.prior_weight,
        self.cfg.command_proprio,
        prior,
        self.sampling.residual_weight,
        self.cfg.history_length,
      ).to(self.device)
    cmd_dim = sum(goals.COMMAND_DIMS.values())
    self._build_critics(
      self._representation.rep_state_dim
      + cmd_dim
      + self._sim_context.output_dim
      + int(self.sampling.distill_share > 0.0)
    )
    dt = self.env.unwrapped.step_dt
    self.commands = goals.CommandProcess(
      self.tables, self.sampling, self.env.num_envs, dt, self.device
    )
    # The sim's distillation envs (env_cfgs.distill_envs) always follow the clip.
    n = self.env.num_envs
    self.commands.always_clip = (
      torch.arange(n, device=self.device) < round(self.sampling.distill_share * n)
    ).float()
    self.commands.start_all()
    step_reward = max_step_rewards(None, self.reward_cfg, dt)
    if self.sampling.distill_share > 0.0:
      step_reward = torch.maximum(
        step_reward, max_step_rewards(ImitationRewardCfg(), None, dt)
      )
    self._errors: dict[str, torch.Tensor] = {}
    self._error_steps = torch.zeros((), device=self.device)
    wm_env = CommandWorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      batch_size=self.cfg.policy.batch_size,
      replay_buffer=self.replay_buffer,
      tables=self.tables,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      max_step_reward=step_reward,
      joint_limits=self.joint_limits,
      rewards=self.reward_cfg,
      sampling=self.sampling,
      device=self.device,
    )
    self._finish_policy(wm_env)

  def _goals(self, motion_times, aux_state):
    """Return both agents' current commands."""
    return {
      "legs": {"goal_command": self.commands.vel},
      "arms": {"goal_command": self.commands.ee},
    }

  def _log_extras(self, extras: dict) -> dict:
    """Drop the clip's tracking metrics: no clip drives the robot in stage 2."""
    log = extras.get("log")
    if log is None:
      return extras
    return {
      **extras,
      "log": {k: v for k, v in log.items() if not k.startswith("Metrics/motion/")},
    }

  def _on_sim_reset(self) -> None:
    """Start a command segment on every env at its first frame."""
    self.commands.start_all()
    self.commands.refresh(self.motion_cmd.time_steps)

  def _after_step(self, next_states, dones, motion_times, rewards, terminated) -> None:
    """Record the step's command errors, then run the command law (segment ends, resets, clip frames).

    The errors compare the post-step pelvis twist and tool frames with the commands the
    step was taken under; rows that reset in the step (whose post-step state is the
    reset state) are not counted.
    """
    _, _, v_b, w_b, _, _ = decompose_rep_state(
      self._representation.represent(next_states)
    )
    errs = command_errors(
      self.motion_cmd, v_b, w_b, self.commands.vel, self.commands.ee
    )
    alive = (~dones.bool()).float()
    for k, v in errs.items():
      self._errors[k] = self._errors.get(k, 0.0) + (v * alive).sum()
    self._error_steps = self._error_steps + alive.sum()
    self.commands.tick()
    self.commands.start(dones.float())
    self.commands.refresh(self.motion_cmd.time_steps)

  def _sim_metrics(self) -> dict[str, float]:
    """Return the estop crossings and the mean command errors since the last log."""
    out = super()._sim_metrics()
    steps = max(float(self._error_steps), 1.0)
    out.update({f"Command/{k}": float(v) / steps for k, v in self._errors.items()})
    self._errors.clear()
    self._error_steps = torch.zeros((), device=self.device)
    return out


def load_command_runner(
  run_dir: Path,
  num_envs: int,
  device: str,
  play: bool = True,
  render: bool = False,
  terminations: bool = True,
  noise: bool = False,
) -> CommandRunner:
  """Rebuild a stage-2 run's runner from its ``run.json`` on a fresh env of ``num_envs`` and load it.

  Loads the stage-2 run's world model (``world_model.pt``) and actors. ``play`` builds
  the env without observation noise, pushes and reset jitter; ``noise=False`` also
  zeroes SuperMimic's proprio noise in the actors' histories (the sim-history ring adds
  it whatever the sensor call asks); ``terminations=False`` drops every termination (an
  evaluation that watches falls itself and must not be reset by the clip).
  """
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  from h12_train.marl.env_cfgs import command_env_cfg

  run_dir = Path(run_dir)
  meta = json.loads((run_dir / "run.json").read_text())
  cfg = config_from_dict(TwoAgentRunnerCfg, meta["runner"])
  cfg.sampling_mode = "start"
  cfg.buffer_size = 8
  cfg.runs_dir = str(run_dir.parent)
  sampling = config_from_dict(CommandSamplingCfg, meta.get("sampling", {}))
  rewards = config_from_dict(CommandRewardCfg, meta.get("rewards", {}))
  env_cfg = command_env_cfg(sampling, play=play)
  files = [str(from_repo_path(f)) for f in meta["motion_files"]]
  env_cfg.commands["motion"].motion_file = files if len(files) > 1 else files[0]
  env_cfg.commands["motion"].sampling_mode = "start"
  if not terminations:
    env_cfg.terminations = {}
    env_cfg.episode_length_s = 1.0e6
  env_cfg.scene.num_envs = num_envs
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(
      cfg=env_cfg, device=device, render_mode="rgb_array" if render else None
    )
  )
  runner = CommandRunner(
    env,
    cfg,
    task_id="commands",
    device=device,
    stage1_dir=from_repo_path(meta["stage1"]),
    rewards=rewards,
    sampling=sampling,
  )
  if (run_dir / "world_model.pt").exists():
    runner._load_world_model(
      torch.load(run_dir / "world_model.pt", map_location=device)
    )
  state = torch.load(run_dir / "actors.pt", map_location=device)
  for a in AGENTS:
    runner.actors[a].load_state_dict(state[a])
    runner.actors[a].eval()
  if not noise:
    runner._representation._proprio_noise_bounds.zero_()
  return runner


def resume_info(run_dir: Path) -> tuple[dict, int]:
  """Return a run's ``run.json`` and the first iteration a resume of it runs."""
  run_dir = Path(run_dir)
  return json.loads((run_dir / "run.json").read_text()), read_checkpoint_info(run_dir)[
    "iteration"
  ] + 1
