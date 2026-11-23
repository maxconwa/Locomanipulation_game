"""Stage 2: train the legs' velocity and the arms' end-effector command encoders.

Usage (from the h12_train project)::

  uv run python -m h12_train.scripts.train_commands --stage1 <stage-1 run dir> \\
    --num-envs 6144 --runner.run-name walk_s2
  uv run python -m h12_train.scripts.train_commands --resume <run dir> [--runner.max-seconds S]

Loads the stage-1 run's world model and actors (its ``run.json`` names the motions,
whose states start the episodes), freezes the actors and trains a command encoder per
agent through the world model, collecting sim data under the command law
(``config.CommandSamplingCfg``). Outputs and ``--resume`` as train_imitation's;
``run.json`` also records the reward cfg, the command law and the randomisation
(``--randomisation.*``: target delay, gain and inertia ranges; off by default).
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import tyro

from h12_train.marl.config import (
  CommandRewardCfg,
  CommandSamplingCfg,
  RandomisationCfg,
)
from h12_train.marl.env_cfgs import command_env_cfg
from h12_train.marl.runner import CommandRunner, TwoAgentRunnerCfg, resume_info
from h12_train.marl.runs import config_from_dict, from_repo_path, to_repo_path
from h12_train.scripts.motion_files import check_motion_fps


@dataclass
class TrainCommandsConfig:
  """Command-line options of train_commands."""

  stage1: str | None = None
  """The stage-1 run directory; required unless --resume."""
  num_envs: int = 4096
  device: str | None = None
  resume: str | None = None
  """A stage-2 run directory to continue."""
  runner: TwoAgentRunnerCfg = field(
    default_factory=lambda: TwoAgentRunnerCfg(sampling_mode="uniform")
  )
  rewards: CommandRewardCfg = field(default_factory=CommandRewardCfg)
  sampling: CommandSamplingCfg = field(default_factory=CommandSamplingCfg)
  randomisation: RandomisationCfg = field(default_factory=RandomisationCfg)
  """Target delay and gain and inertia randomisation of the sim; off by default."""


def main() -> None:
  """Build the stage-2 env and runner and train (or resume)."""
  args = tyro.cli(TrainCommandsConfig, config=(tyro.conf.FlagConversionOff,))
  from supermimic.scripts.train_utils import create_env, setup_device

  os.environ.setdefault("WANDB_MODE", "offline")
  device = setup_device(args.device)
  start = 0
  if args.resume:
    run_dir = Path(args.resume)
    meta, start = resume_info(run_dir)
    runner_cfg = config_from_dict(TwoAgentRunnerCfg, meta["runner"])
    runner_cfg.max_seconds, runner_cfg.max_iterations = (
      args.runner.max_seconds,
      args.runner.max_iterations,
    )
    runner_cfg.runs_dir, runner_cfg.run_name = str(run_dir.parent), run_dir.name
    rewards = config_from_dict(CommandRewardCfg, meta["rewards"])
    sampling = config_from_dict(CommandSamplingCfg, meta["sampling"])
    randomisation = config_from_dict(RandomisationCfg, meta.get("randomisation", {}))
    stage1 = from_repo_path(meta["stage1"])
    num_envs = meta["num_envs"]
  else:
    if args.stage1 is None:
      raise SystemExit("--stage1 is required for a new run")
    runner_cfg, rewards, sampling, num_envs = (
      args.runner,
      args.rewards,
      args.sampling,
      args.num_envs,
    )
    randomisation = args.randomisation
    stage1 = Path(args.stage1)
    if runner_cfg.seed is None:
      runner_cfg.seed = random.randrange(2**31)
  if runner_cfg.sampling_mode == "return":
    raise SystemExit(
      "stage 2 has no tracking return to sample resets by; use uniform, adaptive or start"
    )
  meta1 = json.loads((stage1 / "run.json").read_text())
  s1_runner = meta1["runner"]
  # The command encoders may read a longer history than the stage-1 actors
  # (--runner.history-length); the decoders keep their own.
  runner_cfg.decoder_history_length = s1_runner["history_length"]
  runner_cfg.history_length = max(
    runner_cfg.history_length, s1_runner["history_length"]
  )
  for key in (
    "latent_dim",
    "actor_hidden_dims",
    "dynamics_hidden_dims",
  ):
    setattr(
      runner_cfg,
      key,
      tuple(s1_runner[key]) if isinstance(s1_runner[key], list) else s1_runner[key],
    )
  files = [str(from_repo_path(f)) for f in meta1["motion_files"]]
  cfg = command_env_cfg(sampling, randomisation=randomisation)
  check_motion_fps(files, cfg.decimation * cfg.sim.mujoco.timestep)
  cfg.seed = runner_cfg.seed + start
  cfg.commands["motion"].motion_file = files if len(files) > 1 else files[0]
  cfg.commands["motion"].sampling_mode = runner_cfg.sampling_mode
  env = create_env(cfg, num_envs, device)
  runner = CommandRunner(
    env,
    runner_cfg,
    task_id="commands",
    device=device,
    stage1_dir=stage1,
    rewards=rewards,
    sampling=sampling,
  )
  if args.resume:
    runner.load_checkpoint(Path(args.resume) / "checkpoint.pt")
  log_dir = runner.run(
    {
      "motion_files": [to_repo_path(f) for f in files],
      "num_envs": num_envs,
      "stage1": to_repo_path(stage1),
      "rewards": asdict(rewards),
      "sampling": asdict(sampling),
      "randomisation": asdict(randomisation),
    },
    resume=bool(args.resume),
  )
  print(f"[INFO] stage 2 run: {log_dir}")


if __name__ == "__main__":
  main()
