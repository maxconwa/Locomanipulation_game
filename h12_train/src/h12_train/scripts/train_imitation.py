"""Stage 1: train the H1-2's legs and arms actors to track motions with SuperMimic.

Usage (from the h12_train project)::

  uv run python -m h12_train.scripts.train_imitation --motion-file '<motions>/*.npz' \\
    --num-envs 6144 --runner.run-name walk_s1
  uv run python -m h12_train.scripts.train_imitation --resume <run dir> [--runner.max-seconds S]

``--motion-file`` takes a file, a glob (``**`` recursive), a comma-separated list or a
packed motion directory; every ``.npz`` must be at the env's 50 Hz. The run goes to
``<runs dir>/<run name>/`` (``$H12_RUNS_DIR``, default ``data/runs`` under the
repository root; ``--runner.runs-dir`` overrides it) and an existing directory is
refused: ``run.json`` (every setting, the seed, the reward cfg, the motion files),
``progress.csv``, ``world_model.pt``, ``actors.pt``, ``critics.pt``, ``checkpoint.pt``
and wandb's offline files (``WANDB_MODE`` overrides ``offline``).

``--resume <run dir>`` continues a run from its ``checkpoint.pt`` with the settings in
its ``run.json``; only ``--runner.max-seconds`` (total wall time over every segment)
and ``--runner.max-iterations`` are taken from this command line.
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import tyro

from h12_train.marl.config import ImitationRewardCfg
from h12_train.marl.env_cfgs import imitation_env_cfg
from h12_train.marl.runner import ImitationRunner, TwoAgentRunnerCfg, resume_info
from h12_train.marl.runs import config_from_dict, from_repo_path, to_repo_path
from h12_train.scripts.motion_files import check_motion_fps, resolve_motion_files


@dataclass
class TrainImitationConfig:
  """Command-line options of train_imitation."""

  motion_file: str | None = None
  """Motion files; required unless --resume."""
  num_envs: int = 4096
  device: str | None = None
  resume: str | None = None
  """A stage-1 run directory to continue."""
  runner: TwoAgentRunnerCfg = field(default_factory=TwoAgentRunnerCfg)
  rewards: ImitationRewardCfg = field(default_factory=ImitationRewardCfg)


def main() -> None:
  """Build the stage-1 env and runner and train (or resume)."""
  args = tyro.cli(TrainImitationConfig, config=(tyro.conf.FlagConversionOff,))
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
    rewards = config_from_dict(ImitationRewardCfg, meta["rewards"])
    files = [str(from_repo_path(f)) for f in meta["motion_files"]]
    num_envs = meta["num_envs"]
  else:
    if args.motion_file is None:
      raise SystemExit("--motion-file is required for a new run")
    runner_cfg, rewards, num_envs = args.runner, args.rewards, args.num_envs
    files = resolve_motion_files(args.motion_file)
    if runner_cfg.seed is None:
      runner_cfg.seed = random.randrange(2**31)
  cfg = imitation_env_cfg()
  check_motion_fps(files, cfg.decimation * cfg.sim.mujoco.timestep)
  cfg.seed = runner_cfg.seed + start
  cfg.commands["motion"].motion_file = files if len(files) > 1 else files[0]
  cfg.commands["motion"].sampling_mode = (
    "external" if runner_cfg.sampling_mode == "return" else runner_cfg.sampling_mode
  )
  env = create_env(cfg, num_envs, device)
  runner = ImitationRunner(
    env, runner_cfg, task_id="imitation", device=device, rewards=rewards
  )
  if args.resume:
    runner.load_checkpoint(Path(args.resume) / "checkpoint.pt")
  log_dir = runner.run(
    {
      "motion_files": [to_repo_path(f) for f in files],
      "num_envs": num_envs,
      "rewards": asdict(rewards),
    },
    resume=bool(args.resume),
  )
  print(f"[INFO] stage 1 run: {log_dir}")


if __name__ == "__main__":
  main()
