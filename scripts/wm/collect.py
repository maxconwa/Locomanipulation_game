"""Collect a world-model dataset (wm/collect.py) in the schema's on-disk format (wm/schema.py).

    # random Gaussian actions (per-env std, log-uniform), every noise off, pushes off
    python scripts/wm/collect.py --headless --num_envs 1024 --steps 1000 --noise_off --out /home/max/wm_data/phase1_noiseoff
    # a PPO checkpoint's two LSTM actors (the run's own overrides replayed, as play.py builds it)
    python scripts/wm/collect.py --headless --checkpoint <run>/checkpoints/agent_<N>.pt --num_envs 1024 --steps 1000 --out <dir>

Writes <out>/schema.json, <out>/collect.json (the run's settings and timing) and <out>/chunk_<i>.pt.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default=None, help="Default: LocoManip-Marl-Paper-v0 (or the checkpoint run's task).")
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--deterministic", action="store_true", help="Checkpoint: the actors' mean actions.")
parser.add_argument("--det_share", type=float, default=0.5, help="Checkpoint with --noise: share of envs deterministic.")
parser.add_argument("--noise", type=float, nargs=2, default=None,
                    help="Checkpoint: the means plus per-env Gaussian noise, std uniform in [lo, hi] (action units).")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--chunk_steps", type=int, default=50)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--noise_off", action="store_true")
parser.add_argument("--training", action="store_true", help="The warm start's cfg (no arm goals, ramp 0).")
parser.add_argument("--std_min", type=float, default=0.02)
parser.add_argument("--std_max", type=float, default=0.5)
parser.add_argument("--rho", type=float, default=0.0, help="AR(1) correlation of the random actions (its low end).")
parser.add_argument("--rho_max", type=float, default=None, help="Per-env rho uniform in [rho, rho_max].")
parser.add_argument("--calm_share", type=float, default=0.0, help="Share of envs with std in [std_min, calm_max].")
parser.add_argument("--calm_max", type=float, default=0.1)
parser.add_argument("--warmup", type=int, default=0, help="Steps run before recording starts.")
parser.add_argument("--goal_pool", default=None,
                    help="A run's arm goal pool (arm_goal_pool.pt): copied into the cache and used (the task loads it "
                         "when its settings match, else rebuilds and overwrites the copy, never this file).")
parser.add_argument("--curriculum_state", default=None,
                    help="A run's curriculum/state_<step>.pt: restored as a resume does (cfg.state_checkpoint_path, "
                         "training's warm start), and held: the warm-start gate never ends, nothing saved.")
parser.add_argument("--out", default=None, help="Default: no data written (timing / VRAM runs).")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
simulation_app = AppLauncher(args_cli).app

import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from locomanipulation_game.wm.collect import (CheckpointPolicy, ChunkWriter, RandomPolicy, collect,  # noqa: E402
                                              configure_cfg, curriculum_report, hold_curriculum_state)
from locomanipulation_game.wm.env_hooks import WMRecorder  # noqa: E402

CACHE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "logs", "wm_cache"))
os.makedirs(CACHE, exist_ok=True)
checkpoint = run_dir = None
if args_cli.checkpoint:
    from locomanipulation_game.tasks.locomanip_marl.run_files import evaluation_cfgs, replay_run

    checkpoint, run_dir, args_cli.task, _ = replay_run(args_cli.checkpoint, args_cli.task, hydra_args)
else:
    args_cli.task = args_cli.task or "LocoManip-Marl-Paper-v0"
    sys.argv = [sys.argv[0]] + hydra_args


@hydra_task_config(args_cli.task, "skrl_mappo_cfg_entry_point")
def main(env_cfg, agent_cfg: dict):
    if checkpoint:
        evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run_dir)
    configure_cfg(env_cfg, num_envs=args_cli.num_envs, seed=args_cli.seed, noise_off=args_cli.noise_off,
                  training=args_cli.training, cache_dir=CACHE, device=args_cli.device)  # (the goal pool: never the run's dir)
    if checkpoint:  # evaluation_cfgs' curriculum state; training stays as asked
        env_cfg.training = args_cli.training
    if args_cli.curriculum_state:
        hold_curriculum_state(env_cfg, args_cli.curriculum_state)
    if args_cli.goal_pool:  # the cfg's pool_file is relative to log_dir (the cache): an absolute path to a copy
        import hashlib
        import shutil

        tag = hashlib.sha256(os.path.abspath(args_cli.goal_pool).encode()).hexdigest()[:10]
        copy = os.path.join(CACHE, f"arm_goal_pool_{tag}.pt")
        if not os.path.exists(copy):
            shutil.copy(args_cli.goal_pool, copy)
        env_cfg.commands.arm_targets.pool_file = copy
        print(f"[WM] arm goal pool: {args_cli.goal_pool} (copy {copy})")
    raw = gym.make(args_cli.task, cfg=env_cfg)
    env = raw.unwrapped
    if args_cli.curriculum_state:
        report = curriculum_report(env, args_cli.curriculum_state)
    if checkpoint:
        from isaaclab_rl.skrl import SkrlVecEnvWrapper
        from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner

        wrapped = SkrlVecEnvWrapper(raw)
        runner = MarlRunner(wrapped, agent_cfg)
        runner.agent.load(checkpoint)
        runner.agent.enable_training_mode(False, apply_to_models=True)
        gen = torch.Generator(device=env.device).manual_seed(args_cli.seed)
        policy = CheckpointPolicy(runner, wrapped, deterministic=args_cli.deterministic, det_share=args_cli.det_share,
                                  noise_range=tuple(args_cli.noise) if args_cli.noise else None, generator=gen,
                                  env=env)
        obs, _ = wrapped.reset()

        def step_fn(actions):
            return wrapped.step(actions)[0]
    else:
        gen = torch.Generator(device=env.device).manual_seed(args_cli.seed)
        policy = RandomPolicy(env, std_min=args_cli.std_min, std_max=args_cli.std_max, rho=args_cli.rho,
                              rho_max=args_cli.rho_max, calm_share=args_cli.calm_share, calm_max=args_cli.calm_max,
                              generator=gen)
        obs, _ = env.reset()
        step_fn = None
    rec = WMRecorder(env)
    if args_cli.warmup:
        rec.enabled = False
        for _ in range(args_cli.warmup):
            actions = policy(obs)
            obs = step_fn(actions) if step_fn else env.step(actions)[0]
            policy.on_done(env.reset_buf.clone().bool())
        rec.enabled = True
    settings = {k: v for k, v in vars(args_cli).items() if isinstance(v, (int, float, str, bool, type(None)))}
    if args_cli.curriculum_state:
        settings["curriculum"] = report
    writer = ChunkWriter(args_cli.out, args_cli.chunk_steps, rec.schema, extra={"args": settings}) \
        if args_cli.out else None
    timing = collect(env, policy, rec, args_cli.steps, writer, obs, step_fn=step_fn)
    timing["peak_torch_alloc_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(f"[WM] done: {timing}" + (f"; {writer.index} chunks, {writer.bytes / 1e9:.2f} GB" if writer else ""))
    if writer:
        import json

        with open(os.path.join(args_cli.out, "collect.json"), "w") as f:
            json.dump({"args": settings, "timing": timing, "chunks": writer.index, "bytes": writer.bytes,
                       "dims": {"s": rec.schema.state_dim, "xi": rec.schema.xi_dim, "exo": rec.schema.exo_dim,
                                "a": rec.schema.action_dim, "r": len(rec.schema.reward_terms),
                                "d": len(rec.schema.done_terms), "o": rec.schema.obs_dim}}, f, indent=1)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
