"""Profile per-step wall-clock time of LocoManip-Marl-Paper-v0 across sub-components on GPU.

Measures wall-clock milliseconds per policy step (with CUDA synchronization around each hook when --sync is set)
broken down by:
  - _pre_physics_step (action manager + delay history)
  - _apply_action (x decimation: delay lookup, SeriesElasticActuator, GolemMonitor, LowstateImu)
  - sim.step / PhysX (total step minus Python hooks)
  - _get_dones, _get_rewards, _get_observations (including command_manager.compute / ArmKinematics)
Also reports CPU scaling governor, GPU utilization/VRAM, and throughput (env steps/s and transitions/s).

Usage (run when no other GPU training is active):
    python scripts/profile_step.py --headless --num_envs 4096 --steps 200 \\
        [--pool_file logs/sysid_2026-12-16/arm_goal_pool_h12_sysid.pt] [--sync]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import importlib.util
if importlib.util.find_spec("isaaclab_newton"):
    raise SystemExit("not ported to Isaac Lab 3.x yet: run it under 2.3 (env_isaaclab)")
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="LocoManip-Marl-Paper-v0")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--warmup", type=int, default=20, help="Warmup policy steps (triggers JIT compilation).")
parser.add_argument("--steps", type=int, default=200, help="Measured policy steps.")
parser.add_argument("--pool_file", default=None, help="Optional cached arm_goal_pool.pt to skip pool rebuild.")
parser.add_argument("--sync", action="store_true", help="Call torch.cuda.synchronize() around each timed hook.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.set_float32_matmul_precision("high")

import locomanipulation_game.tasks  # noqa: E402, F401


def _cpu_governor() -> str:
    path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return path.read_text().strip() if path.is_file() else "unknown"


@hydra_task_config(args_cli.task, "skrl_mappo_cfg_entry_point")
def main(env_cfg, _agent_cfg):
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.pool_file:
        env_cfg.log_dir = str(Path(args_cli.pool_file).resolve().parent)
        env_cfg.commands.arm_targets.pool_file = str(Path(args_cli.pool_file).resolve())
    env_cfg.sync_derived()

    env = gym.make(args_cli.task, cfg=env_cfg)
    raw = env.unwrapped
    device = raw.device
    do_sync = bool(args_cli.sync) and torch.cuda.is_available()

    def _sync():
        if do_sync:
            torch.cuda.synchronize(device)

    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    active = [False]

    def _wrap(obj, attr: str, label: str):
        orig = getattr(obj, attr)

        def _wrapped(*args, **kwargs):
            if not active[0]:
                return orig(*args, **kwargs)
            _sync()
            t0 = time.perf_counter()
            out = orig(*args, **kwargs)
            _sync()
            totals[label] = totals.get(label, 0.0) + (time.perf_counter() - t0)
            counts[label] = counts.get(label, 0) + 1
            return out

        setattr(obj, attr, _wrapped)

    _wrap(raw, "_pre_physics_step", "_pre_physics_step")
    _wrap(raw, "_apply_action", "_apply_action (all 5x)")
    _wrap(raw, "_sample_imu", "  - _sample_imu (5x)")
    _wrap(raw.golem_monitor, "update", "  - golem_monitor.update (5x)")
    if raw.hip_roll_drive is not None:
        _wrap(raw.hip_roll_drive, "compute", "  - hip_roll_drive.compute (5x)")
    _wrap(raw, "_get_dones", "_get_dones")
    _wrap(raw, "_get_rewards", "_get_rewards")
    _wrap(raw, "_get_observations", "_get_observations")
    _wrap(raw.command_manager, "compute", "  - command_manager.compute")

    env.reset()
    actions = {
        agent: torch.zeros((args_cli.num_envs, raw.cfg.action_spaces[agent]), device=device)
        for agent in raw.cfg.possible_agents
    }

    for _ in range(args_cli.warmup):
        env.step(actions)

    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    active[0] = True
    t_start = time.perf_counter()
    for _ in range(args_cli.steps):
        env.step(actions)
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
    wall = time.perf_counter() - t_start
    active[0] = False

    n = args_cli.steps
    ms_total = 1000.0 * wall / n
    it_s = n / wall
    trans_s = it_s * args_cli.num_envs
    top_sum = sum(totals.get(k, 0.0) for k in (
        "_pre_physics_step", "_apply_action (all 5x)", "_get_dones", "_get_rewards", "_get_observations",
    ))
    ms_physx = max(0.0, ms_total - 1000.0 * top_sum / n)

    gov = _cpu_governor()
    print("\n================ Step Profile ================")
    print(f"Task: {args_cli.task} | num_envs={args_cli.num_envs} | steps={n} | sync={do_sync}")
    print(f"CPU governor: {gov}" + ("  <-- WARNING: switch to 'performance'!" if gov == "powersave" else ""))
    if torch.cuda.is_available():
        mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f"Peak PyTorch CUDA VRAM: {mem_gb:.2f} GB")
    print(f"Total: {ms_total:6.2f} ms/step  ({it_s:5.2f} steps/s | {trans_s:,.0f} transitions/s)")
    print("----------------------------------------------")
    order = [
        "_pre_physics_step",
        "_apply_action (all 5x)",
        "  - hip_roll_drive.compute (5x)",
        "  - golem_monitor.update (5x)",
        "  - _sample_imu (5x)",
        "_get_dones",
        "_get_rewards",
        "_get_observations",
        "  - command_manager.compute",
    ]
    for label in order:
        if label in totals:
            ms = 1000.0 * totals[label] / n
            pct = 100.0 * ms / ms_total
            print(f"{label:32s}: {ms:6.2f} ms ({pct:5.1f}%)  [calls={counts[label]}]")
    print(f"{'PhysX + scene.update + other':32s}: {ms_physx:6.2f} ms ({100.0 * ms_physx / ms_total:5.1f}%)")
    print("==============================================\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
