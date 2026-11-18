"""The walking test, Isaac side: a fixed schedule of velocity commands (walk.py) in LocoManip-Marl-Direct-v0.

Every env walks the same schedule (no arm goals, no pushes, no reset noise) with deterministic actions; a fallen env
restarts. walk.py scores each segment from the pelvis velocity: the mean over the segment and its tracking ratio.
eval_walk_mujoco.py runs the same schedule in MuJoCo and prints both side by side:

    python mujoco_evals/eval_sim2sim_walk.py --checkpoint <run>/checkpoints/agent_<N>.pt --out <dir> --headless
    python mujoco_evals/eval_walk_mujoco.py --checkpoint <run>/checkpoints/agent_<N>.pt --out <dir>

Writes <dir>/isaac.json.
"""

import argparse
import os
import sys
from pathlib import Path

# the repository root in place of this directory, whose module names (common, policy, metrics) are generic
sys.path[0] = str(Path(__file__).resolve().parents[1])

from isaaclab.app import AppLauncher  # noqa: E402

from mujoco_evals import walk  # noqa: E402  (numpy only)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="LocoManip-Marl-Direct-v0")
parser.add_argument("--algorithm", default="mappo")
parser.add_argument("--schedule", default=walk.DEFAULT_SCHEDULE, help="stand:S | walk:S:vx:vy:wz items")
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner  # noqa: E402

from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.tasks.locomanip_marl.odometry import estimator_checkpoint_for  # noqa: E402

events = walk.parse_schedule(args.schedule)
total_s = sum(e["duration"] for e in events)

RUN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(args.checkpoint)))
env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent_cfg = load_cfg_from_registry(args.task, f"skrl_{args.algorithm}_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
env_cfg.log_dir = RUN_DIR
env_cfg.estimator.train = False
env_cfg.estimator.checkpoint_path = estimator_checkpoint_for(args.checkpoint)
env_cfg.episode_length_s = total_s + 30.0
env_cfg.commands.arm_targets.arm_goal_prob = 0.0
env_cfg.events.push_robot = None
env_cfg.events.reset_joints.params["position_range"] = (0.0, 0.0)
env_cfg.events.reset_joints.params["velocity_range"] = (0.0, 0.0)
env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
env_cfg.events.reset_base.params["velocity_range"] = {}
agent_cfg["trainer"]["close_environment_at_exit"] = False
agent_cfg["agent"]["experiment"]["write_interval"] = 0
agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0

env = SkrlVecEnvWrapper(gym.make(args.task, cfg=env_cfg))
base = env.unwrapped
arm = base.command_manager.get_term("arm_targets")
vel_cmd = base.command_manager.get_term("base_velocity")
robot = base.scene["robot"]
arm._record_outcomes = lambda *a, **k: None
arm.update_levels = lambda env_ids, fell: None
runner = MarlRunner(env, agent_cfg)
runner.agent.load(args.checkpoint)
runner.agent.enable_training_mode(False, apply_to_models=True)


def act(obs, states):
    outputs = runner.agent.act(obs, {a: states for a in base.possible_agents}, timestep=0, timesteps=0)
    return {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in base.possible_agents}


dt = base.step_dt
steps = int(round(total_s / dt))
ev = np.zeros(steps, dtype=int)
vel = np.zeros((args.num_envs, steps, 3))
counted = np.ones((args.num_envs, steps), dtype=bool)
falls = [[] for _ in range(args.num_envs)]
restarted = np.full(args.num_envs, -1e9)
with torch.inference_mode():
    obs, _ = base.reset()
    states = base.state()
    for step in range(steps):
        t = step * dt
        ev[step] = i = walk.event_index(events, t)
        cmd = torch.tensor(events[i]["cmd"], device=base.device)
        vel_cmd.vel_command_b[:] = cmd
        vel_cmd.time_left[:] = 1.0e6
        vel_cmd.is_standing_env[:] = bool(cmd.abs().max() < 1e-6)
        obs, _, terminated, truncated, _ = base.step(act(obs, states))
        states = base.state()
        done = (terminated["legs"] | truncated["legs"]).cpu().numpy()
        vel[:, step, :2] = robot.data.root_lin_vel_b[:, :2].cpu().numpy()
        vel[:, step, 2] = robot.data.root_ang_vel_b[:, 2].cpu().numpy()
        for k in np.nonzero(done)[0]:
            falls[k].append(i)
            restarted[k] = t + dt
        counted[:, step] = t + dt - restarted >= walk.SETTLE_AFTER_FALL_S
per_env = [walk.score(events, ev, vel[k], counted[k], falls[k], dt) for k in range(args.num_envs)]
os.makedirs(args.out, exist_ok=True)
result = walk.write(os.path.join(args.out, "isaac.json"), "isaac", {
    "checkpoint": os.path.abspath(args.checkpoint), "task": args.task, "schedule": args.schedule,
    "num_envs": args.num_envs, "seed": args.seed}, per_env)
print(walk.table([result]))
print(f"[eval_sim2sim_walk] {args.num_envs} envs, falls {[len(f) for f in falls]}; wrote {args.out}/isaac.json")
sys.stdout.flush()
os._exit(0)
