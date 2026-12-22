"""Record everything of a trained policy's steps in the Isaac Lab task, to force the port through the same steps and compare
observations, targets and rewards number by number. Nominal plant and no sensor noise, as record_noise.py; sampled actions.
Per step: the state before it, the actions, what the env computed, and every per-env tensor the command and action terms, the
IMU, the filters and the reward managers hold after it. Needs Isaac Lab (env_isaaclab), from the repo:

    PYTHONPATH=source/locomanipulation_game python source/locomanipulation_mjx/scripts/record_steps.py \\
        --checkpoint <run>/checkpoints/agent_124800.pt --out steps.npz --log_dir <scratch folder with the run's arm_goal_pool.pt>
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--out", required=True)
p.add_argument("--log_dir", required=True)
p.add_argument("--envs", type=int, default=64)
p.add_argument("--warmup", type=int, default=1200)
p.add_argument("--steps", type=int, default=150)
AppLauncher.add_app_launcher_args(p)
a, rest = p.parse_known_args()
if any(os.path.exists(os.path.join(a.log_dir, d)) for d in ("params", "checkpoints")):
    sys.exit(f"--log_dir {a.log_dir} is a run's folder: give a scratch folder")
a.headless = True
app = AppLauncher(a).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.assets.h1_2 import FOOT_LINK_NAMES, LOWER_JOINT_NAMES, UPPER_JOINT_NAMES  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.recurrent import MarlRunner  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.run_files import evaluation_cfgs, replay_run  # noqa: E402
from locomanipulation_game.wm.collect import set_noise_off  # noqa: E402

checkpoint, run, task, _ = replay_run(a.checkpoint, None, rest)
torch.set_grad_enabled(False)
FRICTION = 0.8


def held(prefix, thing, n):
    """The per-env tensors an object holds, by attribute."""
    return {f"{prefix}/{k}": v for k, v in vars(thing).items() if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == n and v[0].numel() <= 400}


@hydra_task_config(task, "skrl_mappo_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = a.envs
    evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run)
    env_cfg.training, env_cfg.log_dir, env_cfg.seed = True, os.path.abspath(a.log_dir), 1
    env_cfg.commands.arm_targets.curriculum_window = env_cfg.commands.base_velocity.kernel_window_segments = 10**9  # levels held
    e = env_cfg.events
    for name in ("prepose", "add_torso_mass", "arm_link_mass", "hand_payload", "wrist_contact", "actuator_scales"):
        setattr(e, name, None)
    e.physics_material.params.update(static_friction_range=(FRICTION, FRICTION), dynamic_friction_range=(FRICTION, FRICTION))
    env_cfg.joint_friction_scale_range = None
    env_cfg.hip_roll_drive.rigid_prob, env_cfg.hip_roll_drive.warm_start_rigid = 1.0, False
    env_cfg.encoder_offset_rad = None
    set_noise_off(env_cfg)
    env_cfg.sync_derived()
    env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg))
    base = env.unwrapped
    runner = MarlRunner(env, agent_cfg)
    runner.agent.load(checkpoint)
    runner.agent.enable_training_mode(False, apply_to_models=True)
    robot, names, d = base.scene["robot"], LOWER_JOINT_NAMES + UPPER_JOINT_NAMES, base.scene["robot"].data
    ids = robot.find_joints(names, preserve_order=True)[0]
    feet = base.scene.sensors["contact_forces"].find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
    things = {f"command.{k}": base.command_manager.get_term(k) for k in base.command_manager.active_terms}
    things.update({f"action.{k}": base.action_manager.get_term(k) for k in base.action_manager.active_terms})
    things.update({k: getattr(base, k) for k in ("lowstate_imu", "joint_vel_lowpass", "mean_actions", "golem_monitor") if getattr(base, k, None) is not None})
    things["env"] = base

    def state():
        root = d.root_link_pose_w.clone()
        root[:, :3] -= base.scene.env_origins
        return {"root": root, "vel": torch.cat([d.root_com_lin_vel_w, d.root_com_ang_vel_w], 1), "q": d.joint_pos[:, ids], "dq": d.joint_vel[:, ids]}

    def everything():
        out = {}
        for name, thing in things.items():
            out.update(held(name, thing, a.envs))
        return out

    obs, _ = base.reset()
    states = base.state()
    runner.agent.reset_rnn(torch.ones(a.envs, 1, dtype=torch.bool, device=base.device))
    torch.manual_seed(1)
    rows, first = [], {}
    for step in range(a.warmup + a.steps):
        out = runner.agent.act(obs, {x: states for x in base.possible_agents}, timestep=0, timesteps=0)
        mean = {x: out[-1][x]["mean_actions"] for x in base.possible_agents}
        if step == a.warmup:  # what the first recorded step starts from
            first = {f"start/{k}": v.cpu().numpy().copy() for k, v in {**everything(), **{f"obs/{x}": obs[x] for x in obs}, "obs/critic": states}.items()}
        keep = {f"before/{k}": v.cpu().numpy().copy() for k, v in state().items()} if step >= a.warmup else {}
        keep.update({f"{k}/{x}": v[x].cpu().numpy().copy() for k, v in (("action", out[0]), ("mean", mean)) for x in base.possible_agents} if keep else {})
        obs, reward, terminated, truncated, _ = base.step(out[0])
        states, done = base.state(), terminated["legs"] | truncated["legs"]
        runner.agent.reset_rnn(done)
        if step < a.warmup:
            continue
        after = {**{f"after/{k}": v for k, v in state().items()}, **everything(), **{f"obs/{x}": obs[x] for x in obs}, "obs/critic": states, "done": done.flatten(),
                 "target": d.joint_pos_target[:, ids], "torque": d.applied_torque[:, ids], "feet": base.scene.sensors["contact_forces"].data.net_forces_w[:, feet],
                 **{f"reward/{x}": reward[x] for x in reward}, **{f"terms/{b}": m._step_reward for b, m in base.reward_managers.items()}}
        rows.append({**keep, **{k: v.cpu().numpy().copy() for k, v in after.items()}})
    keys = [k for k in rows[0] if all(k in r and r[k].shape == rows[0][k].shape for r in rows)]
    np.savez_compressed(a.out, **{k: np.stack([r[k] for r in rows]) for k in keys}, **first, env_origins=base.scene.env_origins.cpu().numpy(), joints=names, dt=base.step_dt, friction=FRICTION,
                        **{f"names/{b}": list(m.active_terms) for b, m in base.reward_managers.items()},
                        **{f"obs_names/{g}": [str(t) for t in base.observation_manager.active_terms[g]] for g in base.observation_manager.active_terms})
    print(f"[RECORD] {a.out}: {a.steps} steps x {a.envs} envs, {len(keys)} arrays, resets {np.stack([r['done'] for r in rows]).sum()},"
          f" {os.path.getsize(a.out if a.out.endswith('.npz') else a.out + '.npz') / 1e6:.0f} MB")
    sys.stdout.flush()
    os._exit(0)


main()
