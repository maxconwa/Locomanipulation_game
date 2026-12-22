"""Record a trained policy in the Isaac Lab task for replay_isaac.py: per policy step the robot's state before it, the
motors' targets during it and the feet's forces after it. The plant is nominal (no mass, friction, gain or payload draws,
rigid hip rolls, no gantry, no pushes), so that MuJoCo's can be the same. Needs Isaac Lab (env_isaaclab), from the repo:

    PYTHONPATH=source/locomanipulation_game python source/locomanipulation_mjx/scripts/record_isaac.py \\
        --checkpoint <run>/checkpoints/agent_124800.pt --out replay.npz
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--out", required=True)
p.add_argument("--envs", type=int, default=256)
p.add_argument("--warmup", type=int, default=150)
p.add_argument("--steps", type=int, default=400)
AppLauncher.add_app_launcher_args(p)
a, rest = p.parse_known_args()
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

checkpoint, run, task, _ = replay_run(a.checkpoint, None, rest)
torch.set_grad_enabled(False)
FRICTION = 0.8


@hydra_task_config(task, "skrl_mappo_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = a.envs
    evaluation_cfgs(env_cfg, agent_cfg, checkpoint, run)
    env_cfg.seed = 1
    e = env_cfg.events
    for name in ("prepose", "add_torso_mass", "arm_link_mass", "hand_payload", "wrist_contact", "actuator_scales"):
        setattr(e, name, None)
    e.physics_material.params.update(static_friction_range=(FRICTION, FRICTION), dynamic_friction_range=(FRICTION, FRICTION))
    env_cfg.joint_friction_scale_range = None
    env_cfg.hip_roll_drive.rigid_prob, env_cfg.hip_roll_drive.warm_start_rigid = 1.0, False
    env_cfg.encoder_offset_rad = None
    env_cfg.sync_derived()
    env = SkrlVecEnvWrapper(gym.make(task, cfg=env_cfg))
    base = env.unwrapped
    runner = MarlRunner(env, agent_cfg)
    runner.agent.load(checkpoint)
    runner.agent.enable_training_mode(False, apply_to_models=True)
    robot, names = base.scene["robot"], LOWER_JOINT_NAMES + UPPER_JOINT_NAMES
    ids = robot.find_joints(names, preserve_order=True)[0]
    feet = base.scene.sensors["contact_forces"].find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
    masses, d = robot.root_physx_view.get_masses()[0], robot.data
    obs, _ = base.reset()
    states, rows = base.state(), {k: [] for k in ("root", "vel", "q", "dq", "target", "torque", "feet", "done", "command")}
    for step in range(a.warmup + a.steps):
        out = runner.agent.act(obs, {x: states for x in base.possible_agents}, timestep=0, timesteps=0)
        act = {x: out[-1][x].get("mean_actions", out[0][x]) for x in base.possible_agents}
        before = {"root": d.root_link_pose_w.clone(), "vel": torch.cat([d.root_com_lin_vel_w, d.root_com_ang_vel_w], 1),
                  "q": d.joint_pos[:, ids].clone(), "dq": d.joint_vel[:, ids].clone()}
        before["root"][:, :3] -= base.scene.env_origins
        obs, _, terminated, truncated, _ = base.step(act)
        states, done = base.state(), terminated["legs"] | truncated["legs"]
        runner.agent.reset_rnn(done)
        if step < a.warmup:
            continue
        before.update(target=d.joint_pos_target[:, ids], torque=d.applied_torque[:, ids], done=done,
                      feet=base.scene.sensors["contact_forces"].data.net_forces_w[:, feet],
                      command=base.command_manager.get_command("base_velocity")[:, :3])
        for k, v in before.items():
            rows[k].append(v.cpu().numpy().copy())
    np.savez_compressed(a.out, **{k: np.stack(v) for k, v in rows.items()}, joints=names, bodies=robot.body_names, masses=masses.numpy(),
                        dt=base.step_dt, friction=FRICTION, armature=d.joint_armature[0, ids].cpu().numpy(),
                        kp=d.default_joint_stiffness[0, ids].cpu().numpy(), kd=d.default_joint_damping[0, ids].cpu().numpy())
    print(f"[RECORD] {a.out}: {a.steps} steps x {a.envs} envs, falls {np.stack(rows['done']).sum()}, mass {masses.sum():.2f} kg")
    sys.stdout.flush()
    os._exit(0)


main()
