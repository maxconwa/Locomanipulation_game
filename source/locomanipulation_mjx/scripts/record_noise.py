"""Record the Isaac Lab task as training starts, without a policy, for replay_isaac.py: the first half of the envs get zero
actions, the rest one fixed noise sequence each (std 1, the policy's first spread). Nominal plant and no sensor noise, as
record_isaac.py. Loads no checkpoint; writes --out and, in --log_dir (a scratch folder), what the env itself saves.
From the repo, in env_isaaclab:

    PYTHONPATH=source/locomanipulation_game python source/locomanipulation_mjx/scripts/record_noise.py \\
        --out noise.npz --log_dir <scratch folder, with a run's arm_goal_pool.pt copied in to skip building one>
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--log_dir", required=True)
p.add_argument("--task", default="LocoManip-Marl-Paper-v0")
p.add_argument("--envs", type=int, default=256)
p.add_argument("--steps", type=int, default=400)
AppLauncher.add_app_launcher_args(p)
a, rest = p.parse_known_args()
if os.path.exists(os.path.join(a.log_dir, "params")) or os.path.exists(os.path.join(a.log_dir, "checkpoints")):
    sys.exit(f"--log_dir {a.log_dir} is a run's folder: give a scratch folder")
os.makedirs(a.log_dir, exist_ok=True)
a.headless = True
sys.argv = [sys.argv[0], *rest]
app = AppLauncher(a).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.assets.h1_2 import FOOT_LINK_NAMES, LOWER_JOINT_NAMES, UPPER_JOINT_NAMES  # noqa: E402
from locomanipulation_game.wm.collect import set_noise_off  # noqa: E402

torch.set_grad_enabled(False)
FRICTION = 0.8


@hydra_task_config(a.task, "skrl_mappo_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.scene.num_envs, env_cfg.seed = a.envs, 1
    env_cfg.log_dir, env_cfg.training = os.path.abspath(a.log_dir), True
    e = env_cfg.events
    for name in ("prepose", "add_torso_mass", "arm_link_mass", "hand_payload", "wrist_contact", "actuator_scales"):
        setattr(e, name, None)
    e.physics_material.params.update(static_friction_range=(FRICTION, FRICTION), dynamic_friction_range=(FRICTION, FRICTION))
    env_cfg.joint_friction_scale_range = None
    env_cfg.hip_roll_drive.rigid_prob, env_cfg.hip_roll_drive.warm_start_rigid = 1.0, False
    env_cfg.encoder_offset_rad = None
    set_noise_off(env_cfg)
    env_cfg.sync_derived()
    base = gym.make(a.task, cfg=env_cfg).unwrapped
    robot, names, d = base.scene["robot"], LOWER_JOINT_NAMES + UPPER_JOINT_NAMES, base.scene["robot"].data
    ids = robot.find_joints(names, preserve_order=True)[0]
    feet = base.scene.sensors["contact_forces"].find_bodies(FOOT_LINK_NAMES, preserve_order=True)[0]
    masses = robot.root_physx_view.get_masses()[0]
    sizes = {b: base.action_spaces[b].shape[-1] for b in base.possible_agents}
    noise = np.random.default_rng(0).normal(size=(a.steps, a.envs, sum(sizes.values()))).astype(np.float32)
    noise[:, : a.envs // 2] = 0.0
    base.reset()
    rows = {k: [] for k in ("root", "vel", "q", "dq", "target", "torque", "feet", "done", "command")}
    delays = set()
    for step in range(a.steps):
        x, act, i = torch.from_numpy(noise[step]).to(base.device), {}, 0
        for b, n in sizes.items():
            act[b], i = x[:, i:i + n], i + n
        delays.add(tuple(base.effective_delay_range()))
        before = {"root": d.root_link_pose_w.clone(), "vel": torch.cat([d.root_com_lin_vel_w, d.root_com_ang_vel_w], 1),
                  "q": d.joint_pos[:, ids].clone(), "dq": d.joint_vel[:, ids].clone()}
        before["root"][:, :3] -= base.scene.env_origins
        _, _, terminated, truncated, _ = base.step(act)
        before.update(target=d.joint_pos_target[:, ids], torque=d.applied_torque[:, ids],
                      done=(terminated["legs"] | truncated["legs"]).flatten(),
                      feet=base.scene.sensors["contact_forces"].data.net_forces_w[:, feet],
                      command=base.command_manager.get_command("base_velocity")[:, :3])
        for k, v in before.items():
            rows[k].append(v.cpu().numpy().copy())
    np.savez_compressed(a.out, **{k: np.stack(v) for k, v in rows.items()}, actions=noise, delays=np.array(sorted(delays)),
                        still=np.arange(a.envs) < a.envs // 2, joints=names, bodies=robot.body_names, masses=masses.numpy(),
                        dt=base.step_dt, friction=FRICTION, armature=d.joint_armature[0, ids].cpu().numpy(),
                        kp=d.default_joint_stiffness[0, ids].cpu().numpy(), kd=d.default_joint_damping[0, ids].cpu().numpy())
    done = np.stack(rows["done"])
    print(f"[RECORD] {a.out}: {a.steps} steps x {a.envs} envs at {base.step_dt} s, action delay (low, high) {sorted(delays)}, resets: zero"
          f" actions {done[:, : a.envs // 2].sum()}, noise {done[:, a.envs // 2:].sum()}, mass {masses.sum():.2f} kg")
    sys.stdout.flush()
    os._exit(0)


main()
