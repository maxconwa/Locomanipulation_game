"""Isaac's self-contacts at random poses, for compare_contacts.py. In Isaac Lab's env (GPU, about 2 minutes):

    python source/locomanipulation_mjx/scripts/record_contacts.py OUT.npz [--colliders full|old] [--poses 4096]

Each robot floats clear of the ground: arms and torso uniform in 95 % of their soft range, the legs at the stance in the first half
and within 0.3 rad of it in the second. One 10 ms physics step from rest, then the self-contact sensors' forces, as the task reads them.
OUT: q (poses, joints), force (poses, links, links) in N, upper triangle, joint_names, link_names, colliders."""
import argparse
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--colliders", default="full", choices=["full", "old"])
ap.add_argument("--poses", type=int, default=4096)
AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args()
a.headless = True
app = AppLauncher(a).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.assets.h1_2 import COLLISION_LINK_NAMES, UPPER_JOINT_NAMES  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl.scene_cfg import SELF_CONTACT_SENSOR_NAMES  # noqa: E402

BATCH, TASK = 1024, "LocoManip-Marl-Paper-v0"
cfg = parse_env_cfg(TASK, device=a.device, num_envs=BATCH)
cfg.colliders = a.colliders
cfg.sync_derived()
env = gym.make(TASK, cfg=cfg)
base = env.unwrapped
base.reset()
robot, dev = base.scene["robot"], base.device
names = [n for n in robot.joint_names if "hinge" not in n]
ids = robot.find_joints(names, preserve_order=True)[0]
upper = robot.find_joints(UPPER_JOINT_NAMES, preserve_order=True)[0]
legs = [i for i in ids if i not in upper]
gen, limits = torch.Generator(device=dev).manual_seed(0), robot.data.soft_joint_pos_limits
links, rows, Q, F = COLLISION_LINK_NAMES, len(COLLISION_LINK_NAMES), [], []
for b in range(-(-a.poses // BATCH)):
    q = robot.data.default_joint_pos.clone()
    u = torch.rand(BATCH, len(upper), generator=gen, device=dev) * 0.95 + 0.025
    q[:, upper] = limits[:, upper, 0] + u * (limits[:, upper, 1] - limits[:, upper, 0])
    if 2 * b * BATCH >= a.poses:
        q[:, legs] += 0.6 * torch.rand(BATCH, len(legs), generator=gen, device=dev) - 0.3
        q[:, legs] = q[:, legs].clamp(limits[:, legs, 0], limits[:, legs, 1])
    root = robot.data.default_root_state.clone()
    root[:, :3] += base.scene.env_origins
    root[:, 2] += 3.0
    root[:, 7:] = 0.0
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    robot.set_joint_position_target(q)
    robot.write_data_to_sim()
    base.scene.reset()
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    base.sim.step(render=False)
    base.scene.update(base.physics_dt)
    f = torch.zeros(BATCH, rows, rows, device=dev)
    for i, s in enumerate(SELF_CONTACT_SENSOR_NAMES):
        f[:, i, i + 1:] = base.scene.sensors[s].data.force_matrix_w[:, 0].norm(dim=-1)
    Q.append(q[:, ids].cpu().numpy()), F.append(f.cpu().numpy())
q, f = np.concatenate(Q)[: a.poses], np.concatenate(F)[: a.poses]
np.savez_compressed(a.out, q=q, force=f, joint_names=names, link_names=list(links), colliders=a.colliders)
print(f"[CONTACTS] {len(q)} poses, {rows} links, with a self-contact {(f > 0.1).any((1, 2)).mean():.1%} -> {a.out}", flush=True)
env.close()
app.close()
sys.exit(0)
