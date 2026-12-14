"""Check the fall check (mdp.pelvis_contact_or_tilt) in Isaac: the robot's own hand pressed on its pelvis is not a fall;
the pelvis on the ground is.

    python scripts/check_fall_self_contact.py [--task LocoManip-Marl-Skills-v0]

Env 0: standing, its upper body set to the joint solution of GOLEM's look goal (left_only-3 goal 6: both pinch points
at about (0.12, +-0.21, -0.03) in the pelvis frame), which puts the hands on the pelvis. Env 1: the same robot lying on
its back with the pelvis on the ground, judged with the tilt limits off (only the contact branch). Each is held for a
few physics steps, then judged by the fall check and by the net pelvis force alone (the old check). Exit 0 on PASS.
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="LocoManip-Marl-Skills-v0")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import math  # noqa: E402
import torch  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.assets.h1_2 import COLLISION_LINK_NAMES, UPPER_JOINT_NAMES  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl import mdp  # noqa: E402

# GOLEM's look goal (skill_goals.npz, left_only-3 goal 6): per arm the pinch point and grasp-frame quaternion (w first)
# in the pelvis frame
LOOK = [[0.115, 0.21, -0.025, 0.958, 0.034, 0.253, -0.127], [0.115, -0.209, -0.025, 0.958, -0.033, 0.253, 0.127]]


def main() -> int:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=2)
    env_cfg.events.prepose.params["prob"] = 0.0
    env = gym.make(args_cli.task, cfg=env_cfg)
    base = env.unwrapped
    base.reset()
    robot = base.scene["robot"]
    arm = base.command_manager.get_term("arm_targets")
    kin = arm._kin
    dev = base.device

    # the look goal's wrist poses (pinch point less the grasp offset) and their joint solution
    goal = torch.tensor(LOOK, device=dev, dtype=kin.dtype).unsqueeze(0)  # (1, 2, 7)
    offset = kin.grasp_offset.to(dev, kin.dtype)
    q = goal[..., 3:] / goal[..., 3:].norm(dim=-1, keepdim=True)
    wrist = torch.cat([goal[..., :3] - torch.stack([quat_apply(q[:, a], offset[a].unsqueeze(0)) for a in range(2)], 1),
                       q], -1)
    start = arm._default_arm_q[:1].to(kin.dtype)
    upper_q, _ = kin.solve_best(wrist, torch.stack([start]), arm._solve_low, arm._solve_high, iters=200,
                                damping=arm.cfg.solve_damping, rot_weight=arm.cfg.solve_rot_weight)
    upper_ids = robot.find_joints(UPPER_JOINT_NAMES, preserve_order=True)[0]

    root = robot.data.default_root_state.clone()
    root[:, :3] += base.scene.env_origins
    # env 1 on its back: pitched -90 deg about y, the pelvis 0.12 m over the ground
    root[1, 3:7] = quat_from_euler_xyz(torch.tensor([0.0], device=dev), torch.tensor([-math.pi / 2], device=dev),
                                       torch.tensor([0.0], device=dev))[0]
    root[1, 2] = base.scene.env_origins[1, 2] + 0.12
    joint_pos = robot.data.default_joint_pos.clone()
    joint_pos[0, upper_ids] = upper_q[0].to(joint_pos.dtype)
    sensor_cfg = SceneEntityCfg("contact_forces", body_names="pelvis")
    sensor_cfg.resolve(base.scene)
    net = base.scene.sensors["contact_forces"]
    selfs = base.scene.sensors["self_contact_pelvis"]
    others = COLLISION_LINK_NAMES[1:]
    worst = {"self_net": 0.0, "self_new": False, "ground_net": 0.0, "ground_new": True}
    for k in range(10):
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
        robot.set_joint_position_target(joint_pos)
        robot.write_data_to_sim()
        base.sim.step(render=False)
        base.scene.update(base.physics_dt)
        new = mdp.pelvis_contact_or_tilt(base, sensor_cfg, max_roll=0.8, max_pitch=1.0)
        new_ground = mdp.pelvis_contact_or_tilt(base, sensor_cfg, max_roll=10.0, max_pitch=10.0)
        f_net = net.data.net_forces_w[:, sensor_cfg.body_ids[0]].norm(dim=-1)
        fm = selfs.data.force_matrix_w[0, 0].norm(dim=-1)
        top = int(fm.argmax())
        print(f"[check] substep {k}: env 0 (hand on pelvis) net {f_net[0]:.1f} N, self {fm.sum():.1f} N "
              f"(most from {others[top]}: {fm[top]:.1f} N), fall check {bool(new[0])}; env 1 (on its back) net "
              f"{f_net[1]:.1f} N, fall check (contact only) {bool(new_ground[1])}", flush=True)
        if k >= 2:
            worst["self_net"] = max(worst["self_net"], float(f_net[0]))
            worst["self_new"] |= bool(new[0])
            worst["ground_net"] = max(worst["ground_net"], float(f_net[1]))
            worst["ground_new"] &= bool(new_ground[1])
    ok = (worst["self_net"] > 1.0 and not worst["self_new"]) and (worst["ground_net"] > 1.0 and worst["ground_new"])
    print(f"[check] hand on pelvis: net up to {worst['self_net']:.1f} N (the old check: a fall), new check fell "
          f"{worst['self_new']}; pelvis on the ground: net up to {worst['ground_net']:.1f} N, new check fell "
          f"{worst['ground_new']} -> {'PASS' if ok else 'FAIL'}", flush=True)
    if worst["self_net"] <= 1.0:
        print("[check] the look posture did not press the hand on the pelvis: no self-contact to test", flush=True)
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
