"""Check the fall check (mdp.pelvis_contact_or_tilt) in Isaac: the robot's own hand pressed on its pelvis is not a fall;
the pelvis on something else is, and so is lying on its back.

    python scripts/check_fall_self_contact.py [--task LocoManip-Marl-Skills-v0] [--colliders full|old]

Env 0: standing, its upper body driven by the PD to the joint solution of GOLEM's look goal (left_only-3 goal 6: both
pinch points at about (0.12, +-0.21, -0.03) in the pelvis frame), which puts the hands on the pelvis. Env 1: dropped
on its back with a block under the pelvis (on flat ground the torso and the hips keep the pelvis off it, and the tilt
limits alone catch the fall: env 1 is judged by them too, every substep). 2 s of physics; each substep the fall check's contact branch (tilt limits off) is judged
on the substeps where only the robot's own links touch the pelvis (must not fire) and where only the world does (must
fire). Exit 0 on PASS.
"""

import argparse
import sys

import importlib.util
if importlib.util.find_spec("isaaclab_newton"):
    raise SystemExit("not ported to Isaac Lab 3.x yet: run it under 2.3 (env_isaaclab)")
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="LocoManip-Marl-Skills-v0")
parser.add_argument("--colliders", default="full", choices=["full", "old"])
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import math  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import locomanipulation_game.tasks  # noqa: E402, F401
from locomanipulation_game.assets.h1_2 import COLLISION_LINK_NAMES, UPPER_JOINT_NAMES  # noqa: E402
from locomanipulation_game.tasks.locomanip_marl import mdp  # noqa: E402

# GOLEM's look goal (skill_goals.npz, left_only-3 goal 6): per arm the pinch point and grasp-frame quaternion (w first)
# in the pelvis frame
BLOCK = (0.10, 0.10, 0.20)  # m
LOOK = [[0.115, 0.21, -0.025, 0.958, 0.034, 0.253, -0.127], [0.115, -0.209, -0.025, 0.958, -0.033, 0.253, 0.127]]


def main() -> int:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=2)
    env_cfg.events.prepose.params["prob"] = 0.0
    env_cfg.colliders = args_cli.colliders
    # under the pelvis of the robot on its back: lying on flat ground, the torso and the hips keep the pelvis off it
    env_cfg.scene.block = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Block", init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, BLOCK[2] / 2)),
        spawn=sim_utils.CuboidCfg(size=BLOCK, rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                                  collision_props=sim_utils.CollisionPropertiesCfg()))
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
    start = arm._default_arm_q.reshape(-1, 15)[:1].to(dev, kin.dtype)
    upper_q, _ = kin.solve_best(wrist, torch.stack([start]), arm._solve_low, arm._solve_high, iters=200,
                                damping=arm.cfg.solve_damping, rot_weight=arm.cfg.solve_rot_weight)
    upper_ids = robot.find_joints(UPPER_JOINT_NAMES, preserve_order=True)[0]

    root = robot.data.default_root_state.clone()
    root[:, :3] += base.scene.env_origins
    # env 1 on its back: pitched -90 deg about y, dropped onto the block
    root[1, 3:7] = quat_from_euler_xyz(torch.tensor([0.0], device=dev), torch.tensor([-math.pi / 2], device=dev),
                                       torch.tensor([0.0], device=dev))[0]
    root[1, 2] = base.scene.env_origins[1, 2] + BLOCK[2] + 0.15
    block = base.scene["block"].data.default_root_state[:, :7].clone()
    block[:, :3] += base.scene.env_origins  # the terrain's origins, not the ones the scene spawned it at
    base.scene["block"].write_root_pose_to_sim(block)
    default = robot.data.default_joint_pos.clone()
    target = default.clone()
    target[0, upper_ids] = upper_q[0].to(target.dtype)  # env 0's arms driven to the look posture by the PD
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(default, torch.zeros_like(default))
    sensor_cfg = SceneEntityCfg("contact_forces", body_names="pelvis")
    sensor_cfg.resolve(base.scene)
    net = base.scene.sensors["contact_forces"]
    selfs = base.scene.sensors["self_contact_pelvis"]
    others = COLLISION_LINK_NAMES[1:]
    # per case: the steps that show it, and the steps the fall check judges wrongly
    seen = {"self": 0, "self_wrong": 0, "ground": 0, "ground_wrong": 0, "tilt_missed": 0}
    links = {}
    for k in range(400):  # 2 s at 200 Hz
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        base.sim.step(render=False)
        base.scene.update(base.physics_dt)
        # the contact branch alone (tilt limits off)
        fell = mdp.pelvis_contact_or_tilt(base, sensor_cfg, max_roll=10.0, max_pitch=10.0)
        limits = env_cfg.terminations.fell.params
        lying = mdp.pelvis_contact_or_tilt(base, sensor_cfg, max_roll=limits["max_roll"], max_pitch=limits["max_pitch"])
        seen["tilt_missed"] += int(not lying[1])
        f_net = net.data.net_forces_w[:, sensor_cfg.body_ids[0]]
        fm = selfs.data.force_matrix_w[:, 0]  # (2, M, 3)
        ext = (f_net - fm.sum(dim=1)).norm(dim=-1)
        self_n = fm.norm(dim=-1)
        for e in range(2):
            if self_n[e].max() > 1.0 and ext[e] < 0.5:  # touched by its own link only
                seen["self"] += 1
                seen["self_wrong"] += int(fell[e])
                name = others[int(self_n[e].argmax())]
                links[name] = links.get(name, 0) + 1
            elif ext[e] > 2.0 and self_n[e].max() < 0.5:  # touched by the world only
                seen["ground"] += 1
                seen["ground_wrong"] += int(not fell[e])
        if k % 50 == 0:
            print(f"[check] substep {k}: net {f_net.norm(dim=-1).tolist()} N, self {self_n.sum(dim=1).tolist()} N, "
                  f"ext {ext.tolist()} N, fall check (contact branch) {fell.tolist()}", flush=True)
    ok = seen["self"] > 0 and seen["ground"] > 0 and seen["self_wrong"] == 0 and seen["ground_wrong"] == 0
    ok = ok and seen["tilt_missed"] == 0
    print(f"[check] self-contact only: {seen['self']} env-steps (links {links}), judged a fall {seen['self_wrong']}; "
          f"ground only: {seen['ground']} env-steps, missed {seen['ground_wrong']}; "
          f"on its back: missed {seen['tilt_missed']} -> {'PASS' if ok else 'FAIL'}",
          flush=True)
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
