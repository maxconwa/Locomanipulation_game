"""Crouched starts: a share of the resets begin in a level-pelvis crouch, so the legs learn to balance in, hold and rise
from crouched stances (a crouch the policy never visits costs it falls: forced 6-8 cm deep, PaperOOR_s42 at 20k fell in
39-97% of the envs).

crouch_reset (a reset event after prepose_reset) takes a share (prob) of the reset envs that the pre-pose did not take
(their gantry and hand-over stay as they are): the knees bent 2c, the hip and ankle pitches -c each from the default
pose, c ~ U(depth_range) rad, so the pelvis stays level and the soles flat (hip + knee + ankle pitch unchanged), the
pelvis placed so the lowest sole corner is clearance above the ground. With the H1-2's 0.4 m thigh and shin, c = 0.5
lowers the pelvis about 0.22 m. The reset's x, y, yaw, joint noise and velocities are kept; the base is set upright.

What follows is any reset's: the legs' targets start at the measured (crouched) pose, so the robot holds the crouch
until the policy acts, and the arm goal is drawn on the crouched pelvis (lower in the world).
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_from_euler_xyz

from .prepose import SOLE_BOX

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

__all__ = ["crouch_reset"]


def crouch_reset(env: ManagerBasedEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg, prob: float,
                 depth_range: tuple[float, float], feet_body_names: list[str], clearance: float = 0.003):
    """The module docstring's reset."""
    robot, dev = env.scene[asset_cfg.name], env.device
    env_ids = torch.as_tensor(env_ids, device=dev)
    prepose = getattr(env, "_prepose", None)
    free = env_ids if prepose is None else env_ids[~prepose.active[env_ids]]
    crouched = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
    ids = free[torch.rand(len(free), device=dev) < prob]
    env.crouch_started = getattr(env, "crouch_started", torch.zeros(env.num_envs, dtype=torch.bool, device=dev))
    env.crouch_started[env_ids] = False
    if len(ids) == 0 or robot.is_fixed_base:
        return
    m = len(ids)
    c = depth_range[0] + (depth_range[1] - depth_range[0]) * torch.rand(m, 1, device=dev)
    q = robot.data.joint_pos[ids].clone()
    default = robot.data.default_joint_pos[ids]
    for pattern, k in ((".*_hip_pitch_joint", -1.0), (".*_knee_joint", 2.0), (".*_ankle_pitch_joint", -1.0)):
        joint_ids = robot.find_joints(pattern, preserve_order=True)[0]
        q[:, joint_ids] = default[:, joint_ids] + k * c
    limits = robot.data.soft_joint_pos_limits[ids]
    q = torch.maximum(torch.minimum(q, limits[..., 1]), limits[..., 0])
    robot.write_joint_state_to_sim(q, robot.data.joint_vel[ids].clone(), env_ids=ids)

    pose = robot.data.root_link_pose_w[ids].clone()
    _, _, yaw = euler_xyz_from_quat(pose[:, 3:7])
    zero = torch.zeros(m, device=dev)
    pose[:, 3:7] = quat_from_euler_xyz(zero, zero, yaw)
    robot.write_root_pose_to_sim(pose, env_ids=ids)
    env.sim.forward()  # the links' poses for the new joints and base
    pose[:, 2] += env.scene.env_origins[ids, 2] + clearance - _lowest_sole(robot, ids, feet_body_names)
    robot.write_root_pose_to_sim(pose, env_ids=ids)
    crouched[ids] = True
    env.crouch_started |= crouched


def _lowest_sole(robot, ids: torch.Tensor, feet_body_names: list[str]) -> torch.Tensor:
    """The lowest corner of either sole (prepose.SOLE_BOX), world z, per env of ids."""
    feet = robot.find_bodies(feet_body_names, preserve_order=True)[0]
    (x0, x1), (y0, y1), z = SOLE_BOX
    corners = torch.tensor([[x, y, z] for x in (x0, x1) for y in (y0, y1)], device=ids.device)
    pos = robot.data.body_link_pos_w[ids][:, feet]
    quat = robot.data.body_link_quat_w[ids][:, feet]
    cs = corners.view(1, 1, 4, 3).expand(len(ids), len(feet), 4, 3)
    qs = quat.unsqueeze(2).expand(-1, -1, 4, -1)
    world = pos.unsqueeze(2) + quat_apply(qs.reshape(-1, 4), cs.reshape(-1, 3)).view(cs.shape)
    return world[..., 2].amin(dim=(1, 2))
