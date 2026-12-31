"""What our task asks of Isaac Lab 3.1+ beside the state view (view.py): kinematics, inertia, masses, wrenches, and IMU.

Everything is read from the running simulation, not from a config."""
import torch

from .math import quat_apply_inverse
from .view import data, quat_from_lab, quat_to_lab


def names(asset) -> dict:
    return {"joints": list(asset.joint_names), "links": list(asset.body_names)}


# ------------------------------------------------------------------ kinematics and inertia

def jacobians(asset):
    """(N, links, 6, 6 + joints) at each link's CENTRE OF MASS, world frame."""
    return asset.data.body_com_jacobian_w.torch


def joint_inertia(asset):
    """(N, joints) the diagonal of the generalized mass matrix WITHOUT the armature."""
    full = asset.data.mass_matrix.torch.diagonal(dim1=1, dim2=2)
    return full[:, full.shape[1] - asset.num_joints:] - asset.data.joint_armature.torch


# ------------------------------------------------------------------ masses

def body_props(asset) -> dict:
    """Copies on the CPU: mass (N, links), com (N, links, 7: position, quaternion w, x, y, z, in the link's frame), inertia (N, links, 9)."""
    d = asset.data
    mass, com, inertia = d.body_mass.torch, d.body_com_pose_b.torch, d.body_inertia.torch
    com = com.detach().cpu().clone()
    com[..., 3:7] = quat_from_lab(com[..., 3:7])
    return {"mass": mass.detach().cpu().clone(), "com": com, "inertia": inertia.detach().cpu().clone()}


def write_body_props(asset, props: dict, env_ids=None):
    """body_props' tensors of every env, written for env_ids (None: all). The inertia as given: it doesn't follow the mass by itself."""
    ids = torch.arange(props["mass"].shape[0]) if env_ids is None else torch.as_tensor(env_ids).cpu()
    com = props["com"].clone()
    com[..., 3:7] = quat_to_lab(com[..., 3:7])
    at = lambda x: x[ids].to(asset.device)  # noqa: E731
    here = ids.to(asset.device)
    asset.set_masses_index(masses=at(props["mass"]), env_ids=here)
    asset.set_coms_index(coms=at(com), env_ids=here)
    asset.set_inertias_index(inertias=at(props["inertia"]), env_ids=here)


# ------------------------------------------------------------------ forces from outside

def set_wrench(asset, forces, torques, body_ids, positions=None, is_global=False):
    """Every env: the force and torque on body_ids until the next call for the SAME body_ids; all callers' wrenches are
    kept and written together since Isaac Lab 3.1+'s composer resets all links on set.
    positions: offsets from the centre of mass, in the link's frame."""
    composer = asset.permanent_wrench_composer
    parts = asset.__dict__.setdefault("_lmg_wrenches", {})
    key = tuple(int(b) for b in body_ids)
    if any(set(key) & set(other) for other in parts if other != key):
        raise ValueError(f"set_wrench: links {key} overlap another caller's ({list(parts)})")
    parts[key] = dict(forces=forces, torques=torques, positions=positions, is_global=is_global)
    composer.reset()
    for ids, part in parts.items():
        composer.add_forces_and_torques_index(body_ids=torch.tensor(ids, dtype=torch.int32, device=asset.device), **part)


# ------------------------------------------------------------------ the torso's IMU

def imu_reading(env):
    """(quaternion w, x, y, z of imu_link in the world, angular velocity in imu_link's frame), exact."""
    robot = env.scene["robot"]
    i, d = robot.body_names.index("imu_link"), data(robot)
    quat = d.body_link_quat_w[:, i]
    return quat, quat_apply_inverse(quat, d.body_link_ang_vel_w[:, i])


def refresh_after_reset(env, env_ids):
    """After a reset's writes: refresh link poses before the first observation without stepping physics."""
    env.sim.forward()
