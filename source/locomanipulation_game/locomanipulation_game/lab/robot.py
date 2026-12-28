"""What our task asks of the simulator beside the state (view.py), with 2.3's meaning under both versions.

Everything is read from the running simulation, not from a config. Joints and links are in the asset's own order: under 3.x
ask for 2.3's with ArticulationCfg.joint_ordering / body_ordering (names() to compare)."""
import torch

from .math import quat_apply_inverse
from .view import data, is_new, quat_from_lab, quat_to_lab


def names(asset) -> dict:
    return {"joints": list(asset.joint_names), "links": list(asset.body_names)}


# ------------------------------------------------------------------ kinematics and inertia

def jacobians(asset):
    """(N, links, 6, 6 + joints) at each link's CENTRE OF MASS, world frame: 2.3's PhysX view's. 3.x offers the link's
    origin too (body_link_jacobian_w): not this one."""
    return asset.data.body_com_jacobian_w.torch if is_new(asset.data) else asset.root_physx_view.get_jacobians()


def joint_inertia(asset):
    """(N, joints) the diagonal of the generalized mass matrix WITHOUT the armature, as 2.3's PhysX gives it; 3.x's
    mass_matrix has it on the diagonal."""
    if is_new(asset.data):
        full = asset.data.mass_matrix.torch.diagonal(dim1=1, dim2=2)
        return full[:, full.shape[1] - asset.num_joints:] - asset.data.joint_armature.torch
    full = asset.root_physx_view.get_generalized_mass_matrices().to(asset.device).diagonal(dim1=1, dim2=2)
    return full[:, full.shape[1] - asset.num_joints:]


# ------------------------------------------------------------------ masses

def body_props(asset) -> dict:
    """Copies on the CPU: mass (N, links), com (N, links, 7: position, quaternion w, x, y, z, in the link's frame), inertia (N, links, 9)."""
    if is_new(asset.data):
        d = asset.data
        mass, com, inertia = d.body_mass.torch, d.body_com_pose_b.torch, d.body_inertia.torch
    else:
        v = asset.root_physx_view
        mass, com, inertia = v.get_masses(), v.get_coms(), v.get_inertias()  # PhysX's own quaternions are x, y, z, w too
    com = com.detach().cpu().clone()
    com[..., 3:7] = quat_from_lab(com[..., 3:7])
    return {"mass": mass.detach().cpu().clone(), "com": com, "inertia": inertia.detach().cpu().clone()}


def write_body_props(asset, props: dict, env_ids=None):
    """body_props' tensors of every env, written for env_ids (None: all). The inertia as given: it doesn't follow the mass by itself."""
    ids = torch.arange(props["mass"].shape[0]) if env_ids is None else torch.as_tensor(env_ids).cpu()
    com = props["com"].clone()
    com[..., 3:7] = quat_to_lab(com[..., 3:7])
    if is_new(asset.data):
        at = lambda x: x[ids].to(asset.device)  # noqa: E731
        here = ids.to(asset.device)
        asset.set_masses_index(masses=at(props["mass"]), env_ids=here)
        asset.set_coms_index(coms=at(com), env_ids=here)
        asset.set_inertias_index(inertias=at(props["inertia"]), env_ids=here)
    else:
        v = asset.root_physx_view
        v.set_masses(props["mass"], ids)
        v.set_coms(com, ids)
        v.set_inertias(props["inertia"], ids)


# ------------------------------------------------------------------ forces from outside

def set_wrench(asset, forces, torques, body_ids, positions=None, is_global=False):
    """Every env: the force and torque on body_ids until the next call for the SAME body_ids; the other links keep theirs, as 2.3's
    permanent_wrench_composer has it. 3.x's "set" clears every link first: there all callers' wrenches are kept and written together.
    positions: offsets from the centre of mass, in the link's frame."""
    composer = asset.permanent_wrench_composer
    if not is_new(asset.data):
        composer.set_forces_and_torques(forces=forces, torques=torques, positions=positions,
                                        body_ids=torch.as_tensor(body_ids, device=asset.device), is_global=is_global)
        return
    parts = asset.__dict__.setdefault("_lmg_wrenches", {})
    key = tuple(int(b) for b in body_ids)
    if any(set(key) & set(other) for other in parts if other != key):
        raise ValueError(f"set_wrench: links {key} overlap another caller's ({list(parts)}): 2.3 would replace that wrench, here they'd add")
    parts[key] = dict(forces=forces, torques=torques, positions=positions, is_global=is_global)
    composer.reset()
    for ids, part in parts.items():
        composer.add_forces_and_torques_index(body_ids=torch.tensor(ids, dtype=torch.int32, device=asset.device), **part)


# ------------------------------------------------------------------ the torso's IMU

def imu_reading(env):
    """(quaternion w, x, y, z of imu_link in the world, angular velocity in imu_link's frame), exact. 3.x's Imu has no
    orientation any more: both come from the robot's link there."""
    imu = env.scene["imu"].data
    if not is_new(imu):
        return imu.quat_w, imu.ang_vel_b
    robot = env.scene["robot"]
    i, d = robot.body_names.index("imu_link"), data(robot)
    quat = d.body_link_quat_w[:, i]
    return quat, quat_apply_inverse(quat, d.body_link_ang_vel_w[:, i])


def refresh_after_reset(env, env_ids):
    """After a reset's writes: the links' poses and the IMU show the new state before the first observation, without a
    physics step and without the actuator models' (locomanip_marl_env._refresh_sensors_after_reset has the why)."""
    env.sim.forward()
    imu = env.scene["imu"]
    if is_new(imu.data):
        return  # imu_reading takes the link's pose, which forward() has renewed
    d = imu.data  # recomputes the reset envs from the refreshed view and stores their velocity
    d.lin_acc_b[env_ids] = quat_apply_inverse(d.quat_w[env_ids], imu._gravity_bias_w[env_ids])
    d.ang_acc_b[env_ids] = 0.0
