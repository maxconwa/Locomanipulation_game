"""Mirror H1-2 clips left-right about the robot's sagittal (x-z) plane.

The joint map is derived from the model, not written by hand: each joint pairs
with the joint of the same name with left_/right_ swapped (itself if neither),
and its sign is +1 when the partner's world axis at the zero pose equals the
reflected axis negated, -1 when it equals the reflected axis. A reflection M
turns a rotation by q about axis a into a rotation by -q about M a.
"""

import mujoco
import numpy as np

M = np.diag([1.0, -1.0, 1.0])


def partner_name(name):
    """Return the joint or body name with left_ and right_ swapped."""
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def mirror_map(h12):
    """Return (partner index (27,), sign (27,)) over the model's joints.

    Mirrored joint i takes sign[i] * q[partner[i]]. Raises ValueError when a
    joint's partner axis is not the reflection of its own (an asymmetric model).
    """
    m, d = h12.model, h12.data
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    axes = {}
    for name in h12.joint_names:
        j = m.joint(name).id
        body = m.jnt_bodyid[j]
        axes[name] = d.xmat[body].reshape(3, 3) @ m.jnt_axis[j]
    partner = h12.joint_index([partner_name(n) for n in h12.joint_names])
    sign = np.empty(len(h12.joint_names))
    for i, name in enumerate(h12.joint_names):
        reflected = M @ axes[name]
        other = axes[h12.joint_names[partner[i]]]
        if np.allclose(other, reflected, atol=1e-4):
            sign[i] = -1.0
        elif np.allclose(other, -reflected, atol=1e-4):
            sign[i] = 1.0
        else:
            raise ValueError(f"{name}: partner axis {other} is not +-{reflected}")
    return partner, sign


def mirror_clip(clip, h12, mapping=None):
    """Return the clip mirrored about the world x-z plane (joints in the clip's own order)."""
    partner, sign = mapping if mapping is not None else mirror_map(h12)
    q = h12.to_model_order(clip)
    q_m = q[:, partner] * sign
    out = dict(clip)
    out["root_pos"] = clip["root_pos"] * np.array([1.0, -1.0, 1.0])
    # R' = M R M for a wxyz quaternion: (w, x, y, z) -> (w, -x, y, -z).
    out["root_quat"] = clip["root_quat"] * np.array([1.0, -1.0, 1.0, -1.0])
    out["joint_pos"] = q_m[:, h12.joint_index(clip["joint_names"])]
    return out
