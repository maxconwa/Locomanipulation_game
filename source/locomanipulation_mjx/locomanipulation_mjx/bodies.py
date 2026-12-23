"""Every link's pose and velocity from (qpos, qvel), batched. MuJoCo's own are one physics step old after a step (it computes
them first, then integrates), and a reset would need another forward pass.

Isaac Lab's conventions, which main's terms read: positions and orientations of the link frames, linear velocities of the
centres of mass (body_lin_vel_w and root_lin_vel_b alike), angular velocities in the world."""
import dataclasses
from typing import Any

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from .maths import quat_apply, quat_mul


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class Links:
    pos: Any    # (N, B, 3)
    quat: Any
    vel: Any    # of the centre of mass
    omega: Any


class Bodies:
    """The links in `names`, in that order; the first joint is the free pelvis, the rest hinges, one per body at most."""

    def __init__(self, m: mujoco.MjModel, names: list[str]):
        self.names, self.ids, self.chain = names, [m.body(n).id for n in names], []
        need = set()
        for b in self.ids:
            while b and b not in need:
                need.add(b)
                b = m.body_parentid[b]
        for b in sorted(need):  # parents come first in MuJoCo's order
            j = m.body_jntadr[b]
            free = j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            assert m.body_jntnum[b] <= 1 and (j < 0 or free or np.allclose(m.jnt_pos[j], 0)), m.body(b).name
            hinge = None if j < 0 or free else (m.jnt_axis[j].copy(), int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]))
            self.chain.append((b, int(m.body_parentid[b]), m.body_pos[b].copy(), m.body_quat[b].copy(), free, hinge))
        self.com = np.array([m.body_ipos[b] for b in self.ids])

    def __call__(self, qpos, qvel, com=None) -> Links:
        """com: (N, B, 3) the links' centres of mass in their frames where an env's differ (a payload); None: nominal."""
        out, t = {}, qpos.dtype
        for b, parent, pos, quat, free, hinge in self.chain:
            if free:  # MuJoCo's free joint: linear velocity in the world, angular in the body
                q = qpos[:, 3:7]
                out[b] = (qpos[:, :3], q, qvel[:, :3], quat_apply(q, qvel[:, 3:6]))
                continue
            p0, q0, v0, w0 = out[parent]
            r = quat_apply(q0, jp.asarray(pos, t))
            p, q, v, w = p0 + r, quat_mul(q0, jp.broadcast_to(jp.asarray(quat, t), q0.shape)), v0 + jp.cross(w0, r), w0
            if hinge:
                axis, qa, da = hinge
                h = 0.5 * qpos[:, qa:qa + 1]
                w = w + quat_apply(q, jp.asarray(axis, t)) * qvel[:, da:da + 1]
                q = quat_mul(q, jp.concatenate([jp.cos(h), jp.sin(h) * jp.asarray(axis, t)], -1))
            out[b] = (p, q, v, w)
        pos, quat, vel, omega = (jp.stack([out[b][i] for b in self.ids], 1) for i in range(4))
        lever = quat_apply(quat, jp.asarray(self.com, t) if com is None else com)
        return Links(pos, quat, vel + jp.cross(omega, lever), omega)
