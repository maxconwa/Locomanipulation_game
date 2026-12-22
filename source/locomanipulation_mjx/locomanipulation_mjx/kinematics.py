"""The upper body's kinematics in JAX: forward kinematics, the coupled 15-joint damped least squares, gravity torques and
the spheres' self-collision (main's mdp/arm_kinematics.py). The robot's constants are read off main's ArmKinematics,
built once at start (torch on the CPU); every function takes any fixed batch of q (N, 15): torso, left 7, right 7."""
import jax
import jax.numpy as jp
import numpy as np

from .maths import solve_spd
from .shared import CL_ASSETS, task


def main_kinematics(dtype=None):
    import torch
    return task("mdp/arm_kinematics").ArmKinematics(
        CL_ASSETS / "ros_assets/h1_2_magpie.urdf", CL_ASSETS / "curobo_assets/h1_2_magpie_curobo.yml",
        dtype=dtype or torch.float64)


def matrix_from_quat(q):
    w, x, y, z = jp.moveaxis(q, -1, 0)
    return jp.stack([jp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     jp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     jp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def quat_from_matrix(R):
    m = lambda i, j: R[..., i, j]  # noqa: E731
    root = lambda v: 0.5 * jp.sqrt(jp.maximum(1 + v, 0.0))  # noqa: E731
    w = root(m(0, 0) + m(1, 1) + m(2, 2))
    x = jp.copysign(root(m(0, 0) - m(1, 1) - m(2, 2)), m(2, 1) - m(1, 2))
    y = jp.copysign(root(-m(0, 0) + m(1, 1) - m(2, 2)), m(0, 2) - m(2, 0))
    z = jp.copysign(root(-m(0, 0) - m(1, 1) + m(2, 2)), m(1, 0) - m(0, 1))
    q = jp.stack([w, x, y, z], -1)
    return q / jp.linalg.norm(q, axis=-1, keepdims=True)


def rotation_error(goal, R):
    q = quat_from_matrix(goal @ jp.swapaxes(R, -1, -2))
    v = q[..., 1:]
    s = jp.linalg.norm(v, axis=-1, keepdims=True)
    return jp.where(s > 1e-9, v / jp.maximum(s, 1e-12) * 2.0 * jp.arctan2(s, q[..., :1]), 2.0 * v)


def mv(M, v):
    return (M @ v[..., None])[..., 0]


class Arms:
    def __init__(self, kin=None):
        kin = kin or main_kinematics()
        a = lambda name: np.asarray(getattr(kin, name).cpu(), dtype=np.float64)  # noqa: E731
        for name in ("torso_p", "torso_rot", "torso_axis", "torso_K", "torso_KK", "torso_com", "torso_mass", "offsets",
                     "rots", "axes", "K", "KK", "masses", "coms", "grasp_offset", "urdf_limits", "sphere_centre", "sphere_radius"):
            setattr(self, name, a(name))
        self.sphere_link, self.pairs = np.asarray(kin.sphere_link.cpu()), np.asarray(kin.pairs.cpu())
        self.reach = self.sphere_radius[self.pairs].sum(1) + 2 * kin.buffer

    def _c(self, name, like):
        return jp.asarray(getattr(self, name), like.dtype)

    def frames(self, q):
        """-> the torso's (p, R) and the arms' links' (N, 2, 7, 3), (N, 2, 7, 3, 3), pelvis frame."""
        c, n, eye = lambda x: self._c(x, q), q.shape[0], jp.eye(3, dtype=q.dtype)
        rot = lambda angle, K, KK: eye + jp.sin(angle)[..., None, None] * K + (1 - jp.cos(angle))[..., None, None] * KK  # noqa: E731
        Rt = c("torso_rot") @ rot(q[:, 0], c("torso_K"), c("torso_KK"))
        pt = jp.broadcast_to(c("torso_p"), (n, 3))
        local = c("rots") @ rot(q[:, 1:].reshape(n, 2, 7), c("K"), c("KK"))
        p, R, ps, Rs = jp.broadcast_to(pt[:, None], (n, 2, 3)), jp.broadcast_to(Rt[:, None], (n, 2, 3, 3)), [], []
        for k in range(7):
            p, R = p + mv(R, c("offsets")[:, k]), R @ local[:, :, k]
            ps.append(p)
            Rs.append(R)
        # XLA's GPU compiler (jaxlib 0.10.2, priority-fusion) gets the positions wrong, by up to 0.6 m, where it fuses this chain
        # into a concatenate of p and R's quaternion, as in wrists() and the solver's error: tests/gpu_solver.py
        return jax.lax.optimization_barrier(((pt, Rt), (jp.stack(ps, 2), jp.stack(Rs, 2))))

    def wrists(self, q):
        """(N, 2, 7) the wrists' poses."""
        _, (p, R) = self.frames(q)
        return jp.concatenate([p[:, :, 6], quat_from_matrix(R[:, :, 6])], -1)

    def jacobian(self, q, frames=None):
        """(N, 2, 6, 15) of the wrists' origins, [linear; angular]."""
        (pt, Rt), (p, R) = frames or self.frames(q)
        n, z, zt = q.shape[0], mv(R, self._c("axes", q)), mv(Rt, self._c("torso_axis", q))[:, None]
        arm = jp.swapaxes(jp.concatenate([jp.cross(z, p[:, :, 6:7] - p), z], -1), -1, -2)
        torso = jp.concatenate([jp.cross(zt, p[:, :, 6] - pt[:, None]), jp.broadcast_to(zt, (n, 2, 3))], -1)[..., None]
        none = jp.zeros((n, 6, 7), q.dtype)
        return jp.stack([jp.concatenate([torso[:, 0], arm[:, 0], none], -1), jp.concatenate([torso[:, 1], none, arm[:, 1]], -1)], 1)

    def solve_step(self, q, goal, Rg, low, high, damping, rot_weight, max_step, torso_weight, center):
        """One damped-least-squares step for both wrists, with the arm-compensated pull of the torso toward 0. low, high:
        (15,) or (N, 15)."""
        n = q.shape[0]
        low, high = jp.broadcast_to(low, q.shape), jp.broadcast_to(high, q.shape)
        frames = self.frames(q)
        p, R = frames[1][0][:, :, 6], frames[1][1][:, :, 6]
        w = jp.array([1, 1, 1, rot_weight, rot_weight, rot_weight], q.dtype)
        err = (jp.concatenate([goal[..., :3] - p, rotation_error(Rg, R)], -1) * w).reshape(n, 12)
        J2 = self.jacobian(q, frames) * w[:, None]
        J = J2.reshape(n, 12, 15)
        Jw = J * jp.ones(15, q.dtype).at[0].set(torso_weight)
        T = lambda x: jp.swapaxes(x, -1, -2)  # noqa: E731
        dq = mv(T(Jw), solve_spd(Jw @ T(J) + damping**2 * jp.eye(12, dtype=q.dtype), err))
        # move the torso toward 0 where the arms' free joints can undo it at the wrists
        d0 = jp.clip(-center * q[:, 0], -max_step, max_step)
        after = q + jp.clip(dq, -max_step, max_step)
        arms = lambda x: x[:, 1:].reshape(n, 2, 7)  # noqa: E731
        a, lo, hi = arms(after), arms(low), arms(high)
        free = (a > lo + 1e-3) & (a < hi - 1e-3)
        Ja = jp.stack([J2[:, 0, :, 1:8], J2[:, 1, :, 8:15]], 1) * free[:, :, None]
        v = J2[..., 0] * d0[:, None, None]
        dqa = -mv(T(Ja), solve_spd(Ja @ T(Ja) + 1e-6 * jp.eye(6, dtype=q.dtype), v))
        left, size = jp.linalg.norm(v + mv(Ja, dqa), axis=-1), jp.linalg.norm(v, axis=-1)
        rel = jp.where(size > 1e-6, left / jp.maximum(size, 1e-6), 0.0)
        room = jp.where(dqa >= 0, jp.maximum(hi - a, 0.0), jp.maximum(a - lo, 0.0))
        big = jp.abs(dqa)
        s_lim = jp.where(big > 1e-9, room / jp.maximum(big, 1e-9), 1.0).min(-1)
        s_step = jp.minimum(max_step / jp.maximum(big.max(-1), 1e-9), 1.0)
        can = jp.minimum(jp.clip(1 - rel / 0.05, 0, 1), jp.minimum(jp.clip(s_lim, 0, 1), s_step)).min(1)
        dq = dq + jp.concatenate([d0[:, None], dqa.reshape(n, 14)], -1) * can[:, None]
        return jp.maximum(jp.minimum(q + jp.clip(dq, -max_step, max_step), high), low)

    def solve(self, goal, q, low, high, iters, damping=0.05, rot_weight=0.5, max_step=0.2, torso_weight=0.1, center=0.3):
        """Joint angles that put the wrists at goal (N, 2, 7), from q, inside [low, high]."""
        Rg = matrix_from_quat(goal[..., 3:])
        step = lambda q, _: (self.solve_step(q, goal, Rg, low, high, damping, rot_weight, max_step, torso_weight, center), None)  # noqa: E731
        return jax.lax.scan(step, q, None, length=iters)[0]

    def gravity_torques(self, q, gravity_b):
        """(N, 15) the torque gravity (N, 3; m/s^2, pelvis frame) puts on each joint, from the URDF's masses."""
        (pt, Rt), (p, R) = self.frames(q)
        c = lambda x: self._c(x, q)  # noqa: E731
        z, m = mv(R, c("axes")), c("masses")[..., None]
        mc = m * (p + mv(R, c("coms")))
        out = lambda x, axis: jp.flip(jp.cumsum(jp.flip(x, axis), axis), axis)  # noqa: E731
        lever = out(mc, 2) - out(m, 1) * p
        arms = (z * jp.cross(lever, gravity_b[:, None, None])).sum(-1)
        lever_t = (c("torso_mass") * (pt + mv(Rt, c("torso_com"))) + mc.sum((1, 2))
                   - (c("torso_mass") + m.sum()) * pt)
        torso = (mv(Rt, c("torso_axis")) * jp.cross(lever_t, gravity_b)).sum(-1, keepdims=True)
        return jp.concatenate([torso, arms.reshape(q.shape[0], 14)], 1)

    def collides(self, q):
        """(N,) any checked pair of spheres overlaps."""
        (pt, Rt), (p, R) = self.frames(q)
        n = q.shape[0]
        ps = jp.concatenate([jp.zeros((n, 1, 3), q.dtype), pt[:, None], p.reshape(n, 14, 3)], 1)
        Rs = jp.concatenate([jp.broadcast_to(jp.eye(3, dtype=q.dtype), (n, 1, 3, 3)), Rt[:, None], R.reshape(n, 14, 3, 3)], 1)
        c = ps[:, self.sphere_link] + mv(Rs[:, self.sphere_link], self._c("sphere_centre", q))
        d = c[:, self.pairs[:, 0]] - c[:, self.pairs[:, 1]]
        return (jp.square(d).sum(-1) < jp.asarray(self.reach, q.dtype) ** 2).any(1)

    def solve_best(self, goal, starts, low, high, iters, damping=0.05, rot_weight=0.5):
        """starts (S, N, 15): the solution of least pose error (plus 1e-3 |torso|) over the starts, the earliest on a
        tie."""
        s, n = starts.shape[:2]
        goals = jp.tile(goal, (s, 1, 1))
        q = self.solve(goals, starts.reshape(s * n, 15), low, high, iters, damping, rot_weight)
        pos, rot = self.miss(q, goals)
        best = ((pos + rot_weight * rot).sum(1) + 1e-3 * jp.abs(q[:, 0])).reshape(s, n).argmin(0)
        return q.reshape(s, n, 15)[best, jp.arange(n)]

    def miss(self, q, goal):
        """(N, 2), (N, 2): the wrists' position (m) and rotation (rad) errors at q."""
        _, (p, R) = self.frames(q)
        return (jp.linalg.norm(p[:, :, 6] - goal[..., :3], axis=-1),
                jp.linalg.norm(rotation_error(matrix_from_quat(goal[..., 3:]), R[:, :, 6]), axis=-1))

    def jacobian_at(self, q, offset):
        """jacobian()'s linear rows at a point of each wrist link: offset (2, 3), the link's frame."""
        frames = self.frames(q)
        J, r = self.jacobian(q, frames), mv(frames[1][1][:, :, 6], jp.asarray(offset, q.dtype))
        lin = J[:, :, :3] + jp.cross(jp.swapaxes(J[:, :, 3:], -1, -2), r[:, :, None]).swapaxes(-1, -2)
        return jp.concatenate([lin, J[:, :, 3:]], 2)


def wrist_link_com() -> np.ndarray:
    """(2, 3) the wrist_yaw_links' own centres of mass in the URDF (without the gripper): where PhysX's Jacobian has its
    linear rows, and so the base controller's."""
    import xml.etree.ElementTree as ET
    root = ET.parse(CL_ASSETS / "ros_assets/h1_2_magpie.urdf").getroot()
    return np.array([[float(v) for v in root.find(f"link[@name='{a}_wrist_yaw_link']/inertial/origin").get("xyz").split()]
                     for a in ("left", "right")])
