"""The upper body's kinematics (torso + both arms) in the pelvis frame from the robot's URDF, batched in torch:
forward kinematics, wrist Jacobians, damped-least-squares IK (coupled 15-DoF with torso or 14-DoF with fixed torso),
gravity torques, unified pose proposals, and self-collision by cuRobo's spheres.

Plain torch (no Isaac Lab), so the MuJoCo plant and the deploy can run the same code. Quaternions are w, x, y, z.
Upper-body configurations `q` may be either `(N, 15)` (`[torso_joint, left_7, right_7]`) or `(N, 2, 7)` (legacy 14-DoF
with torso fixed at `torso_q`). Spheres and their ignore lists come from CL_Assets'
curobo_assets/h1_2_magpie_curobo.yml (the Magpie gripper is the wrist_yaw_link's spheres); two spheres collide when
their centres are closer than their radii plus twice the buffer.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import yaml


def _rpy(r: float, p: float, y: float) -> torch.Tensor:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return torch.tensor([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                         [-sp, cp * sr, cp * cr]], dtype=torch.float64)


def _axis_rotation(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) rotations about the unit axis (3,) by angle (...)."""
    x, y, z = axis.tolist()
    c, s = torch.cos(angle), torch.sin(angle)
    t = 1.0 - c
    rows = [[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c]]
    return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)


def quat_from_matrix(R: torch.Tensor) -> torch.Tensor:
    """(..., 4) w x y z, w >= 0, of rotation matrices (..., 3, 3)."""
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    w = 0.5 * torch.sqrt((1 + m00 + m11 + m22).clamp(min=0))
    x = 0.5 * torch.sqrt((1 + m00 - m11 - m22).clamp(min=0)).copysign(R[..., 2, 1] - R[..., 1, 2])
    y = 0.5 * torch.sqrt((1 - m00 + m11 - m22).clamp(min=0)).copysign(R[..., 0, 2] - R[..., 2, 0])
    z = 0.5 * torch.sqrt((1 - m00 - m11 + m22).clamp(min=0)).copysign(R[..., 1, 0] - R[..., 0, 1])
    q = torch.stack([w, x, y, z], dim=-1)
    return q / q.norm(dim=-1, keepdim=True)


def matrix_from_quat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def rotation_error(R_goal: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """(..., 3) axis-angle of R_goal R^T (the rotation that takes R to R_goal, world/pelvis-frame)."""
    q = quat_from_matrix(R_goal @ R.transpose(-1, -2))
    v = q[..., 1:]
    s = v.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(s, q[..., :1])
    return torch.where(s > 1e-9, v / s.clamp(min=1e-12) * angle, 2.0 * v)


class ArmKinematics:
    """Both arms of the URDF's robot from the pelvis: fk, jacobian, solve, collides (module doc)."""

    ARMS = ("left", "right")
    JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")

    def __init__(self, urdf: str | Path, curobo_yml: str | Path, device: str = "cpu", torso_q: float = 0.0,
                 dtype: torch.dtype = torch.float32):
        self.device, self.dtype = device, dtype
        root = ET.parse(str(urdf)).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}

        def origin(name):
            o = joints[name].find("origin")
            xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
            axis = torch.tensor([float(v) for v in joints[name].find("axis").get("xyz").split()], dtype=torch.float64)
            return torch.tensor(xyz, dtype=torch.float64), _rpy(*rpy), axis / axis.norm()

        # the torso joint in the pelvis frame (dynamic for 15-DoF q; default torso_q for legacy 14-DoF q)
        p, R, axis = origin("torso_joint")
        self._default_torso_q = float(torso_q)
        self.torso_p = p.to(device, dtype)
        self.torso_rot = R.to(device, dtype)
        self.torso_axis = axis.to(device, dtype)
        K_t = torch.zeros(3, 3, dtype=torch.float64)
        K_t[0, 1], K_t[0, 2], K_t[1, 2] = -axis[2], axis[1], -axis[0]
        K_t[1, 0], K_t[2, 0], K_t[2, 1] = axis[2], -axis[1], axis[0]
        self.torso_K = K_t.to(device, dtype)
        self.torso_KK = (K_t @ K_t).to(device, dtype)
        self.torso_R = (R @ _axis_rotation(axis, torch.tensor(torso_q, dtype=torch.float64))).to(device, dtype)
        # per-joint URDF limits in [torso, left_7, right_7] order: (15, 2)
        joint_order = ["torso_joint"] + [f"{arm}_{j}_joint" for arm in self.ARMS for j in self.JOINTS]
        urdf_lim = []
        for jn in joint_order:
            lim = joints[jn].find("limit")
            urdf_lim.append([float(lim.get("lower")), float(lim.get("upper"))])
        self.urdf_limits = torch.tensor(urdf_lim, device=device, dtype=dtype)
        # per arm and joint: the joint origin in its parent link, its fixed rotation, its axis, and the axis's cross
        # product matrix K and K^2 (Rodrigues: R(a) = I + sin(a) K + (1 - cos(a)) K^2); (2, 7, ...)
        o = [[origin(f"{arm}_{j}_joint") for j in self.JOINTS] for arm in self.ARMS]
        self.offsets = torch.stack([torch.stack([x[0] for x in arm]) for arm in o]).to(device, dtype)
        self.rots = torch.stack([torch.stack([x[1] for x in arm]) for arm in o]).to(device, dtype)
        axes = torch.stack([torch.stack([x[2] for x in arm]) for arm in o])
        K = torch.zeros(2, 7, 3, 3, dtype=torch.float64)
        K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -axes[..., 2], axes[..., 1], -axes[..., 0]
        K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = axes[..., 2], -axes[..., 1], axes[..., 0]
        self.axes, self.K, self.KK = axes.to(device, dtype), K.to(device, dtype), (K @ K).to(device, dtype)
        # per arm link its mass and centre of mass (in the link), for gravity_torques; the wrist_yaw_link's with
        # everything fixed beyond it (the gripper, its own joints at 0) lumped in, and torso_link with fixed non-arm
        # children (head camera, IMU, lidar) lumped in
        inertial = {}
        for link in root.findall("link"):
            m, o = link.find("inertial/mass"), link.find("inertial/origin")
            com = [float(v) for v in o.get("xyz", "0 0 0").split()] if o is not None else [0.0, 0.0, 0.0]
            inertial[link.get("name")] = (float(m.get("value")) if m is not None else 0.0, torch.tensor(com, dtype=torch.float64))
        children = {}
        for j in joints.values():
            children.setdefault(j.find("parent").get("link"), []).append(j)
        arm_root_joints = {f"{arm}_{self.JOINTS[0]}_joint" for arm in self.ARMS}
        t_mass, t_com = inertial["torso_link"]
        tm_sum, tmc_sum = torch.tensor(t_mass, dtype=torch.float64), t_mass * t_com
        stack = [("torso_link", torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64))]
        while stack:
            parent, pt, Rt = stack.pop()
            for j in children.get(parent, []):
                if j.get("name") in arm_root_joints:
                    continue
                o = j.find("origin")
                xyz = torch.tensor([float(v) for v in o.get("xyz", "0 0 0").split()], dtype=torch.float64) if o is not None else torch.zeros(3, dtype=torch.float64)
                rpy = [float(v) for v in o.get("rpy", "0 0 0").split()] if o is not None else [0.0, 0.0, 0.0]
                child = j.find("child").get("link")
                pc, Rc = pt + Rt @ xyz, Rt @ _rpy(*rpy)
                mass, com = inertial.get(child, (0.0, torch.zeros(3, dtype=torch.float64)))
                tm_sum, tmc_sum = tm_sum + mass, tmc_sum + mass * (pc + Rc @ com)
                stack.append((child, pc, Rc))
        self.torso_mass = tm_sum.to(device, dtype)
        self.torso_com = (tmc_sum / tm_sum.clamp(min=1e-12)).to(device, dtype)
        masses, coms = torch.zeros(2, 7, dtype=torch.float64), torch.zeros(2, 7, 3, dtype=torch.float64)
        for a, arm in enumerate(self.ARMS):
            for k, jn in enumerate(self.JOINTS):
                masses[a, k], coms[a, k] = inertial[f"{arm}_{jn}_link"]
            # the wrist's subtree beyond the chain, each link's centre of mass in the wrist frame
            m_sum, mc_sum = masses[a, 6].clone(), masses[a, 6] * coms[a, 6]
            stack = [(f"{arm}_wrist_yaw_link", torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64))]
            while stack:
                parent, p, R = stack.pop()
                for j in children.get(parent, []):
                    o = j.find("origin")
                    xyz = torch.tensor([float(v) for v in o.get("xyz", "0 0 0").split()], dtype=torch.float64) if o is not None else torch.zeros(3, dtype=torch.float64)
                    rpy = [float(v) for v in o.get("rpy", "0 0 0").split()] if o is not None else [0.0, 0.0, 0.0]
                    child = j.find("child").get("link")
                    pc, Rc = p + R @ xyz, R @ _rpy(*rpy)
                    mass, com = inertial.get(child, (0.0, torch.zeros(3, dtype=torch.float64)))
                    m_sum, mc_sum = m_sum + mass, mc_sum + mass * (pc + Rc @ com)
                    stack.append((child, pc, Rc))
            masses[a, 6], coms[a, 6] = m_sum, mc_sum / m_sum
        self.masses, self.coms = masses.to(device, dtype), coms.to(device, dtype)
        # per arm the pinch point (the URDF's <arm>_grasp_frame, fixed on the wrist_yaw_link) in the wrist frame;
        # None when the URDF has no grasp frames
        grasp = [joints.get(f"{arm}_grasp_frame_joint") for arm in self.ARMS]
        self.grasp_offset = None
        if all(j is not None for j in grasp):
            self.grasp_offset = torch.stack([
                torch.tensor([float(v) for v in j.find("origin").get("xyz", "0 0 0").split()], dtype=torch.float64)
                for j in grasp]).to(device, dtype)
        # cuRobo's spheres: per sphere its link (index into links()), centre in the link, radius
        cfg = yaml.safe_load(open(curobo_yml))["robot_cfg"]["kinematics"]
        self.buffer = float(cfg["collision_sphere_buffer"])
        names = self.link_names()
        link, centre, radius = [], [], []
        for name, spheres in cfg["collision_spheres"].items():
            for s in spheres:
                link.append(names.index(name)); centre.append(s["center"]); radius.append(s["radius"])
        self.sphere_link = torch.tensor(link, device=device)
        self.sphere_centre = torch.tensor(centre, device=device, dtype=dtype)
        self.sphere_radius = torch.tensor(radius, device=device, dtype=dtype)
        ignore = {(a, b) for a, bs in cfg["self_collision_ignore"].items() for b in bs}
        sl = [names[i] for i in link]
        pairs = [(i, j) for i in range(len(sl)) for j in range(i + 1, len(sl))
                 if sl[i] != sl[j] and (sl[i], sl[j]) not in ignore and (sl[j], sl[i]) not in ignore]
        self.pairs = torch.tensor(pairs, device=device)

    def link_names(self) -> list[str]:
        """links() order: pelvis, torso, then each arm's 7 links."""
        return ["pelvis", "torso_link"] + [f"{a}_{j}_link" for a in self.ARMS for j in self.JOINTS]

    def _split_q(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Return (q_torso (N,), q_arms (N, 2, 7), has_torso) for q of shape (N, 15) or (N, 2, 7)."""
        if q.ndim == 2 and q.shape[1] == 15:
            return q[:, 0], q[:, 1:].reshape(q.shape[0], 2, 7), True
        if q.ndim == 3 and q.shape[1:] == (2, 7):
            return torch.full((q.shape[0],), self._default_torso_q, device=q.device, dtype=q.dtype), q, False
        if q.ndim == 2 and q.shape[1] == 14:
            return (torch.full((q.shape[0],), self._default_torso_q, device=q.device, dtype=q.dtype),
                    q.reshape(q.shape[0], 2, 7), False)
        raise ValueError(f"q must have shape (N, 15) or (N, 2, 7), not {tuple(q.shape)}")

    def _torso_frame(self, q_torso: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q_torso (N,) -> torso_link position (N, 3) and rotation (N, 3, 3) in pelvis frame."""
        n = q_torso.shape[0]
        s, c = torch.sin(q_torso)[:, None, None], torch.cos(q_torso)[:, None, None]
        eye = torch.eye(3, device=self.device, dtype=self.dtype)
        R = self.torso_rot @ (eye + s * self.torso_K + (1.0 - c) * self.torso_KK)
        return self.torso_p.expand(n, 3), R

    def links(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q (N, 15) or (N, 2, 7) -> each link's position (N, 16, 3) and rotation (N, 16, 3, 3) in the pelvis frame."""
        q_torso, q_arms, _ = self._split_q(q)
        p_t, R_t = self._torso_frame(q_torso)
        p, R = self._arm_links_from_torso(q_arms, p_t, R_t)
        n = q.shape[0]
        eye = torch.eye(3, device=self.device, dtype=self.dtype).expand(n, 1, 3, 3)
        ps = torch.cat([torch.zeros(n, 1, 3, device=self.device, dtype=self.dtype), p_t.unsqueeze(1),
                        p.reshape(n, 14, 3)], dim=1)
        Rs = torch.cat([eye, R_t.unsqueeze(1), R.reshape(n, 14, 3, 3)], dim=1)
        return ps, Rs

    def _arm_links_from_torso(self, q_arms: torch.Tensor, p_torso: torch.Tensor,
                              R_torso: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q_arms (N, 2, 7) from torso frame -> arm links (N, 2, 7, 3) and (N, 2, 7, 3, 3), pelvis frame."""
        s, c = torch.sin(q_arms)[..., None, None], torch.cos(q_arms)[..., None, None]
        local = self.rots @ (torch.eye(3, device=self.device, dtype=self.dtype) + s * self.K + (1.0 - c) * self.KK)
        p = p_torso.unsqueeze(1).expand(q_arms.shape[0], 2, 3)
        R = R_torso.unsqueeze(1).expand(q_arms.shape[0], 2, 3, 3)
        ps, Rs = [], []
        for k in range(7):
            p = p + (R @ self.offsets[:, k].unsqueeze(-1)).squeeze(-1)
            R = R @ local[:, :, k]
            ps.append(p); Rs.append(R)
        return torch.stack(ps, dim=2), torch.stack(Rs, dim=2)

    def _arm_links(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q (N, 15) or (N, 2, 7) -> the arms' links' positions (N, 2, 7, 3) and rotations (N, 2, 7, 3, 3)."""
        q_torso, q_arms, _ = self._split_q(q)
        p_t, R_t = self._torso_frame(q_torso)
        return self._arm_links_from_torso(q_arms, p_t, R_t)

    def gravity_torques(self, q: torch.Tensor, gravity_b: torch.Tensor) -> torch.Tensor:
        """Torque gravity puts on each upper-body joint at q ((N, 15) -> (N, 15); (N, 2, 7) -> (N, 2, 7)), from the
        URDF's masses (grippers lumped into wrists, fixed head/sensors into torso), gravity_b (N, 3) the gravity vector
        (m/s^2) in the pelvis frame. A PD holds q against it with its target at q - torque / kp."""
        q_torso, q_arms, has_torso = self._split_q(q)
        p_t, R_t = self._torso_frame(q_torso)
        p, R = self._arm_links_from_torso(q_arms, p_t, R_t)
        z = (R @ self.axes.unsqueeze(-1)).squeeze(-1)  # (N, 2, 7, 3) joint axes
        mc = self.masses.unsqueeze(-1) * (p + (R @ self.coms.unsqueeze(-1)).squeeze(-1))  # m x centre of mass
        # per joint, the links from it outward: sum m c - (sum m) p_joint, crossed with gravity
        mc_out = mc.flip(2).cumsum(2).flip(2)
        m_out = self.masses.flip(1).cumsum(1).flip(1).unsqueeze(-1)
        lever = mc_out - m_out * p
        g = gravity_b.to(self.dtype).view(-1, 1, 1, 3).expand_as(lever)
        tau_arms = (z * torch.cross(lever, g, dim=-1)).sum(-1)  # (N, 2, 7)
        if not has_torso:
            return tau_arms
        # torso_joint supports torso_link + both arms
        z_t = (R_t @ self.torso_axis.unsqueeze(-1)).squeeze(-1)  # (N, 3)
        mc_t = self.torso_mass * (p_t + (R_t @ self.torso_com.unsqueeze(-1)).squeeze(-1)) + mc.sum(dim=(1, 2))
        m_t = self.torso_mass + self.masses.sum()
        lever_t = mc_t - m_t * p_t
        tau_torso = (z_t * torch.cross(lever_t, gravity_b.to(self.dtype), dim=-1)).sum(-1, keepdim=True)
        return torch.cat([tau_torso, tau_arms.reshape(q.shape[0], 14)], dim=1)

    def _jacobian(self, p: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """(N, 2, 6, 7) of each wrist origin, pelvis frame, from _arm_links() output."""
        z = (R @ self.axes.unsqueeze(-1)).squeeze(-1)  # (N, 2, 7, 3) joint axes
        lin = torch.cross(z, p[:, :, 6:7] - p, dim=-1)
        return torch.cat([lin, z], dim=-1).transpose(-1, -2)

    def _coupled_jacobian(self, p_t: torch.Tensor, R_t: torch.Tensor, p: torch.Tensor, R: torch.Tensor,
                          active_arms: tuple[int, ...] = (0, 1)) -> torch.Tensor:
        """(N, 6 * len(active_arms), 15) Jacobian of active wrists w.r.t. [torso_joint, left_7, right_7], pelvis frame."""
        n = p.shape[0]
        J_arms = self._jacobian(p, R)  # (N, 2, 6, 7)
        z_t = (R_t @ self.torso_axis.unsqueeze(-1)).squeeze(-1)  # (N, 3)
        rows = []
        for arm in active_arms:
            J_row = torch.zeros(n, 6, 15, device=self.device, dtype=self.dtype)
            J_row[:, :3, 0] = torch.cross(z_t, p[:, arm, 6] - p_t, dim=-1)
            J_row[:, 3:, 0] = z_t
            start = 1 + 7 * arm
            J_row[:, :, start:start + 7] = J_arms[:, arm]
            rows.append(J_row)
        return torch.cat(rows, dim=1)

    def solve(self, goal: torch.Tensor, q0: torch.Tensor, low: torch.Tensor, high: torch.Tensor, iters: int = 60,
              damping: float = 0.05, rot_weight: float = 0.5, max_step: float = 0.2,
              active_arms: tuple[int, ...] = (0, 1), torso_weight: float = 0.1,
              torso_center_gain: float = 0.3) -> torch.Tensor:
        """Joint angles putting each active wrist at goal (N, 2, 7: position, quaternion), from q0, inside [low, high]:
        damped least squares on [position, rot_weight x axis-angle], each step capped at max_step per joint and clamped
        into the bounds. Works for both 15-DoF coupled q0 (N, 15) and legacy 14-DoF q0 (N, 2, 7).

        In 15-DoF mode, column 0 (torso_joint) is down-weighted by torso_weight in the DLS step so the arms absorb
        reachable motion first, and an arm-compensated nullspace pull (torso_center_gain) drives torso_joint toward 0
        whenever the active arms' free joints can cancel the wrist motion without hitting bounds."""
        q = q0.clone()
        W = torch.tensor([1, 1, 1, rot_weight, rot_weight, rot_weight], device=self.device, dtype=self.dtype)
        Rg = matrix_from_quat(goal[..., 3:])
        if q.ndim == 2 and q.shape[1] == 15:
            m = 6 * len(active_arms)
            n = q.shape[0]
            W_cat = W.repeat(len(active_arms))
            w_q = torch.ones(15, device=self.device, dtype=self.dtype)
            w_q[0] = torso_weight
            eye = torch.eye(m, device=self.device, dtype=self.dtype) * damping ** 2
            eye6 = torch.eye(6, device=self.device, dtype=self.dtype) * (1.0e-3 ** 2)
            for _ in range(iters):
                p_t, R_t = self._torso_frame(q[:, 0])
                p, R = self._arm_links_from_torso(q[:, 1:].reshape(-1, 2, 7), p_t, R_t)
                errs = [torch.cat([goal[:, a, :3] - p[:, a, 6], rotation_error(Rg[:, a], R[:, a, 6])], -1)
                        for a in active_arms]
                err = torch.cat(errs, dim=-1) * W_cat
                J = self._coupled_jacobian(p_t, R_t, p, R, active_arms=active_arms) * W_cat.view(1, m, 1)
                Jw = J * w_q.view(1, 1, 15)
                dq = (Jw.transpose(-1, -2) @ torch.linalg.solve(Jw @ J.transpose(-1, -2) + eye, err.unsqueeze(-1))).squeeze(-1)
                if torso_center_gain > 0.0:
                    d0 = (-torso_center_gain * q[:, 0]).clamp(-max_step, max_step)
                    dq_null = torch.zeros_like(q)
                    dq_null[:, 0] = d0
                    q_after = q + dq.clamp(-max_step, max_step)
                    free_all = ((q_after > low + 1.0e-3) & (q_after < high - 1.0e-3)).to(self.dtype)
                    can_cancel = torch.ones(n, device=self.device, dtype=self.dtype)
                    for idx_a, a in enumerate(active_arms):
                        sl_row = slice(6 * idx_a, 6 * (idx_a + 1))
                        sl_col = slice(1 + 7 * a, 1 + 7 * (a + 1))
                        Ja = J[:, sl_row, sl_col] * free_all[:, sl_col].unsqueeze(1)
                        v = J[:, sl_row, 0] * d0.unsqueeze(-1)
                        dqa = -(Ja.transpose(-1, -2) @ torch.linalg.solve(
                            Ja @ Ja.transpose(-1, -2) + eye6, v.unsqueeze(-1))).squeeze(-1)
                        res = (v + (Ja @ dqa.unsqueeze(-1)).squeeze(-1)).norm(dim=-1)
                        v_norm = v.norm(dim=-1)
                        rel = torch.where(v_norm > 1.0e-6, res / v_norm.clamp(min=1.0e-6), torch.zeros_like(res))
                        can_cancel = torch.minimum(can_cancel, (1.0 - rel / 0.05).clamp(0.0, 1.0))
                        hi_room = (high[sl_col] - q_after[:, sl_col]).clamp(min=0.0)
                        lo_room = (q_after[:, sl_col] - low[sl_col]).clamp(min=0.0)
                        room = torch.where(dqa >= 0.0, hi_room, lo_room)
                        s_lim = torch.where(
                            dqa.abs() > 1.0e-9, room / dqa.abs().clamp(min=1.0e-9), torch.ones_like(dqa)
                        ).amin(dim=-1)
                        s_step = (max_step / dqa.abs().amax(dim=-1).clamp(min=1.0e-9)).clamp(max=1.0)
                        can_cancel = torch.minimum(can_cancel, torch.minimum(s_lim.clamp(0.0, 1.0), s_step))
                        dq_null[:, sl_col] = dqa
                    dq = dq + dq_null * can_cancel.unsqueeze(-1)
                q = torch.maximum(torch.minimum(q + dq.clamp(-max_step, max_step), high), low)
            return q
        eye = torch.eye(6, device=self.device, dtype=self.dtype) * damping ** 2
        for _ in range(iters):
            p, R = self._arm_links(q)
            err = torch.cat([goal[..., :3] - p[:, :, 6], rotation_error(Rg, R[:, :, 6])], -1) * W
            J = self._jacobian(p, R) * W.view(6, 1)
            step = (J.transpose(-1, -2) @ torch.linalg.solve(J @ J.transpose(-1, -2) + eye, err.unsqueeze(-1)))
            q = torch.maximum(torch.minimum(q + step.squeeze(-1).clamp(-max_step, max_step), high), low)
        return q

    def spheres(self, q: torch.Tensor) -> torch.Tensor:
        """(N, S, 3) sphere centres in the pelvis frame."""
        p, R = self.links(q)
        return p[:, self.sphere_link] + (R[:, self.sphere_link] @ self.sphere_centre.unsqueeze(-1)).squeeze(-1)

    def collides(self, q: torch.Tensor) -> torch.Tensor:
        """(N,) True where any checked sphere pair overlaps (radii plus twice the buffer)."""
        c = self.spheres(q)
        i, j = self.pairs[:, 0], self.pairs[:, 1]
        d = (c[:, i] - c[:, j]).norm(dim=-1)
        return (d < self.sphere_radius[i] + self.sphere_radius[j] + 2 * self.buffer).any(dim=1)

    def path_collides(self, q_from: torch.Tensor, q_to: torch.Tensor, step: float = 0.05,
                      chunk: int = 65536) -> torch.Tensor:
        """(N,) True where the straight joint-space path from q_from to q_to (both (N, 15) or (N, 2, 7)), sampled
        every step rad of its largest joint move, collides anywhere after its start."""
        if len(q_from) == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)
        n = max(int(math.ceil(float((q_to - q_from).abs().max()) / step)), 1)
        frac_shape = (n,) + (1,) * q_from.ndim
        frac = torch.arange(1, n + 1, device=self.device, dtype=self.dtype).view(frac_shape) / n
        path = (q_from + (q_to - q_from) * frac).reshape(-1, *q_from.shape[1:])
        hit = torch.cat([self.collides(path[i:i + chunk]) for i in range(0, len(path), chunk)])
        return hit.view(n, -1).any(dim=0)

    def rest_pose(self, q_rest: torch.Tensor) -> torch.Tensor:
        """(2, 7): each wrist's pose (position, quaternion) at the joint angles q_rest ((15,) or (2, 7)), pelvis frame."""
        p, R = self._arm_links(q_rest.to(self.device, self.dtype).unsqueeze(0))
        return torch.cat([p[0, :, 6], quat_from_matrix(R[0, :, 6])], dim=-1)

    def propose_unified(self, n: int, x_range, y_range, z_range, pitch_deg, heading_deg: float, roll_deg: float,
                        generator: torch.Generator) -> torch.Tensor:
        """(n, 2, 7) wrist poses (position, quaternion), stance frame, from a single unified continuous distribution
        spanning paper, tabletop, and OMPL/skills poses (and everything in between).

        The pinch point (grasp_offset) is drawn uniformly in (x_range, y_range, z_range) (m, left arm; right arm y
        mirrored). The approach axis (wrist +x) is pitched U[pitch_deg] below horizontal (negative: upward) and turned
        U[-heading_deg, heading_deg] about vertical from forward; roll about the approach axis is uniform in
        [-roll_deg, roll_deg] (180: full circle, covering upright, side, staging, and flipped top-down grasps
        continuously without branching). The wrist sits at pinch - R @ grasp_offset."""
        if self.grasp_offset is None:
            raise ValueError("the URDF has no <arm>_grasp_frame_joint: no pinch point for unified goals")
        u = torch.rand(n, 2, 6, generator=generator, device=self.device, dtype=self.dtype)
        span = lambda r, x: r[0] + (r[1] - r[0]) * x  # noqa: E731
        pinch = torch.stack([span(x_range, u[..., 0]), span(y_range, u[..., 1]), span(z_range, u[..., 2])], dim=-1)
        pinch[:, 1, 1] = -pinch[:, 1, 1]
        pitch = torch.deg2rad(span(pitch_deg, u[..., 3]))
        heading = math.radians(heading_deg) * (2.0 * u[..., 4] - 1.0)
        a = torch.stack([torch.cos(pitch) * torch.cos(heading), torch.cos(pitch) * torch.sin(heading),
                         -torch.sin(pitch)], dim=-1)
        up = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=self.dtype).expand_as(a)
        fallback = torch.tensor([-1.0, 0.0, 0.0], device=self.device, dtype=self.dtype).expand_as(a)
        ref = torch.where((a[..., 2].abs() < 0.999).unsqueeze(-1), up, fallback)
        y0 = torch.nn.functional.normalize(torch.cross(ref, a, dim=-1), dim=-1)
        z0 = torch.cross(a, y0, dim=-1)
        roll = math.radians(roll_deg) * (2.0 * u[..., 5] - 1.0)
        y = torch.cos(roll).unsqueeze(-1) * y0 + torch.sin(roll).unsqueeze(-1) * z0
        R = torch.stack([a, y, torch.cross(a, y, dim=-1)], dim=-1)
        wrist = pinch - (R @ self.grasp_offset.unsqueeze(-1)).squeeze(-1)
        return torch.cat([wrist, quat_from_matrix(R)], dim=-1)

    def pinch_points(self, poses: torch.Tensor, arm: int) -> torch.Tensor:
        """(..., 3): the pinch points (grasp_offset) of one arm's wrist poses (..., 7)."""
        return poses[..., :3] + (matrix_from_quat(poses[..., 3:]) @ self.grasp_offset[arm].unsqueeze(-1)).squeeze(-1)

    def _in_unified_box(self, wrist_p: torch.Tensor, wrist_R: torch.Tensor,
                        x_range, y_range, z_range, pitch_deg, heading_deg: float) -> torch.Tensor:
        """(N, 2) bool: whether each arm's pinch point and approach orientation lie inside the unified workspace."""
        pinch = wrist_p + (wrist_R @ self.grasp_offset.unsqueeze(-1)).squeeze(-1)
        py_m = torch.stack([pinch[:, 0, 1], -pinch[:, 1, 1]], dim=1)
        a = wrist_R[..., :, 0]
        pitch = torch.rad2deg(torch.asin((-a[..., 2]).clamp(-1.0, 1.0)))
        heading = torch.rad2deg(torch.atan2(a[..., 1], a[..., 0])).abs()
        ok = (pinch[..., 0] >= x_range[0]) & (pinch[..., 0] <= x_range[1])
        ok &= (py_m >= y_range[0]) & (py_m <= y_range[1])
        ok &= (pinch[..., 2] >= z_range[0]) & (pinch[..., 2] <= z_range[1])
        ok &= (pitch >= pitch_deg[0]) & (pitch <= pitch_deg[1]) & (heading <= heading_deg)
        return ok

    def propose_sequence_step(self, prev_poses: torch.Tensor, move: torch.Tensor, dist_range, max_angle: float,
                              x_range, y_range, z_range, generator: torch.Generator) -> torch.Tensor:
        """(N, 2, 7) local Cartesian perturbation of prev_poses (N, 2, 7) on arms where move (N, 2) is True:
        pinch point displaced by U(dist_range) in a random direction (clamped into x/y/z_range) and wrist rotated
        by a random axis-angle up to max_angle (rad)."""
        n = prev_poses.shape[0]
        out = prev_poses.clone()
        R_prev = matrix_from_quat(prev_poses[..., 3:])  # (N, 2, 3, 3)
        pinch = prev_poses[..., :3] + (R_prev @ self.grasp_offset.unsqueeze(-1)).squeeze(-1)
        # Random unit direction * U(dist_range)
        dirs = torch.randn(n, 2, 3, generator=generator, device=self.device, dtype=self.dtype)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp(min=1.0e-6)
        dist = dist_range[0] + (dist_range[1] - dist_range[0]) * torch.rand(
            n, 2, 1, generator=generator, device=self.device, dtype=self.dtype)
        new_pinch = pinch + dirs * dist
        new_pinch[..., 0] = new_pinch[..., 0].clamp(x_range[0], x_range[1])
        new_pinch[:, 0, 1] = new_pinch[:, 0, 1].clamp(y_range[0], y_range[1])
        new_pinch[:, 1, 1] = new_pinch[:, 1, 1].clamp(-y_range[1], -y_range[0])
        new_pinch[..., 2] = new_pinch[..., 2].clamp(z_range[0], z_range[1])
        # Random axis-angle rotation up to max_angle
        axes = torch.randn(n, 2, 3, generator=generator, device=self.device, dtype=self.dtype)
        axes = axes / axes.norm(dim=-1, keepdim=True).clamp(min=1.0e-6)
        ang = max_angle * torch.rand(n, 2, 1, generator=generator, device=self.device, dtype=self.dtype)
        # Rodrigues: R_delta = I + sin(a) K + (1 - cos(a)) K^2
        ax, ay, az = axes[..., 0], axes[..., 1], axes[..., 2]
        zero = torch.zeros_like(ax)
        K = torch.stack([
            torch.stack([zero, -az, ay], dim=-1),
            torch.stack([az, zero, -ax], dim=-1),
            torch.stack([-ay, ax, zero], dim=-1),
        ], dim=-2)
        eye = torch.eye(3, device=self.device, dtype=self.dtype)
        s, c = torch.sin(ang).unsqueeze(-1), torch.cos(ang).unsqueeze(-1)
        R_delta = eye + s * K + (1.0 - c) * (K @ K)
        R_new = R_delta @ R_prev
        wrist_new = new_pinch - (R_new @ self.grasp_offset.unsqueeze(-1)).squeeze(-1)
        cand = torch.cat([wrist_new, quat_from_matrix(R_new)], dim=-1)
        return torch.where(move.unsqueeze(-1), cand, out)

    def sample_fresh_online(self, m: int, q_rest: torch.Tensor, low: torch.Tensor, high: torch.Tensor,
                            x_range, y_range, z_range, pitch_deg, heading_deg: float,
                            max_drop: float, drop_step: float, generator: torch.Generator,
                            crouch_prob: float = 0.35, zero_torso_prob: float = 0.65,
                            max_rounds: int = 12) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw m guaranteed-reachable, collision-free wrist poses (m, 2, 7), matching joint angles (m, 15) and
        pelvis drops (m,) directly via batched FK + workspace filtering (no precomputed pose table)."""
        if self.grasp_offset is None:
            raise ValueError("the URDF has no <arm>_grasp_frame_joint: no pinch point for online goal sampling")
        q_rest = q_rest.to(self.device, self.dtype)
        out_pose = self.rest_pose(q_rest).unsqueeze(0).repeat(m, 1, 1)
        out_q = q_rest.unsqueeze(0).repeat(m, 1)
        out_drop = torch.zeros(m, device=self.device, dtype=self.dtype)
        filled = 0
        for _ in range(max_rounds):
            need = m - filled
            if need <= 0:
                break
            n_try = max(need * 4, 2048)
            # Group arms sharing torso angles: zero_torso_prob at torso=0, rest grouped in blocks of 8 per torso angle
            n_zero = int(n_try * zero_torso_prob)
            n_nz = max(((n_try - n_zero) // 8) * 8, 8)
            qt_nz = (low[0] + (high[0] - low[0]) * torch.rand(
                n_nz // 8, generator=generator, device=self.device, dtype=self.dtype)).repeat_interleave(8)
            qt = torch.cat([torch.zeros(n_zero, device=self.device, dtype=self.dtype), qt_nz], dim=0)
            n_tot = len(qt)
            qa = low[1:] + (high[1:] - low[1:]) * torch.rand(
                n_tot, 14, generator=generator, device=self.device, dtype=self.dtype)
            q_try = torch.cat([qt.unsqueeze(1), qa], dim=1)
            p, R = self._arm_links(q_try)
            in_box = self._in_unified_box(p[:, :, 6], R[:, :, 6], x_range, y_range, z_range, pitch_deg, heading_deg)
            q_cands = []
            # Pair any valid left arm with any valid right arm at torso=0
            l0 = torch.nonzero(in_box[:n_zero, 0]).flatten()
            r0 = torch.nonzero(in_box[:n_zero, 1]).flatten()
            n0 = min(len(l0), len(r0))
            if n0 > 0:
                q_cands.append(torch.cat([
                    torch.zeros(n0, 1, device=self.device, dtype=self.dtype),
                    q_try[l0[:n0], 1:8], q_try[r0[:n0], 8:15]], dim=1))
            # For each torso!=0 group of 8, pair the first valid left with the first valid right sharing that torso
            ib_nz = in_box[n_zero:].view(-1, 8, 2)
            has_both = ib_nz[:, :, 0].any(dim=1) & ib_nz[:, :, 1].any(dim=1)
            g_idx = torch.nonzero(has_both).flatten()
            if len(g_idx) > 0:
                li = ib_nz[g_idx, :, 0].float().argmax(dim=1)
                ri = ib_nz[g_idx, :, 1].float().argmax(dim=1)
                base = n_zero + g_idx * 8
                q_cands.append(torch.cat([
                    q_try[base, 0:1], q_try[base + li, 1:8], q_try[base + ri, 8:15]], dim=1))
            if not q_cands:
                continue
            qc = torch.cat(q_cands, dim=0)
            perm = torch.randperm(len(qc), generator=generator, device=self.device)
            qc = qc[perm]
            qc = qc[~self.collides(qc)]
            take = min(len(qc), need)
            if take == 0:
                continue
            q_sel = qc[:take]
            ps, Rs = self._arm_links(q_sel)
            poses = torch.cat([ps[:, :, 6], quat_from_matrix(Rs[:, :, 6])], dim=-1)
            drops = torch.zeros(take, device=self.device, dtype=self.dtype)
            if max_drop > 1.0e-6:
                steps = max(1, int(round(max_drop / drop_step)))
                crouch = torch.rand(take, generator=generator, device=self.device, dtype=self.dtype) < crouch_prob
                d_cand = torch.randint(1, steps + 1, (take,), generator=generator, device=self.device).to(
                    self.dtype) * drop_step
                d_cand = d_cand.clamp(max=max_drop)
                pinch_z = torch.minimum(self.pinch_points(poses[:, 0], 0)[:, 2],
                                        self.pinch_points(poses[:, 1], 1)[:, 2])
                drops = torch.where(crouch & (pinch_z < 0.15), d_cand, drops)
                poses[..., 2] -= drops.unsqueeze(1)
            out_pose[filled:filled + take] = poses
            out_q[filled:filled + take] = q_sel
            out_drop[filled:filled + take] = drops
            filled += take
        return out_pose, out_q, out_drop

    def sample_one_arm_online(self, prev_poses: torch.Tensor, prev_q: torch.Tensor, move_arm: torch.Tensor,
                              low: torch.Tensor, high: torch.Tensor, x_range, y_range, z_range, pitch_deg,
                              heading_deg: float, generator: torch.Generator, candidates: int = 24
                              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a new collision-free pose for one arm (move_arm (N,) in {0, 1}) while keeping the other arm and
        torso_joint from prev_q (N, 15). Returns (poses (N, 2, 7), q (N, 15), found (N,) bool)."""
        n = len(move_arm)
        k = candidates
        q_cand = prev_q.unsqueeze(1).expand(n, k, 15).clone()
        rand_l = low[1:8] + (high[1:8] - low[1:8]) * torch.rand(
            n, k, 7, generator=generator, device=self.device, dtype=self.dtype)
        rand_r = low[8:15] + (high[8:15] - low[8:15]) * torch.rand(
            n, k, 7, generator=generator, device=self.device, dtype=self.dtype)
        is_l = (move_arm == 0).view(n, 1, 1)
        q_cand[:, :, 1:8] = torch.where(is_l, rand_l, q_cand[:, :, 1:8])
        q_cand[:, :, 8:15] = torch.where(~is_l, rand_r, q_cand[:, :, 8:15])
        q_flat = q_cand.reshape(n * k, 15)
        p, R = self._arm_links(q_flat)
        in_box = self._in_unified_box(p[:, :, 6], R[:, :, 6], x_range, y_range, z_range, pitch_deg, heading_deg)
        arm_idx = move_arm.repeat_interleave(k)
        rows = torch.arange(n * k, device=self.device)
        ok = (in_box[rows, arm_idx] & ~self.collides(q_flat)).view(n, k)
        found = ok.any(dim=1)
        pick = ok.float().argmax(dim=1)
        env_idx = torch.arange(n, device=self.device)
        q_sel = torch.where(found.unsqueeze(1), q_cand[env_idx, pick], prev_q)
        ps, Rs = self._arm_links(q_sel)
        poses_new = torch.cat([ps[:, :, 6], quat_from_matrix(Rs[:, :, 6])], dim=-1)
        # Keep the non-moving arm's exact pose (prev_poses may include a pelvis drop offset)
        move_mask = torch.nn.functional.one_hot(move_arm, 2).bool() & found.unsqueeze(1)
        out_poses = torch.where(move_mask.unsqueeze(-1), poses_new, prev_poses)
        return out_poses, q_sel, found

    def solve_from_starts(self, goal: torch.Tensor, q_rest: torch.Tensor, low: torch.Tensor, high: torch.Tensor,
                          generator: torch.Generator, random_starts: int = 3, iters: int = 60, damping: float = 0.05,
                          rot_weight: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
        """Joint angles ((N, 15) or (N, 2, 7)) for wrist poses goal (N, 2, 7): from q_rest and
        random_starts random configurations in [low, high], the first without self-collision with the least pose error,
        and that error's position part (N, 2) in m."""
        q_rest = q_rest.to(self.device, self.dtype)
        n, starts = len(goal), 1 + random_starts
        goals = goal.to(self.device, self.dtype).repeat(starts, 1, 1)
        if q_rest.ndim == 1 and q_rest.shape[0] == 15:
            q0 = low + (high - low) * torch.rand(starts, n, 15, generator=generator, device=self.device,
                                                 dtype=self.dtype)
            q0[0] = q_rest
            q = self.solve(goals, q0.view(-1, 15), low, high, iters=iters, damping=damping, rot_weight=rot_weight)
            p, R = self._arm_links(q)
            pos = (p[:, :, 6] - goals[..., :3]).norm(dim=-1)
            rot = rotation_error(matrix_from_quat(goals[..., 3:]), R[:, :, 6]).norm(dim=-1)
            cost = ((pos + rot_weight * rot).sum(dim=1) + 1.0e-3 * q[:, 0].abs()
                    + 1.0e3 * self.collides(q).to(self.dtype)).view(starts, n)
            best, rows = cost.argmin(dim=0), torch.arange(n, device=self.device)
            return q.view(starts, n, 15)[best, rows], pos.view(starts, n, 2)[best, rows]
        q0 = low + (high - low) * torch.rand(starts, n, 2, 7, generator=generator, device=self.device, dtype=self.dtype)
        q0[0] = q_rest
        q = self.solve(goals, q0.view(-1, 2, 7), low, high, iters=iters, damping=damping, rot_weight=rot_weight)
        p, R = self._arm_links(q)
        pos = (p[:, :, 6] - goals[..., :3]).norm(dim=-1)
        cost = pos + rot_weight * rotation_error(matrix_from_quat(goals[..., 3:]), R[:, :, 6]).norm(dim=-1)
        out_q, out_err = [], []
        for arm in range(2):
            alone = q_rest.expand(len(q), 2, 7).clone()
            alone[:, arm] = q[:, arm]
            c = (cost[:, arm] + 1.0e3 * self.collides(alone).to(self.dtype)).view(starts, n)
            best, rows = c.argmin(dim=0), torch.arange(n, device=self.device)
            out_q.append(q.view(starts, n, 2, 7)[best, rows, arm])
            out_err.append(pos.view(starts, n, 2)[best, rows, arm])
        return torch.stack(out_q, dim=1), torch.stack(out_err, dim=1)
