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

    def propose(self, n: int, box, cone_deg: float, generator: torch.Generator,
                up_cone_deg: float = 180.0) -> torch.Tensor:
        """(n, 2, 7) wrist poses (position, quaternion), pelvis frame, one per arm: the position uniform in box
        ((x0, x1), (y0, y1), (z0, z1)), y mirrored for the right arm; the wrist's x axis (the gripper's approach axis)
        uniform over the directions within cone_deg of forward, a = (c, s cos b, s sin b) with c ~ U[cos cone, 1],
        s = sqrt(1 - c^2), b ~ U[0, 2 pi); and a roll about it uniform over the rolls that keep the wrist's z axis
        within up_cone_deg of up (180: any roll). Roll 0 puts z as near up as a allows, at cos(z, up) = sqrt(1 - a_z^2),
        and roll r at cos(r) times that, so the rolls kept are |r| <= arccos(cos(up_cone) / sqrt(1 - a_z^2)) (0 when
        no roll reaches the cone: z as near up as it gets)."""
        u = torch.rand(n, 2, 6, generator=generator, device=self.device, dtype=self.dtype)
        lo = torch.tensor([b[0] for b in box], device=self.device, dtype=self.dtype)
        hi = torch.tensor([b[1] for b in box], device=self.device, dtype=self.dtype)
        pos = lo + (hi - lo) * u[..., :3]
        pos[:, 1, 1] = -pos[:, 1, 1]
        c = math.cos(math.radians(cone_deg)) + (1.0 - math.cos(math.radians(cone_deg))) * u[..., 3]
        s, beta = torch.sqrt((1.0 - c * c).clamp(min=0.0)), 2.0 * math.pi * u[..., 4]
        a = torch.stack([c, s * torch.cos(beta), s * torch.sin(beta)], dim=-1)
        # a frame about a (never vertical inside the cone), rolled about it
        up = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=self.dtype).expand_as(a)
        y0 = torch.nn.functional.normalize(torch.cross(up, a, dim=-1), dim=-1)
        z0 = torch.cross(a, y0, dim=-1)
        level = torch.sqrt((1.0 - a[..., 2] ** 2).clamp(min=1.0e-12))
        max_roll = torch.acos((math.cos(math.radians(up_cone_deg)) / level).clamp(-1.0, 1.0))
        roll = (2.0 * u[..., 5] - 1.0) * max_roll
        y = torch.cos(roll).unsqueeze(-1) * y0 + torch.sin(roll).unsqueeze(-1) * z0
        R = torch.stack([a, y, torch.cross(a, y, dim=-1)], dim=-1)
        return torch.cat([pos, quat_from_matrix(R)], dim=-1)

    def propose_tabletop(self, n: int, x_range, y_range, table_range, clearance_range, stance_height: float,
                         pitch_deg, heading_deg: float, roll_deg: float, roll_flip_prob: float,
                         generator: torch.Generator) -> torch.Tensor:
        """(n, 2, 7) wrist poses (position, quaternion), pelvis frame, of top-down grasps at a table, one per arm.

        The pinch point (grasp_offset, the URDF's grasp frame) uniform in x_range, y_range (m, y mirrored for the
        right arm) and at a height clearance_range over a table whose top is table_range over the ground, the pelvis
        stance_height over it (z = top + clearance - stance_height). The gripper's approach axis (the wrist's x) pitched
        U[pitch_deg] below horizontal and turned U[-heading_deg, heading_deg] about the vertical from forward; the roll
        about it puts the wrist's y axis, the fingers' closing axis, within roll_deg of horizontal: U[-roll_deg,
        roll_deg] from the roll that keeps y level, plus pi with roll_flip_prob (the gripper turned over). The wrist
        sits at the pinch point less the grasp offset."""
        if self.grasp_offset is None:
            raise ValueError("the URDF has no <arm>_grasp_frame_joint: no pinch point for the tabletop goals")
        u = torch.rand(n, 2, 8, generator=generator, device=self.device, dtype=self.dtype)
        span = lambda r, x: r[0] + (r[1] - r[0]) * x  # noqa: E731
        pinch = torch.stack([span(x_range, u[..., 0]), span(y_range, u[..., 1]),
                             span(table_range, u[..., 2]) + span(clearance_range, u[..., 3]) - stance_height], dim=-1)
        pinch[:, 1, 1] = -pinch[:, 1, 1]
        pitch = torch.deg2rad(span(pitch_deg, u[..., 4]))
        heading = math.radians(heading_deg) * (2.0 * u[..., 5] - 1.0)
        a = torch.stack([torch.cos(pitch) * torch.cos(heading), torch.cos(pitch) * torch.sin(heading),
                         -torch.sin(pitch)], dim=-1)
        up = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=self.dtype).expand_as(a)
        y0 = torch.nn.functional.normalize(torch.cross(up, a, dim=-1), dim=-1)  # level, never vertical: pitch < 90
        z0 = torch.cross(a, y0, dim=-1)
        roll = math.radians(roll_deg) * (2.0 * u[..., 6] - 1.0) + math.pi * (u[..., 7] < roll_flip_prob).to(self.dtype)
        y = torch.cos(roll).unsqueeze(-1) * y0 + torch.sin(roll).unsqueeze(-1) * z0
        R = torch.stack([a, y, torch.cross(a, y, dim=-1)], dim=-1)
        wrist = pinch - (R @ self.grasp_offset.unsqueeze(-1)).squeeze(-1)
        return torch.cat([wrist, quat_from_matrix(R)], dim=-1)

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

    @staticmethod
    def neighbour_table(points: torch.Tensor, quats: torch.Tensor, groups: torch.Tensor, dist_range, max_angle: float,
                        k: int, generator: torch.Generator, chunk: int = 1024) -> torch.Tensor:
        """(M, k) int64: per row up to k other rows (-1 pads) of its own group whose point is within dist_range (m)
        of its point and whose orientation is within max_angle (rad) of its orientation, drawn at random among all
        such rows. points (M, 3), quats (M, 4) w x y z, groups (M,) ints."""
        m = len(points)
        out = torch.full((m, k), -1, dtype=torch.long, device=points.device)
        cos_half = math.cos(0.5 * max_angle)
        for start in range(0, m, chunk):
            rows = slice(start, min(start + chunk, m))
            d = torch.cdist(points[rows], points)
            ok = (d >= dist_range[0]) & (d <= dist_range[1])
            ok &= (quats[rows] @ quats.T).abs() >= cos_half
            ok &= groups[rows].unsqueeze(1) == groups.unsqueeze(0)
            score = torch.rand(ok.shape, generator=generator, device=points.device)
            score = torch.where(ok, score, -1.0)
            best, idx = score.topk(k, dim=1)
            out[rows] = torch.where(best >= 0.0, idx, -1)
        return out

    def sample_reachable(self, count: int, box, cone_deg: float, q_rest: torch.Tensor, low: torch.Tensor,
                         high: torch.Tensor, generator: torch.Generator, random_starts: int = 3, iters: int = 60,
                         pos_tol: float = 0.01, rot_tol: float = math.radians(5.0), damping: float = 0.05,
                         rot_weight: float = 0.5, batch: int = 4096, max_batches: int = 2000,
                         drops: tuple[float, ...] = (0.0,), up_cone_deg: float = 180.0, proposer=None
                         ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], float]:
        """Rejection sampling of each arm's reachable wrist poses, the pelvis lowered by one of drops (m, upright):
        per arm (count, 7) poses (in the frame of the pelvis not lowered), (count, 7) joint angles that reach each
        with the pelvis at its smallest drop, (count,) int64 masks of the drops (bit i: drops[i]) it is reached at,
        and the share of proposals kept. A proposal (propose, the wrist's z within up_cone_deg of up) is reached at
        drop d when damped least squares from q_rest (2, 7) or one of random_starts random configurations in
        [low, high] (2, 7) ends within pos_tol and rot_tol of it raised by d, inside [low, high], with no self-collision (the other arm at q_rest); it is kept
        when reached at some drop. The kept poses are uniform over the reachable part of the proposal. proposer, a
        callable (batch) -> (batch, 2, 7) wrist poses, replaces propose (box, cone_deg and up_cone_deg are then
        unused)."""
        q_rest = q_rest.to(self.device, self.dtype)
        if bool(self.collides(q_rest.unsqueeze(0))[0]):
            raise RuntimeError("the rest pose reads as a self-collision: the collision spheres are wrong")
        has_torso = (q_rest.ndim == 1 and q_rest.shape[0] == 15)
        starts = 1 + random_starts
        poses, joints, masks, kept, tried = [[], []], [[], []], [[], []], [0, 0], 0
        for _ in range(max_batches):
            goal = (proposer(batch) if proposer is not None
                    else self.propose(batch, box, cone_deg, generator, up_cone_deg))
            mask = torch.zeros(batch, 2, dtype=torch.long, device=self.device)
            if has_torso:
                q0_base = low + (high - low) * torch.rand(starts, batch, 15, generator=generator, device=self.device,
                                                          dtype=self.dtype)
                q0_base[0] = q_rest
                sol = torch.zeros(batch, 2, 8, dtype=self.dtype, device=self.device)
                for i, d in enumerate(drops):
                    raised = goal.clone()
                    raised[..., 2] += d
                    raised_rep = raised.repeat(starts, 1, 1)
                    Rg = matrix_from_quat(raised[..., 3:]).repeat(starts, 1, 1, 1)
                    for arm in range(2):
                        q0_arm = q_rest.expand(starts, batch, 15).clone()
                        arm_sl = slice(1 + 7 * arm, 1 + 7 * (arm + 1))
                        q0_arm[..., 0] = q0_base[..., 0]
                        q0_arm[..., arm_sl] = q0_base[..., arm_sl]
                        q = self.solve(raised_rep, q0_arm.reshape(-1, 15), low, high, iters=iters,
                                       damping=damping, rot_weight=rot_weight, active_arms=(arm,))
                        p, R = self._arm_links(q)
                        ok = (p[:, arm, 6] - raised_rep[:, arm, :3]).norm(dim=-1) < pos_tol
                        ok &= rotation_error(Rg[:, arm], R[:, arm, 6]).norm(dim=-1) < rot_tol
                        good = (ok & ~self.collides(q)).view(starts, batch)
                        q_view = q.view(starts, batch, 15)
                        # Prefer the converged start with the smallest |torso_joint|
                        torso_score = torch.where(good, q_view[..., 0].abs(),
                                                  torch.full_like(q_view[..., 0], 1.0e9))
                        first = torso_score.argmin(dim=0)
                        hit = good.any(dim=0)
                        new = hit & (mask[:, arm] == 0)
                        idx_new = torch.nonzero(new).flatten()
                        if len(idx_new) > 0:
                            q_pick = q_view[first[new], idx_new]
                            sol[new, arm] = torch.cat([q_pick[:, 0:1], q_pick[:, arm_sl]], dim=1)
                        mask[hit, arm] |= 1 << i
            else:
                q0 = low + (high - low) * torch.rand(starts, batch, 2, 7, generator=generator, device=self.device,
                                                     dtype=self.dtype)
                q0[0] = q_rest
                sol = torch.zeros(batch, 2, 7, dtype=self.dtype, device=self.device)
                for i, d in enumerate(drops):
                    raised = goal.clone()
                    raised[..., 2] += d
                    q = self.solve(raised.repeat(starts, 1, 1), q0.view(-1, 2, 7), low, high, iters=iters,
                                   damping=damping, rot_weight=rot_weight)
                    p, R = self._arm_links(q)
                    Rg = matrix_from_quat(raised[..., 3:]).repeat(starts, 1, 1, 1)
                    ok = (p[:, :, 6] - raised[..., :3].repeat(starts, 1, 1)).norm(dim=-1) < pos_tol
                    ok &= rotation_error(Rg, R[:, :, 6]).norm(dim=-1) < rot_tol
                    for arm in range(2):
                        alone = q_rest.expand(len(q), 2, 7).clone()
                        alone[:, arm] = q[:, arm]
                        good = (ok[:, arm] & ~self.collides(alone)).view(starts, batch)
                        first = good.float().argmax(dim=0)  # the first start that reached it
                        hit = good.any(dim=0)
                        new = hit & (mask[:, arm] == 0)  # the smallest drop that reaches it: its stored solution
                        sol[new, arm] = q.view(starts, batch, 2, 7)[first[new], torch.nonzero(new).flatten(), arm]
                        mask[hit, arm] |= 1 << i
            for arm in range(2):
                rows = torch.nonzero(mask[:, arm] > 0).flatten()
                poses[arm].append(goal[rows, arm])
                joints[arm].append(sol[rows, arm])
                masks[arm].append(mask[rows, arm])
                kept[arm] += len(rows)
            tried += batch
            if min(kept) >= count:
                break
        if min(kept) < count:
            raise RuntimeError(f"only {kept} of {count} reachable wrist poses in {tried} proposals")
        return ([torch.cat(p)[:count] for p in poses], [torch.cat(j)[:count] for j in joints],
                [torch.cat(m)[:count] for m in masks], min(kept) / tried)

    def solve_from_starts(self, goal: torch.Tensor, q_rest: torch.Tensor, low: torch.Tensor, high: torch.Tensor,
                          generator: torch.Generator, random_starts: int = 3, iters: int = 60, damping: float = 0.05,
                          rot_weight: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
        """Joint angles ((N, 15) or (N, 2, 7)) for wrist poses goal (N, 2, 7) that are not pool rows: from q_rest and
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
