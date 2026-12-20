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
import os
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


def sort_by_torso(rows: torch.Tensor, torso: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool rows (n,) and their stored torso angles (n,), both reordered by the angle (draw_torso_pairs' input)."""
    angle, order = torch.sort(torso)
    return rows[order], angle


def draw_torso_pairs(rows: list[torch.Tensor], torso: list[torch.Tensor], tol: float, shape: tuple[int, ...],
                     generator: torch.Generator | None = None) -> list[torch.Tensor]:
    """A pool row per arm for each of shape's draws, both arms' stored torso angles within tol (rad) of each other.

    rows, torso: per arm its eligible rows and their stored torso angles (pool joints column 0), sorted by the angle
    (sort_by_torso). Each draw picks a lead arm (uniform), the lead's row uniform among its rows, then the other arm's
    row uniform among its rows whose torso angle is within tol of the lead's (the nearest one when none is). Each row
    holds the arm's goal reached with its own torso angle; the two arms share one torso, so a pair whose angles are far
    apart is often reachable by neither (ArmTargetsCommand's doc). tol <= 0: both rows uniform and independent."""
    device = rows[0].device
    if tol <= 0.0:
        return [r[torch.randint(len(r), shape, device=device, generator=generator)] for r in rows]
    n = math.prod(shape)
    lead = torch.randint(2, (n,), device=device, generator=generator)
    out = [torch.empty(n, dtype=torch.long, device=device) for _ in rows]
    for a in (0, 1):
        sel = torch.nonzero(lead == a).flatten()
        if len(sel) == 0:
            continue
        b = 1 - a
        i = torch.randint(len(rows[a]), (len(sel),), device=device, generator=generator)
        t = torso[a][i]
        angle = torso[b]
        lo = torch.searchsorted(angle, t - tol)
        hi = torch.searchsorted(angle, t + tol, right=True)
        width = hi - lo
        # an empty window: the row nearest t (the neighbours of its insertion point)
        at = torch.searchsorted(angle, t).clamp(max=len(angle) - 1)
        below = (at - 1).clamp(min=0)
        nearest = torch.where((angle[below] - t).abs() < (angle[at] - t).abs(), below, at)
        u = torch.rand(len(sel), device=device, generator=generator)
        j = torch.where(width > 0, lo + (u * width.clamp(min=1)).long().clamp(max=(width - 1).clamp(min=0)), nearest)
        out[a][sel] = rows[a][i]
        out[b][sel] = rows[b][j]
    return [o.view(shape) for o in out]


def _solve_15dof_both_step(
    q: torch.Tensor,
    goal: torch.Tensor,
    Rg: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    W12: torch.Tensor,
    w_q: torch.Tensor,
    eye_d: torch.Tensor,
    eye6_d: torch.Tensor,
    max_step: float,
    torso_center_gain: float,
    torso_p: torch.Tensor,
    torso_rot: torch.Tensor,
    torso_K: torch.Tensor,
    torso_KK: torch.Tensor,
    torso_axis: torch.Tensor,
    rots: torch.Tensor,
    K: torch.Tensor,
    KK: torch.Tensor,
    offsets: torch.Tensor,
    axes: torch.Tensor,
    eye3: torch.Tensor,
) -> torch.Tensor:
    """One batched 15-DoF two-arm coupled DLS iteration with arm-compensated torso centering."""
    n = q.shape[0]
    qt = q[:, 0]
    st = torch.sin(qt)[:, None, None]
    ct = torch.cos(qt)[:, None, None]
    R_t = torso_rot @ (eye3 + st * torso_K + (1.0 - ct) * torso_KK)
    p_t = torso_p.expand(n, 3)
    qa = q[:, 1:].reshape(n, 2, 7)
    s, c = torch.sin(qa)[..., None, None], torch.cos(qa)[..., None, None]
    local = rots @ (eye3 + s * K + (1.0 - c) * KK)
    p = p_t.unsqueeze(1).expand(n, 2, 3)
    R = R_t.unsqueeze(1).expand(n, 2, 3, 3)
    ps, Rs = [], []
    for k in range(7):
        p = p + (R @ offsets[:, k].unsqueeze(-1)).squeeze(-1)
        R = R @ local[:, :, k]
        ps.append(p)
        Rs.append(R)
    p_all, R_all = torch.stack(ps, dim=2), torch.stack(Rs, dim=2)
    e0 = torch.cat([goal[:, 0, :3] - p_all[:, 0, 6], rotation_error(Rg[:, 0], R_all[:, 0, 6])], dim=-1)
    e1 = torch.cat([goal[:, 1, :3] - p_all[:, 1, 6], rotation_error(Rg[:, 1], R_all[:, 1, 6])], dim=-1)
    err = torch.cat([e0, e1], dim=-1) * W12
    z = (R_all @ axes.unsqueeze(-1)).squeeze(-1)
    lin = torch.cross(z, p_all[:, :, 6:7] - p_all, dim=-1)
    J_arms = torch.cat([lin, z], dim=-1).transpose(-1, -2)
    z_t = (R_t @ torso_axis.unsqueeze(-1)).squeeze(-1)
    j0t = torch.cat([torch.cross(z_t, p_all[:, 0, 6] - p_t, dim=-1), z_t], dim=-1).unsqueeze(-1)
    j1t = torch.cat([torch.cross(z_t, p_all[:, 1, 6] - p_t, dim=-1), z_t], dim=-1).unsqueeze(-1)
    z67 = torch.zeros(n, 6, 7, device=q.device, dtype=q.dtype)
    J0 = torch.cat([j0t, J_arms[:, 0], z67], dim=-1)
    J1 = torch.cat([j1t, z67, J_arms[:, 1]], dim=-1)
    J = torch.cat([J0, J1], dim=1) * W12.view(1, 12, 1)
    Jw = J * w_q.view(1, 1, 15)
    dq = (Jw.transpose(-1, -2) @ torch.linalg.solve(Jw @ J.transpose(-1, -2) + eye_d, err.unsqueeze(-1))).squeeze(-1)
    # Batch both arms' 6x6 nullspace solves into one (N, 2, 6, 6) solve
    d0 = (-torso_center_gain * qt).clamp(-max_step, max_step)
    q_after = q + dq.clamp(-max_step, max_step)
    free_arms = ((q_after[:, 1:] > low[1:] + 1.0e-3) & (q_after[:, 1:] < high[1:] - 1.0e-3)).to(q.dtype).reshape(n, 2, 7)
    J_both = torch.stack([J[:, 0:6, 1:8], J[:, 6:12, 8:15]], dim=1) * free_arms.unsqueeze(2)
    v_both = torch.stack([J[:, 0:6, 0], J[:, 6:12, 0]], dim=1) * d0[:, None, None]
    dqa = -(
        J_both.transpose(-1, -2) @ torch.linalg.solve(J_both @ J_both.transpose(-1, -2) + eye6_d, v_both.unsqueeze(-1))
    ).squeeze(-1)
    res = (v_both + (J_both @ dqa.unsqueeze(-1)).squeeze(-1)).norm(dim=-1)
    v_norm = v_both.norm(dim=-1)
    rel = torch.where(v_norm > 1.0e-6, res / v_norm.clamp(min=1.0e-6), torch.zeros_like(res))
    cc = (1.0 - rel / 0.05).clamp(0.0, 1.0)
    hi_r = (high[1:].reshape(2, 7) - q_after[:, 1:].reshape(n, 2, 7)).clamp(min=0.0)
    lo_r = (q_after[:, 1:].reshape(n, 2, 7) - low[1:].reshape(2, 7)).clamp(min=0.0)
    room = torch.where(dqa >= 0.0, hi_r, lo_r)
    s_lim = torch.where(dqa.abs() > 1.0e-9, room / dqa.abs().clamp(min=1.0e-9), torch.ones_like(dqa)).amin(dim=-1)
    s_step = (max_step / dqa.abs().amax(dim=-1).clamp(min=1.0e-9)).clamp(max=1.0)
    can_cancel = torch.minimum(cc, torch.minimum(s_lim.clamp(0.0, 1.0), s_step)).amin(dim=1)
    dq_null = torch.cat([d0.unsqueeze(-1), dqa.reshape(n, 14)], dim=-1)
    dq = dq + dq_null * can_cancel.unsqueeze(-1)
    return torch.maximum(torch.minimum(q + dq.clamp(-max_step, max_step), high), low)


GRAPH_MAX_ROWS = 512  # solves of more rows (the per-step solve over all arm-mode envs) stay eager: little to gain
_GRAPH_POOL = None


def _graph_pool():
    """One memory pool for every _GraphedSolve: their replays never overlap (one stream, one at a time)."""
    global _GRAPH_POOL
    if _GRAPH_POOL is None:
        _GRAPH_POOL = torch.cuda.graph_pool_handle()
    return _GRAPH_POOL


class _GraphedSolve:
    """ArmKinematics.solve's 15-DoF both-arm fast path (its `iters` compiled steps) captured once per row count as a
    CUDA graph on static buffers; a call copies its rows in, replays, and returns a copy. One launch instead of
    iters x (the compiled step's kernels + two batched solves): a goal draw's 20-iteration solve went from about 9 ms
    to 2.6 ms (2026-12-20). The same kernels on the same row count: bit-identical to the eager path. (Padding to a
    fixed row count would not be: the batched kernels' algorithms change with the batch size, about 1e-4 rad after
    20 iterations.)"""

    def __init__(self, kin, bucket, iters, W, w_q, eye, eye6, max_step, torso_center_gain):
        dev, dt = kin.device, kin.dtype
        self.kin, self.iters = kin, iters
        self.q = torch.zeros((bucket, 15), device=dev, dtype=dt)
        self.goal = torch.zeros((bucket, 2, 7), device=dev, dtype=dt)
        self.goal[..., 3] = 1.0
        self.low = torch.zeros(15, device=dev, dtype=dt)
        self.high = torch.zeros(15, device=dev, dtype=dt)
        self.W, self.w_q, self.eye, self.eye6 = W.clone(), w_q.clone(), eye.clone(), eye6.clone()
        self.max_step, self.gain = max_step, torso_center_gain
        self.graph = None

    def _body(self):
        k = self.kin
        step = k._get_15dof_both_step()
        Rg = matrix_from_quat(self.goal[..., 3:])
        q = self.q
        for _ in range(self.iters):
            q = step(q, self.goal, Rg, self.low, self.high, self.W, self.w_q, self.eye, self.eye6, self.max_step,
                     self.gain, k.torso_p, k.torso_rot, k.torso_K, k.torso_KK, k.torso_axis, k.rots, k.K, k.KK,
                     k.offsets, k.axes, k._eye3)
        self.out = q

    def __call__(self, q0, goal, low, high):
        n = q0.shape[0]
        self.q[:n] = q0
        self.goal[:n] = goal
        self.low.copy_(low)
        self.high.copy_(high)
        if self.graph is None:
            side = torch.cuda.Stream(device=self.q.device)
            side.wait_stream(torch.cuda.current_stream(self.q.device))
            with torch.cuda.stream(side):
                for _ in range(3):  # compile and warm up outside the capture
                    self._body()
            torch.cuda.current_stream(self.q.device).wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, pool=_graph_pool()):
                self._body()
        self.graph.replay()
        return self.out[:n].clone()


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
        # Cached identity matrices & lazily compiled CUDA 15-DoF solver step (avoids per-iteration allocations and
        # fuses the 7-link FK + Jacobian + batched 2-arm nullspace into Inductor/Triton kernels on GPU).
        self._eye3 = torch.eye(3, device=device, dtype=dtype)
        self._eye6 = torch.eye(6, device=device, dtype=dtype)
        self._eye12 = torch.eye(12, device=device, dtype=dtype)
        self._compiled_15dof_step = None
        self._compile_attempted = False
        # CUDA graphs of the fast path's iteration loop, per (row bucket, iters, constants): _GraphedSolve
        self.cuda_graphs = str(device).startswith("cuda") and os.environ.get("LMG_IK_CUDA_GRAPHS", "1") != "0"
        self._graphs: dict = {}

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
        R = self.torso_rot @ (self._eye3 + s * self.torso_K + (1.0 - c) * self.torso_KK)
        return self.torso_p.expand(n, 3), R

    def links(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q (N, 15) or (N, 2, 7) -> each link's position (N, 16, 3) and rotation (N, 16, 3, 3) in the pelvis frame."""
        q_torso, q_arms, _ = self._split_q(q)
        p_t, R_t = self._torso_frame(q_torso)
        p, R = self._arm_links_from_torso(q_arms, p_t, R_t)
        n = q.shape[0]
        eye = self._eye3.expand(n, 1, 3, 3)
        ps = torch.cat([torch.zeros(n, 1, 3, device=self.device, dtype=self.dtype), p_t.unsqueeze(1),
                        p.reshape(n, 14, 3)], dim=1)
        Rs = torch.cat([eye, R_t.unsqueeze(1), R.reshape(n, 14, 3, 3)], dim=1)
        return ps, Rs

    def _arm_links_from_torso(self, q_arms: torch.Tensor, p_torso: torch.Tensor,
                              R_torso: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q_arms (N, 2, 7) from torso frame -> arm links (N, 2, 7, 3) and (N, 2, 7, 3, 3), pelvis frame."""
        s, c = torch.sin(q_arms)[..., None, None], torch.cos(q_arms)[..., None, None]
        local = self.rots @ (self._eye3 + s * self.K + (1.0 - c) * self.KK)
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
            eye = (self._eye12 if m == 12 else torch.eye(m, device=self.device, dtype=self.dtype)) * damping ** 2
            eye6 = self._eye6 * (1.0e-3 ** 2)
            # Fast path for the hot training/eval case: both arms active with torso centering.
            # Batches both arms' 6x6 nullspace solves into one (N, 2, 6, 6) solve and compiles with Inductor on CUDA.
            if active_arms == (0, 1) and torso_center_gain > 0.0:
                if (self.cuda_graphs and q.is_cuda and n <= GRAPH_MAX_ROWS and low.shape == (15,)
                        and high.shape == (15,) and not torch.cuda.is_current_stream_capturing()):
                    key = (n, iters, damping, rot_weight, max_step, torso_weight, torso_center_gain)
                    graphed = self._graphs.get(key)
                    if graphed is None:
                        graphed = self._graphs[key] = _GraphedSolve(self, key[0], iters, W_cat, w_q, eye, eye6,
                                                                    max_step, torso_center_gain)
                    return graphed(q, goal, low, high)
                step_fn = self._get_15dof_both_step()
                for _ in range(iters):
                    q = step_fn(
                        q, goal, Rg, low, high, W_cat, w_q, eye, eye6, max_step, torso_center_gain,
                        self.torso_p, self.torso_rot, self.torso_K, self.torso_KK, self.torso_axis,
                        self.rots, self.K, self.KK, self.offsets, self.axes, self._eye3,
                    )
                return q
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
        eye = self._eye6 * damping ** 2
        for _ in range(iters):
            p, R = self._arm_links(q)
            err = torch.cat([goal[..., :3] - p[:, :, 6], rotation_error(Rg, R[:, :, 6])], -1) * W
            J = self._jacobian(p, R) * W.view(6, 1)
            step = (J.transpose(-1, -2) @ torch.linalg.solve(J @ J.transpose(-1, -2) + eye, err.unsqueeze(-1)))
            q = torch.maximum(torch.minimum(q + step.squeeze(-1).clamp(-max_step, max_step), high), low)
        return q

    def _get_15dof_both_step(self):
        """Return the batched 15-DoF two-arm DLS step (torch.compiled on CUDA, eager on CPU)."""
        if self._compiled_15dof_step is not None:
            return self._compiled_15dof_step
        if not self._compile_attempted:
            self._compile_attempted = True
            if str(self.device).startswith("cuda") and hasattr(torch, "compile"):
                try:
                    self._compiled_15dof_step = torch.compile(_solve_15dof_both_step, dynamic=True)
                    return self._compiled_15dof_step
                except Exception:
                    pass
        return _solve_15dof_both_step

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

    def sample_reachable(self, count: int, box, cone_deg: float, q_rest: torch.Tensor, low: torch.Tensor,
                         high: torch.Tensor, generator: torch.Generator, random_starts: int = 3, iters: int = 60,
                         pos_tol: float = 0.01, rot_tol: float = math.radians(5.0), damping: float = 0.05,
                         rot_weight: float = 0.5, batch: int = 4096, max_batches: int = 2000,
                         drops: tuple[float, ...] = (0.0,), proposer=None
                         ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], float]:
        """Rejection sampling of each arm's reachable wrist poses, the pelvis lowered by one of drops (m, upright):
        per arm (count, 7) poses (in the stance frame), (count, 8 or 7) joint angles that reach each with the pelvis
        at its smallest drop, (count,) int64 masks of the drops (bit i: drops[i]) it is reached at, and the share of
        proposals kept. A proposal (from proposer(batch) -> (batch, 2, 7)) is reached at drop d when damped least
        squares from q_rest or one of random_starts random configurations in [low, high] ends within pos_tol and
        rot_tol of it raised by d, inside [low, high], with no self-collision (the other arm at q_rest); it is kept
        when reached at some drop. The kept poses are uniform over the reachable part of the proposal."""
        if proposer is None:
            raise ValueError("sample_reachable requires a proposer callable (batch) -> (batch, 2, 7)")
        q_rest = q_rest.to(self.device, self.dtype)
        if bool(self.collides(q_rest.unsqueeze(0))[0]):
            raise RuntimeError("the rest pose reads as a self-collision: the collision spheres are wrong")
        has_torso = (q_rest.ndim == 1 and q_rest.shape[0] == 15)
        starts = 1 + random_starts
        poses, joints, masks, kept, tried = [[], []], [[], []], [[], []], [0, 0], 0
        for _ in range(max_batches):
            goal = proposer(batch)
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
                        first = good.float().argmax(dim=0)
                        hit = good.any(dim=0)
                        new = hit & (mask[:, arm] == 0)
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

    def solve_best(self, goal: torch.Tensor, starts: torch.Tensor, low: torch.Tensor, high: torch.Tensor,
                   iters: int = 60, damping: float = 0.05, rot_weight: float = 0.5
                   ) -> tuple[torch.Tensor, torch.Tensor]:
        """Joint angles (N, 15) for wrist poses goal (N, 2, 7): iters solve iterations from each of starts (S, N, 15),
        per row the solution of least cost: both wrists' position error plus rot_weight x their rotation error (m),
        plus 1e-3 x |torso_joint| (rad); the earliest start on a tie. And the chosen start's index (N,). Used for a new
        goal's solution from both the goal pool's rows and the last solution. No self-collision term (solve_from_starts
        has one): lmg_deploy, which mirrors this choice, has no collision model."""
        s, n = starts.shape[:2]
        goals = goal.to(self.device, self.dtype).repeat(s, 1, 1)
        q = self.solve(goals, starts.reshape(s * n, 15).to(self.dtype), low, high, iters=iters, damping=damping,
                       rot_weight=rot_weight)
        p, R = self._arm_links(q)
        pos = (p[:, :, 6] - goals[..., :3]).norm(dim=-1)
        rot = rotation_error(matrix_from_quat(goals[..., 3:]), R[:, :, 6]).norm(dim=-1)
        cost = ((pos + rot_weight * rot).sum(dim=1) + 1.0e-3 * q[:, 0].abs()).view(s, n)
        best = cost.argmin(dim=0)
        return q.view(s, n, 15)[best, torch.arange(n, device=self.device)], best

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
