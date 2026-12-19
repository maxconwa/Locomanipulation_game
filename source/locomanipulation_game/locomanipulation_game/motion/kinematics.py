"""Differentiable full-body H1-2 forward kinematics in pure PyTorch, parsed from CL_Assets URDF.

Used both for offline motion preprocessing (pelvis-frame wrist/grasp poses, foot sole heights,
tracked body trajectories) and for XSoma-style analytic tracking rewards & FK inside `wm/`.
All internal quaternions are (w, x, y, z) with w >= 0 unless explicitly suffixed `_xyzw`.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

# Unitree motor order (slots 0..26), identical to assets/h1_2.py and CL_Assets joint_limits.yaml.
ALL_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_yaw_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "torso_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# Exact left-right mirror permutation and sign flips in Unitree motor order (27 joints).
# Swaps L<->R legs (0..5 <-> 6..11) and L<->R arms (13..19 <-> 20..26), keeps torso (12).
# Negates yaw/roll joints whose rotation axes lie in or perpendicular to the XZ symmetry plane:
#   hip_yaw (z), hip_roll (x), ankle_roll (x), torso (z),
#   shoulder_roll (x), shoulder_yaw (z), wrist_roll (x), wrist_yaw (z).
MIRROR_PERM: tuple[int, ...] = (
    6, 7, 8, 9, 10, 11,
    0, 1, 2, 3, 4, 5,
    12,
    20, 21, 22, 23, 24, 25, 26,
    13, 14, 15, 16, 17, 18, 19,
)
MIRROR_SIGN: tuple[float, ...] = (
    -1.0, 1.0, -1.0, 1.0, 1.0, -1.0,   # left leg <- right leg
    -1.0, 1.0, -1.0, 1.0, 1.0, -1.0,   # right leg <- left leg
    -1.0,                              # torso_joint (z)
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,  # left arm <- right arm
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0,  # right arm <- left arm
)

# Tracked bodies for BeyondMimic / SuperMimic-style Stage-1 tracking rewards:
# 6 leg bodies (hips, knees, ankles) + 7 upper bodies (torso, shoulders, elbows, wrists).
LEG_TRACKED_BODIES: tuple[str, ...] = (
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
)
UPPER_TRACKED_BODIES: tuple[str, ...] = (
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
TRACKED_BODIES: tuple[str, ...] = LEG_TRACKED_BODIES + UPPER_TRACKED_BODIES

# Rigid offsets in child link frames (matching CL_Assets URDF and lmg_deploy/controller.py).
GRASP_OFFSET: tuple[float, float, float] = (0.231991, 0.0, 0.000625)  # in *_wrist_yaw_link
SOLE_OFFSET: tuple[float, float, float] = (0.0, 0.0, -0.045)          # in *_ankle_roll_link


def _rpy_matrix(r: float, p: float, y: float) -> torch.Tensor:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return torch.tensor(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=torch.float64,
    )


def _axis_rot(axis: tuple[float, float, float] | torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation matrix (..., 3, 3) about fixed unit axis (3,) by angle (...)."""
    if isinstance(axis, tuple):
        x, y, z = axis
    else:
        x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c, s = torch.cos(angle), torch.sin(angle)
    t = 1.0 - c
    r00, r01, r02 = t * x * x + c, t * x * y - s * z, t * x * z + s * y
    r10, r11, r12 = t * x * y + s * z, t * y * y + c, t * y * z - s * x
    r20, r21, r22 = t * x * z - s * y, t * y * z + s * x, t * z * z + c
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def matrix_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        dim=-2,
    )


def quat_wxyz_from_matrix(R: torch.Tensor) -> torch.Tensor:
    """Shepperd's method -> unit quaternion (..., 4) in wxyz with w >= 0, differentiable."""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    t0 = 1.0 + m00 + m11 + m22
    t1 = 1.0 + m00 - m11 - m22
    t2 = 1.0 - m00 + m11 - m22
    t3 = 1.0 - m00 - m11 + m22

    # Compute all 4 branches safely and select the largest-denominator branch (avoids 0/0 near 180 deg).
    s0 = torch.sqrt(t0.clamp(min=1e-12)) * 2.0
    q0 = torch.stack([0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0], dim=-1)

    s1 = torch.sqrt(t1.clamp(min=1e-12)) * 2.0
    q1 = torch.stack([(m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1], dim=-1)

    s2 = torch.sqrt(t2.clamp(min=1e-12)) * 2.0
    q2 = torch.stack([(m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2], dim=-1)

    s3 = torch.sqrt(t3.clamp(min=1e-12)) * 2.0
    q3 = torch.stack([(m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3], dim=-1)

    stacked = torch.stack([q0, q1, q2, q3], dim=-2)  # (..., 4, 4)
    idx = torch.stack([t0, t1, t2, t3], dim=-1).argmax(dim=-1)  # (...)
    q = stacked.gather(-2, idx.unsqueeze(-1).unsqueeze(-1).expand(*idx.shape, 1, 4)).squeeze(-2)
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    sign = torch.where(q[..., :1] < 0.0, -1.0, 1.0)
    return q * sign


def quat_wxyz_to_xyzw(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., 1:4], q[..., 0:1]], dim=-1)


def quat_xyzw_to_wxyz(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., 3:4], q[..., 0:3]], dim=-1)


def rot_angle_error(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    """Geodesic angle (rad) between rotation matrices R_a and R_b, shape (...), smooth & NaN-free at 0 and pi."""
    # ||R_a - R_b||_F = 2 * sqrt(2) * sin(theta / 2); eps inside sqrt avoids Inf gradient at R_a == R_b
    diff_sq = (R_a - R_b).square().sum(dim=(-1, -2))
    sin_half = torch.sqrt((diff_sq / 8.0 + 1e-12).clamp(max=1.0 - 1e-6))
    return 2.0 * torch.asin(sin_half)


def default_urdf_path() -> Path:
    import os

    repo_root = Path(__file__).resolve().parents[4]
    cl_dir = Path(os.environ.get("CL_ASSETS_DIR", repo_root / "third_party" / "CL_Assets"))
    return cl_dir / "ros_assets" / "h1_2_magpie.urdf"


class H12Kinematics:
    """Differentiable batched full-body FK for H1-2 from `pelvis` across all 27 body joints."""

    def __init__(
        self,
        urdf_path: str | Path | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        self.urdf_path = Path(urdf_path) if urdf_path is not None else default_urdf_path()
        self.device = torch.device(device)
        self.dtype = dtype

        root = ET.parse(str(self.urdf_path)).getroot()
        joint_by_name = {j.attrib["name"]: j for j in root.findall("joint")}
        # Build topological order of the 27 body joints from pelvis outward.
        self._steps: list[tuple[str, str, int, torch.Tensor, torch.Tensor, tuple[float, float, float]]] = []
        self._link_names: list[str] = ["pelvis"]
        for slot, jname in enumerate(ALL_JOINT_NAMES):
            j = joint_by_name[jname]
            parent = j.find("parent").attrib["link"]
            child = j.find("child").attrib["link"]
            orig = j.find("origin")
            xyz = [float(v) for v in orig.attrib.get("xyz", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
            rpy = [float(v) for v in orig.attrib.get("rpy", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0]
            ax_el = j.find("axis")
            ax = [float(v) for v in ax_el.attrib["xyz"].split()] if ax_el is not None else [0.0, 0.0, 1.0]
            t_vec = torch.tensor(xyz, device=self.device, dtype=self.dtype)
            r_mat = _rpy_matrix(*rpy).to(device=self.device, dtype=self.dtype)
            nrm = max(math.sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]), 1e-12)
            ax_xyz = (ax[0] / nrm, ax[1] / nrm, ax[2] / nrm)
            self._steps.append((parent, child, slot, t_vec, r_mat, ax_xyz))
            self._link_names.append(child)

        self._grasp_offset = torch.tensor(GRASP_OFFSET, device=self.device, dtype=self.dtype)
        self._sole_offset = torch.tensor(SOLE_OFFSET, device=self.device, dtype=self.dtype)

    def to(self, device: str | torch.device, dtype: torch.dtype | None = None) -> "H12Kinematics":
        self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype
        self._steps = [
            (p, c, s, t.to(self.device, self.dtype), r.to(self.device, self.dtype), a)
            for (p, c, s, t, r, a) in self._steps
        ]
        self._grasp_offset = self._grasp_offset.to(self.device, self.dtype)
        self._sole_offset = self._sole_offset.to(self.device, self.dtype)
        return self

    def fk_pelvis(self, q: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Forward kinematics of all 28 body links (pelvis + 27 child links) in the pelvis frame.

        Args:
            q: (..., 27) joint angles in Unitree motor order.
        Returns:
            dict mapping link_name -> (pos (..., 3), rot_mat (..., 3, 3)) in pelvis frame.
        """
        q = q.to(device=self.device, dtype=self.dtype)
        batch = q.shape[:-1]
        eye = torch.eye(3, device=self.device, dtype=self.dtype).expand(*batch, 3, 3)
        zeros = torch.zeros(*batch, 3, device=self.device, dtype=self.dtype)
        poses: dict[str, tuple[torch.Tensor, torch.Tensor]] = {"pelvis": (zeros, eye)}

        for parent, child, slot, t_vec, r_mat, ax_vec in self._steps:
            p_pos, p_rot = poses[parent]
            c_pos = p_pos + (p_rot @ t_vec)
            q_rot = _axis_rot(ax_vec, q[..., slot])
            c_rot = (p_rot @ r_mat) @ q_rot
            poses[child] = (c_pos, c_rot)
        return poses

    def wrist_poses_pelvis(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pos (..., 2, 3), quat_xyzw (..., 2, 4) with qw>=0) of [left, right] wrist_yaw_link in pelvis frame."""
        poses = self.fk_pelvis(q)
        lp, lR = poses["left_wrist_yaw_link"]
        rp, rR = poses["right_wrist_yaw_link"]
        pos = torch.stack([lp, rp], dim=-2)
        quat_wxyz = torch.stack([quat_wxyz_from_matrix(lR), quat_wxyz_from_matrix(rR)], dim=-2)
        return pos, quat_wxyz_to_xyzw(quat_wxyz)

    def grasp_poses_pelvis(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pos (..., 2, 3), quat_xyzw (..., 2, 4) with qw>=0) of [left, right] grasp_frame in pelvis frame."""
        poses = self.fk_pelvis(q)
        lp, lR = poses["left_wrist_yaw_link"]
        rp, rR = poses["right_wrist_yaw_link"]
        lg = lp + (lR @ self._grasp_offset)
        rg = rp + (rR @ self._grasp_offset)
        pos = torch.stack([lg, rg], dim=-2)
        quat_wxyz = torch.stack([quat_wxyz_from_matrix(lR), quat_wxyz_from_matrix(rR)], dim=-2)
        return pos, quat_wxyz_to_xyzw(quat_wxyz)

    def sole_positions_pelvis(self, q: torch.Tensor) -> torch.Tensor:
        """Return (..., 2, 3) [left, right] foot sole center positions in pelvis frame."""
        poses = self.fk_pelvis(q)
        lp, lR = poses["left_ankle_roll_link"]
        rp, rR = poses["right_ankle_roll_link"]
        ls = lp + (lR @ self._sole_offset)
        rs = rp + (rR @ self._sole_offset)
        return torch.stack([ls, rs], dim=-2)

    def tracked_bodies_pelvis(
        self,
        q: torch.Tensor,
        body_names: tuple[str, ...] = TRACKED_BODIES,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pos (..., B, 3), rot_mat (..., B, 3, 3)) of `body_names` in the pelvis frame."""
        poses = self.fk_pelvis(q)
        pos = torch.stack([poses[b][0] for b in body_names], dim=-2)
        rot = torch.stack([poses[b][1] for b in body_names], dim=-3)
        return pos, rot

    def tracked_bodies_world(
        self,
        root_pos_w: torch.Tensor,
        root_quat_wxyz: torch.Tensor,
        q: torch.Tensor,
        body_names: tuple[str, ...] = TRACKED_BODIES,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pos_w (..., B, 3), rot_w (..., B, 3, 3)) of `body_names` in world frame."""
        R_root = matrix_from_quat_wxyz(root_quat_wxyz.to(self.device, self.dtype))
        p_root = root_pos_w.to(self.device, self.dtype)
        pos_b, rot_b = self.tracked_bodies_pelvis(q, body_names)
        pos_w = p_root.unsqueeze(-2) + torch.einsum("...ij,...bj->...bi", R_root, pos_b)
        rot_w = torch.einsum("...ij,...bjk->...bik", R_root, rot_b)
        return pos_w, rot_w
