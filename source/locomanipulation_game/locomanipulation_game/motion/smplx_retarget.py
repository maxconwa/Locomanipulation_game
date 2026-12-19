"""Closed-form SO(3) kinematic retargeting from raw SMPL-X N AMASS (`*_stageii.npz`) to Unitree H1-2.

Uses exact basis transformation between SMPL-X local coordinates (X=left, Y=up, Z=forward) and
H1-2 URDF coordinates (X=forward, Y=left, Z=up), exact intrinsic Euler decompositions matching
`h1_2_magpie.urdf`'s revolute joint axes (including the ±15 deg shoulder cant and 90 deg elbow
zero-offset), leg-length stride scaling, and `H12Kinematics` foot-sole re-grounding.

NOTE: AMASS is non-commercial / no redistribution. Never commit raw or derived AMASS files.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from .dataset import RawClip, ensure_quat_continuity
from .kinematics import H12Kinematics

# Pure proper rotation (det = +1): SMPL-X (X=left, Y=up, Z=forward) -> H1-2 (X=forward, Y=left, Z=up)
_C_SMPLX_TO_H12 = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
_C_T = _C_SMPLX_TO_H12.T
_SHOULDER_CANT = 0.2618  # 15 deg from h1_2_magpie.urdf
_R_OFF_L = R.from_euler("X", +np.pi / 2.0).as_matrix()
_R_OFF_R = R.from_euler("X", -np.pi / 2.0).as_matrix()
_R_CANT_L_INV = R.from_euler("X", -_SHOULDER_CANT).as_matrix()
_R_CANT_R_INV = R.from_euler("X", +_SHOULDER_CANT).as_matrix()

# Default H1-2 / average adult human leg-length ratio for stride scaling
DEFAULT_STRIDE_SCALE = 0.96


def _smplx_rotvec_to_h12_mat(rotvec: np.ndarray) -> np.ndarray:
    """Convert SMPL-X local axis-angle `(T, 3)` to H1-2 local `(T, 3, 3)` rotation matrix."""
    return _C_SMPLX_TO_H12 @ R.from_rotvec(rotvec).as_matrix() @ _C_T


def retarget_smplx_npz(
    path: str | Path,
    kin: H12Kinematics | None = None,
    stride_scale: float = DEFAULT_STRIDE_SCALE,
    min_duration_s: float = 2.0,
) -> RawClip | None:
    """Retarget one raw SMPL-X N `*_stageii.npz` file into a `RawClip` in H1-2 Unitree motor order.

    Returns `None` if the file lacks SMPL-X N keys, is too short, or contains non-finite data.
    """
    p = Path(path)
    try:
        with np.load(str(p), allow_pickle=True) as d:
            keys = set(d.files)
            if not {"trans", "root_orient", "pose_body", "mocap_frame_rate"}.issubset(keys):
                return None
            fps = float(np.asarray(d["mocap_frame_rate"]).reshape(-1)[0])
            if not np.isfinite(fps) or fps < 15.0 or fps > 500.0:
                return None
            trans = np.asarray(d["trans"], dtype=np.float64)
            ro = np.asarray(d["root_orient"], dtype=np.float64)
            pb = np.asarray(d["pose_body"], dtype=np.float64)
    except Exception:
        return None

    if trans.ndim != 2 or trans.shape[1] != 3 or ro.shape != trans.shape or pb.ndim != 2 or pb.shape[1] < 63:
        return None
    T = len(trans)
    if T < int(round(min_duration_s * fps)):
        return None
    if not (np.isfinite(trans).all() and np.isfinite(ro).all() and np.isfinite(pb[:, :63]).all()):
        return None

    # Pre-downsample ultra-high-rate clips (>125 Hz) cleanly before Euler decomposition for speed
    if fps > 125.0:
        stride = int(round(fps / 100.0))
        if stride > 1:
            trans = trans[::stride]
            ro = ro[::stride]
            pb = pb[::stride]
            fps = fps / stride
            T = len(trans)
            if T < int(round(min_duration_s * fps)):
                return None

    pb = pb[:, :63].reshape(T, 21, 3)

    # Root orientation: H1-2 local -> world is R_smplx_root @ C^T
    R_root = R.from_rotvec(ro).as_matrix() @ _C_T
    q_xyzw = R.from_matrix(R_root).as_quat()
    q_wxyz = np.concatenate([q_xyzw[:, 3:4], q_xyzw[:, :3]], axis=-1)
    q_wxyz /= np.linalg.norm(q_wxyz, axis=-1, keepdims=True).clip(min=1e-12)
    q_wxyz = ensure_quat_continuity(q_wxyz)

    q = np.zeros((T, 27), dtype=np.float64)

    # Legs (12 DoF): hip_yaw(Z) -> hip_pitch(Y) -> hip_roll(X); knee(Y); ankle_pitch(Y) -> ankle_roll(X)
    for j_hip, j_knee, j_ank, off in ((0, 3, 6, 0), (1, 4, 7, 6)):
        q[:, off : off + 3] = R.from_matrix(_smplx_rotvec_to_h12_mat(pb[:, j_hip])).as_euler("ZYX")
        q[:, off + 3] = R.from_matrix(_smplx_rotvec_to_h12_mat(pb[:, j_knee])).as_euler("YXZ")[:, 0]
        e_ank = R.from_matrix(_smplx_rotvec_to_h12_mat(pb[:, j_ank])).as_euler("YXZ")
        q[:, off + 4] = e_ank[:, 0]
        q[:, off + 5] = e_ank[:, 1]

    # Torso (1 DoF): spine1(2) @ spine2(5) @ spine3(8) -> Z yaw
    R_sp = _smplx_rotvec_to_h12_mat(pb[:, 2]) @ _smplx_rotvec_to_h12_mat(pb[:, 5]) @ _smplx_rotvec_to_h12_mat(pb[:, 8])
    q[:, 12] = R.from_matrix(R_sp).as_euler("ZXY")[:, 0]

    # Arms (14 DoF): collar(12/13) @ shoulder(15/16), elbow(17/18), wrist(19/20)
    arm_specs = (
        (+1.0, _R_OFF_L, _R_CANT_L_INV, 12, 15, 17, 19, 13),
        (-1.0, _R_OFF_R, _R_CANT_R_INV, 13, 16, 18, 20, 20),
    )
    for sgn, R_off, R_cant_inv, j_col, j_sh, j_el, j_wr, off in arm_specs:
        R_sh = _smplx_rotvec_to_h12_mat(pb[:, j_col]) @ _smplx_rotvec_to_h12_mat(pb[:, j_sh])
        e_sh = R.from_matrix(R_cant_inv @ R_sh @ R_off).as_euler("YXZ")
        q[:, off + 0] = e_sh[:, 0]
        q[:, off + 1] = e_sh[:, 1] + sgn * _SHOULDER_CANT
        q[:, off + 2] = e_sh[:, 2]

        R_el_arm = R_off.T @ _smplx_rotvec_to_h12_mat(pb[:, j_el]) @ R_off
        e_el = R.from_matrix(R_el_arm).as_euler("YZX")
        q[:, off + 3] = np.pi / 2.0 + e_el[:, 0]

        R_wr_arm = R_off.T @ _smplx_rotvec_to_h12_mat(pb[:, j_wr]) @ R_off
        e_wr = R.from_matrix(R_wr_arm).as_euler("XYZ")
        q[:, off + 4] = e_wr[:, 0] + e_el[:, 2]
        q[:, off + 5] = e_wr[:, 1]
        q[:, off + 6] = e_wr[:, 2]

    # Stride-scale XY root trajectory & re-ground feet via exact H1-2 FK
    pos = trans.copy()
    pos[:, :2] = pos[0:1, :2] + (pos[:, :2] - pos[0:1, :2]) * stride_scale
    if kin is None:
        kin = H12Kinematics(device="cpu", dtype=torch.float64)
    soles_b = kin.sole_positions_pelvis(torch.from_numpy(q)).numpy()
    soles_w = pos[:, None, :] + np.einsum("tij,tkj->tki", R_root, soles_b)
    low_z = np.minimum(soles_w[:, 0, 2], soles_w[:, 1, 2])
    pos[:, 2] -= float(np.percentile(low_z, 5))

    # Build relative dataset/clip name without leaking absolute host path
    parts = p.parts
    tag = "/".join(parts[-3:]) if len(parts) >= 3 else p.stem
    return RawClip(
        name=f"amass_{tag[:-4] if tag.endswith('.npz') else tag}",
        source="amass",
        fps=fps,
        root_pos_w=pos,
        root_quat_wxyz=q_wxyz,
        joint_pos=q,
    )
