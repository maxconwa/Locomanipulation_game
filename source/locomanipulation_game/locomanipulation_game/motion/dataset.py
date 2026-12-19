"""Unified motion dataset loader, resampler, limit/collision filter, command extractor, and binary packer.

Supports:
  - Unitree LAFAN1 H1-2 CSV clips (30 Hz, 34 columns: root xyz, quat xyzw, 27 joints Unitree order)
  - Internal AMASS `h12_amass` `.npz` clips (50 Hz, keys: fps, joint_names, joint_pos, root_pos_w, root_quat_w wxyz)
  - Left-right bilateral mirroring (removes LAFAN1's curved-room bias & doubles data)
  - Gentle speed-scale time-stretching (e.g. 0.6x walks to densify [0.2, 0.5] m/s)
  - Synthetic pre-pose -> natural upright stand transition clips & stationary arm-reach clips

All derived caches must be written under `logs/` or `/tmp` (never committed to git).
"""

from __future__ import annotations

import dataclasses
import glob
import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_dilation, gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from .kinematics import (
    ALL_JOINT_NAMES,
    GRASP_OFFSET,
    MIRROR_PERM,
    MIRROR_SIGN,
    SOLE_OFFSET,
    TRACKED_BODIES,
    H12Kinematics,
    default_urdf_path,
)

# Paper-v0 default/pre-pose leg stance and LAFAN1 natural upright standing stance.
PREPOSE_DEFAULT_Q = np.zeros(27, dtype=np.float64)
PREPOSE_DEFAULT_Q[[1, 7]] = -0.375  # hip_pitch
PREPOSE_DEFAULT_Q[[3, 9]] = 0.697   # knee
PREPOSE_DEFAULT_Q[[4, 10]] = -0.322 # ankle_pitch

UPRIGHT_STAND_Q = np.zeros(27, dtype=np.float64)
UPRIGHT_STAND_Q[[1, 7]] = -0.155    # hip_pitch
UPRIGHT_STAND_Q[[3, 9]] = 0.300     # natural LAFAN1 upright knee (~0.30 rad)
UPRIGHT_STAND_Q[[4, 10]] = -0.145   # ankle_pitch

# GOLEM velocity e-stop thresholds (rad/s) matching golem_safety.py::GOLEM_RATES (slots 0..26).
GOLEM_VEL_LIMITS = np.array(
    [
        23.0, 23.0, 23.0, 14.0, 27.0, 27.0,   # left leg
        23.0, 23.0, 23.0, 14.0, 27.0, 27.0,   # right leg
        23.0,                                 # torso
        9.0, 9.0, 20.0, 20.0, 31.4, 31.4, 31.4,  # left arm
        9.0, 9.0, 20.0, 20.0, 31.4, 31.4, 31.4,  # right arm
    ],
    dtype=np.float64,
)


def _load_module_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_measured_target_limits() -> tuple[np.ndarray, np.ndarray]:
    """Return (lo, hi) shape (27,) rad from CL_Assets 2026-12-15 measured target_envelope."""
    limits_py = Path(__file__).resolve().parents[1] / "assets" / "h1_2_limits.py"
    mod = _load_module_by_path("motion_h12_limits", limits_py)
    stops = mod.load_stops()
    env = mod.target_envelope(stops)
    lo = np.array([env[n][0] for n in ALL_JOINT_NAMES], dtype=np.float64)
    hi = np.array([env[n][1] for n in ALL_JOINT_NAMES], dtype=np.float64)
    return lo, hi


def load_curobo_collider(device: str = "cpu"):
    """Load ArmKinematics (pure PyTorch, no Isaac) for exact cuRobo Magpie sphere collision checks."""
    arm_kin_py = Path(__file__).resolve().parents[1] / "tasks" / "locomanip_marl" / "mdp" / "arm_kinematics.py"
    mod = _load_module_by_path("motion_arm_kinematics", arm_kin_py)
    urdf = default_urdf_path()
    curobo = urdf.parents[1] / "curobo_assets" / "h1_2_magpie_curobo.yml"
    return mod.ArmKinematics(urdf=urdf, curobo_yml=curobo, device=device)


@dataclasses.dataclass
class RawClip:
    """Unprocessed clip at native fps in unified coordinates (root_quat in wxyz)."""

    name: str
    source: str                 # "lafan1" | "amass" | "synthetic"
    fps: float
    root_pos_w: np.ndarray      # (T, 3) float64
    root_quat_wxyz: np.ndarray  # (T, 4) float64, unit, w >= 0
    joint_pos: np.ndarray       # (T, 27) float64, Unitree motor order


@dataclasses.dataclass
class PreprocessCfg:
    """Filtering, command-extraction, and augmentation configuration."""

    target_fps: float = 100.0
    # Upright / style segment filter
    pelvis_z_min: float = 0.72
    pelvis_z_max: float = 1.18
    max_tilt_deg: float = 22.0
    max_pitch_deg: float = 20.0
    max_vx: float = 1.25
    max_vy: float = 0.75
    max_wz: float = 1.60
    max_golem_vel_ratio: float = 0.90
    min_segment_s: float = 2.0
    bad_dilate_s: float = 0.15
    # Command extraction (zero-phase smoothing matching tau=0.5 s low-pass bandwidth)
    cmd_smooth_sigma_s: float = 0.15   # Gaussian sigma ~0.15 s -> ~0.5 s effective window
    zero_cmd_eps: float = 0.03
    # Foot contact detection for contact-aligned gait phase
    contact_sole_z_max: float = 0.030
    contact_sole_vel_max: float = 0.18
    # Augmentation
    mirror: bool = True
    time_stretch_walks: float = 0.60   # 0 to disable; creates 0.6x slow copies of clean walk segments
    check_curobo_collision: bool = True
    collision_buffer_m: float = 0.0


def load_lafan1_csv(path: str | Path) -> RawClip:
    """Load one Unitree LAFAN1 H1-2 CSV (30 Hz, 34 columns: xyz, quat xyzw, 27 joints)."""
    p = Path(path)
    arr = np.loadtxt(str(p), delimiter=",", dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 34:
        raise ValueError(f"{p}: expected 34 columns for H1-2 LAFAN1 CSV, got {arr.shape}")
    pos = arr[:, 0:3]
    q_xyzw = arr[:, 3:7]
    q_wxyz = np.concatenate([q_xyzw[:, 3:4], q_xyzw[:, 0:3]], axis=-1)
    q_wxyz /= np.linalg.norm(q_wxyz, axis=-1, keepdims=True).clip(min=1e-12)
    q_wxyz = ensure_quat_continuity(q_wxyz)
    return RawClip(
        name=p.stem,
        source="lafan1",
        fps=30.0,
        root_pos_w=pos,
        root_quat_wxyz=q_wxyz,
        joint_pos=arr[:, 7:34],
    )


def load_amass_npz(path: str | Path) -> RawClip:
    """Load one retargeted internal AMASS H1-2 .npz clip (tools/amass `clips/` or `h12_amass` schema)."""
    p = Path(path)
    with np.load(str(p), allow_pickle=False) as d:
        keys = set(d.files)
        if "fps" not in keys or "joint_pos" not in keys:
            raise ValueError(
                f"{p}: not a retargeted H1-2 clip (found keys {sorted(keys)[:8]}). "
                "Raw SMPL-X AMASS files (*_stageii.npz) must be retargeted to H1-2 first."
            )
        fps = float(np.asarray(d["fps"]).reshape(-1)[0])
        q_raw = np.asarray(d["joint_pos"], dtype=np.float64)
        if "joint_names" in keys:
            jnames = tuple(str(x) for x in d["joint_names"])
            if jnames != ALL_JOINT_NAMES:
                idx = [jnames.index(n) for n in ALL_JOINT_NAMES]
                q = q_raw[:, idx]
            else:
                q = q_raw
        else:
            if q_raw.shape[1] != len(ALL_JOINT_NAMES):
                raise ValueError(f"{p}: joint_pos has {q_raw.shape[1]} cols, expected {len(ALL_JOINT_NAMES)}")
            q = q_raw
        pos_key = "root_pos_w" if "root_pos_w" in keys else "root_pos"
        quat_key = "root_quat_w" if "root_quat_w" in keys else "root_quat"
        pos = np.asarray(d[pos_key], dtype=np.float64)
        q_wxyz = np.asarray(d[quat_key], dtype=np.float64)
    q_wxyz /= np.linalg.norm(q_wxyz, axis=-1, keepdims=True).clip(min=1e-12)
    q_wxyz = ensure_quat_continuity(q_wxyz)
    return RawClip(
        name=p.stem,
        source="amass",
        fps=fps,
        root_pos_w=pos,
        root_quat_wxyz=q_wxyz,
        joint_pos=q,
    )


def ensure_quat_continuity(q_wxyz: np.ndarray) -> np.ndarray:
    """Flip consecutive quaternions so dot(q[t], q[t+1]) >= 0 (prevents SLERP long-way wraps)."""
    out = q_wxyz.copy()
    if len(out) == 0:
        return out
    if out[0, 0] < 0.0:
        out[0] = -out[0]
    dots = np.sum(out[:-1] * out[1:], axis=-1)
    flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    out[1:] *= flips[:, None]
    return out


def mirror_raw_clip(clip: RawClip) -> RawClip:
    """Exact left-right reflection across the world XZ plane."""
    pos = clip.root_pos_w.copy()
    pos[:, 1] *= -1.0
    # Reflection across XZ flips roll (x) and yaw (z), keeps pitch (y) -> (w, -x, y, -z).
    qw = clip.root_quat_wxyz.copy()
    qw[:, 1] *= -1.0
    qw[:, 3] *= -1.0
    qw = ensure_quat_continuity(qw)
    perm = np.asarray(MIRROR_PERM, dtype=np.int64)
    sign = np.asarray(MIRROR_SIGN, dtype=np.float64)
    q = clip.joint_pos[:, perm] * sign[None, :]
    return RawClip(
        name=f"{clip.name}_mirror",
        source=clip.source,
        fps=clip.fps,
        root_pos_w=pos,
        root_quat_wxyz=qw,
        joint_pos=q,
    )


def resample_clip(
    clip: RawClip,
    target_fps: float = 100.0,
    speed_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample a RawClip to `target_fps` with optional time-stretch `speed_scale` (<1 = slower).

    Returns at `target_fps`:
        root_pos_w (T, 3), root_quat_wxyz (T, 4), root_lin_vel_w (T, 3),
        root_ang_vel_w (T, 3), joint_pos (T, 27), joint_vel (T, 27).
    """
    n_in = len(clip.root_pos_w)
    if n_in < 4:
        raise ValueError(f"Clip {clip.name} too short ({n_in} frames)")
    t_in = np.arange(n_in, dtype=np.float64) / (clip.fps * speed_scale)
    dur = t_in[-1]
    n_out = int(math.floor(dur * target_fps)) + 1
    t_out = np.arange(n_out, dtype=np.float64) / target_fps
    t_out = np.clip(t_out, 0.0, dur)

    cs_pos = CubicSpline(t_in, clip.root_pos_w, axis=0, bc_type="not-a-knot")
    pos = cs_pos(t_out)
    lin_vel_w = cs_pos(t_out, 1)

    cs_q = CubicSpline(t_in, clip.joint_pos, axis=0, bc_type="not-a-knot")
    q = cs_q(t_out)
    qd = cs_q(t_out, 1)

    q_xyzw_in = np.concatenate([clip.root_quat_wxyz[:, 1:4], clip.root_quat_wxyz[:, 0:1]], axis=-1)
    slerp = Slerp(t_in, Rotation.from_quat(q_xyzw_in))
    rots_out = slerp(t_out)
    q_xyzw_out = rots_out.as_quat()
    q_wxyz = np.concatenate([q_xyzw_out[:, 3:4], q_xyzw_out[:, 0:3]], axis=-1)
    q_wxyz = ensure_quat_continuity(q_wxyz)

    # World-frame angular velocity from relative rotation over 1 step (central difference).
    dt = 1.0 / target_fps
    R_out = rots_out.as_matrix()  # (T, 3, 3)
    ang_vel_w = np.zeros((n_out, 3), dtype=np.float64)
    if n_out >= 3:
        dR = np.einsum("tij,tkj->tik", R_out[2:], R_out[:-2])  # R(t+1) R(t-1)^T
        ang_vel_w[1:-1] = Rotation.from_matrix(dR).as_rotvec() / (2.0 * dt)
        ang_vel_w[0] = Rotation.from_matrix(R_out[1] @ R_out[0].T).as_rotvec() / dt
        ang_vel_w[-1] = Rotation.from_matrix(R_out[-1] @ R_out[-2].T).as_rotvec() / dt
    elif n_out == 2:
        w = Rotation.from_matrix(R_out[1] @ R_out[0].T).as_rotvec() / dt
        ang_vel_w[:] = w

    return pos, q_wxyz, lin_vel_w, ang_vel_w, q, qd


def extract_velocity_commands(
    root_pos_w: np.ndarray,
    root_quat_wxyz: np.ndarray,
    root_lin_vel_w: np.ndarray,
    fps: float = 100.0,
    smooth_sigma_s: float = 0.15,
    zero_cmd_eps: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract heading-frame planar velocity + yaw rate commands `(T, 3)` = `(vx, vy, wz)`.

    Uses zero-phase Gaussian smoothing (`smooth_sigma_s`) to match the bandwidth of deployed
    `command_filter_tau = 0.5 s` low-pass commands without introducing causal phase lag.
    Also returns raw instantaneous heading-frame velocity `(T, 3)`.
    """
    q_xyzw = np.concatenate([root_quat_wxyz[:, 1:4], root_quat_wxyz[:, 0:1]], axis=-1)
    R = Rotation.from_quat(q_xyzw).as_matrix()
    yaw = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    cy, sy = np.cos(yaw), np.sin(yaw)
    vx_raw = cy * root_lin_vel_w[:, 0] + sy * root_lin_vel_w[:, 1]
    vy_raw = -sy * root_lin_vel_w[:, 0] + cy * root_lin_vel_w[:, 1]
    wz_raw = np.gradient(yaw, 1.0 / fps)
    raw = np.stack([vx_raw, vy_raw, wz_raw], axis=-1)

    sigma_frames = max(0.0, smooth_sigma_s * fps)
    if sigma_frames > 0.25 and len(raw) >= 5:
        cmd = gaussian_filter1d(raw, sigma=sigma_frames, axis=0, mode="nearest")
    else:
        cmd = raw.copy()

    still = np.linalg.norm(cmd, axis=-1) < zero_cmd_eps
    cmd[still] = 0.0
    return cmd, raw


def extract_contact_gait_phase(
    sole_pos_w: np.ndarray,
    cmd_vel: np.ndarray,
    fps: float = 100.0,
    sole_z_max: float = 0.030,
    sole_vel_max: float = 0.18,
    zero_cmd_eps: float = 0.03,
    stance_ratio: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract contact-aligned gait phase `(T, 2)` in [0, 1) and binary foot contact mask `(T, 2)`.

    Matches `mdp/legs_rewards.py` convention:
      - `[0, stance_ratio)` = stance, `[stance_ratio, 1.0)` = swing;
      - `0.0` for both feet when standing (`||cmd|| < zero_cmd_eps` and both feet grounded).
    """
    T = len(sole_pos_w)
    dt = 1.0 / fps
    sole_vel_xy = np.linalg.norm(np.gradient(sole_pos_w[:, :, :2], dt, axis=0), axis=-1)  # (T, 2)
    contact = (sole_pos_w[:, :, 2] <= sole_z_max) & (sole_vel_xy <= sole_vel_max)

    # Morphological debounce (remove <40 ms contact glitches)
    min_run = max(2, int(round(0.04 * fps)))
    for foot in (0, 1):
        c = contact[:, foot].copy()
        padded = np.concatenate([[~c[0]], c, [~c[-1]]])
        edges = np.where(padded[1:] != padded[:-1])[0]
        for s, e in zip(edges[:-1], edges[1:]):
            if (e - s) < min_run:
                c[s:e] = ~c[s]
        contact[:, foot] = c

    phase = np.zeros((T, 2), dtype=np.float64)
    is_stand = (np.linalg.norm(cmd_vel, axis=-1) < zero_cmd_eps) & contact[:, 0] & contact[:, 1]

    for foot in (0, 1):
        c = contact[:, foot]
        padded = np.concatenate([[~c[0]], c, [~c[-1]]])
        edges = np.where(padded[1:] != padded[:-1])[0]
        for s, e in zip(edges[:-1], edges[1:]):
            L = max(1, e - s)
            u = np.linspace(0.0, 1.0, L, endpoint=False)
            if c[s]:
                # Stance interval -> [0, stance_ratio)
                phase[s:e, foot] = u * stance_ratio
            else:
                # Swing interval -> [stance_ratio, 1.0)
                phase[s:e, foot] = stance_ratio + u * (1.0 - stance_ratio)

    phase[is_stand] = 0.0
    return phase, contact.astype(np.float32)


def generate_prepose_and_stand_clips(
    kin: H12Kinematics,
    lo_lim: np.ndarray,
    hi_lim: np.ndarray,
    fps: float = 100.0,
    seed: int = 42,
    n_prepose_transitions: int = 12,
    n_stand_reaches: int = 12,
) -> list[RawClip]:
    """Generate clean 100 Hz synthetic clips for:
      1. Smooth pre-pose (Paper-v0 bent knee 0.697 rad + realistic jitter) -> natural LAFAN1 upright
         stand (~0.30 rad knee) over 1.5 s minimum-jerk ramp, followed by 5-8 s calm standing hold.
      2. Stationary upright stands (6-10 s) with smooth upper-body reaching moves (covering prep,
         forward table reaches, and asymmetric single-arm moves with zero foot motion).
    """
    rng = np.random.default_rng(seed)
    clips: list[RawClip] = []
    q_default = np.clip(PREPOSE_DEFAULT_Q, lo_lim, hi_lim)
    q_upright = np.clip(UPRIGHT_STAND_Q, lo_lim, hi_lim)

    def _ground_root_z(q_traj: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            soles = kin.sole_positions_pelvis(torch.as_tensor(q_traj, dtype=torch.float32)).cpu().numpy()
        min_z = np.minimum(soles[:, 0, 2], soles[:, 1, 2])
        root_pos = np.zeros((len(q_traj), 3), dtype=np.float64)
        root_pos[:, 2] = -min_z
        return root_pos

    def _min_jerk(u: np.ndarray) -> np.ndarray:
        return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5

    # 1. Pre-pose -> natural upright stand transitions (eliminates 0.5-0.8 rad first-step engage jump)
    for k in range(n_prepose_transitions):
        q0 = q_default.copy()
        if k > 0:
            # Realistic deploy pre-pose joint jitter matching PREPOSE_JOINT_RANGES (smaller & symmetric-safe)
            q0[[4, 10]] += rng.uniform(-0.15, 0.10, size=2)   # ankle pitch
            q0[[5, 11]] += rng.uniform(-0.05, 0.05, size=2)   # ankle roll
            q0[[3, 9]] += rng.uniform(-0.08, 0.12, size=2)    # knee
            q0[[1, 7]] += rng.uniform(-0.06, 0.06, size=2)    # hip pitch
            q0[13:27] += rng.uniform(-0.10, 0.10, size=14)    # arms
        q0 = np.clip(q0, lo_lim + 0.02, hi_lim - 0.02)

        q1 = q_upright.copy()
        # Slight natural variation in upright standing knee [0.25, 0.40] rad
        knee = float(rng.uniform(0.25, 0.40)) if k > 0 else 0.30
        q1[[3, 9]] = knee
        q1[[1, 7]] = -0.52 * knee
        q1[[4, 10]] = -0.48 * knee
        q1 = np.clip(q1, lo_lim + 0.02, hi_lim - 0.02)

        ramp_s = float(rng.uniform(1.2, 2.0))
        hold_s = float(rng.uniform(5.0, 8.0))
        n_ramp = int(round(ramp_s * fps))
        n_hold = int(round(hold_s * fps))
        s = _min_jerk(np.linspace(0.0, 1.0, n_ramp))[:, None]
        q_traj = np.concatenate([q0[None, :] * (1.0 - s) + q1[None, :] * s, np.repeat(q1[None, :], n_hold, axis=0)], 0)
        root_pos = _ground_root_z(q_traj)
        root_quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (len(q_traj), 1))
        clips.append(RawClip(f"syn_prepose_engage_{k:02d}", "synthetic", fps, root_pos, root_quat, q_traj))

    # 2. Stationary upright stands with smooth arm reaching moves (including prep/tabletop postures)
    arm_waypoints = [
        np.zeros(15, dtype=np.float64),  # rest
        # Natural forward reach / prep-like posture (both arms forward, elbows bent)
        np.array([0.0, -0.45, 0.25, 0.15, -0.80, 0.0, 0.0, 0.0, -0.45, -0.25, -0.15, -0.80, 0.0, 0.0, 0.0]),
        # High reach
        np.array([0.0, -1.05, 0.30, 0.20, -0.55, 0.1, 0.0, 0.0, -1.05, -0.30, -0.20, -0.55, -0.1, 0.0, 0.0]),
        # Left reach forward + right at prep, mild torso yaw
        np.array([0.20, -0.85, 0.15, -0.15, -0.40, 0.2, 0.1, 0.2, -0.35, -0.25, -0.10, -0.85, 0.0, 0.0, 0.0]),
        # Right reach forward + left at prep, mild torso yaw
        np.array([-0.20, -0.35, 0.25, 0.10, -0.85, 0.0, 0.0, 0.0, -0.85, -0.15, 0.15, -0.40, -0.2, 0.1, -0.2]),
        # Low tabletop reach
        np.array([0.0, -0.20, 0.20, 0.05, -0.45, 0.0, 0.25, 0.0, -0.20, -0.20, -0.05, -0.45, 0.0, 0.25, 0.0]),
    ]
    for k in range(n_stand_reaches):
        knee = float(rng.uniform(0.25, 0.42))
        q_base = q_upright.copy()
        q_base[[3, 9]] = knee
        q_base[[1, 7]] = -0.52 * knee
        q_base[[4, 10]] = -0.48 * knee

        segs = []
        n_moves = 3
        prev_u = arm_waypoints[0].copy()
        for m in range(n_moves):
            wp = arm_waypoints[int(rng.integers(len(arm_waypoints)))].copy()
            wp += rng.uniform(-0.18, 0.18, size=15)
            wp = np.clip(wp, lo_lim[12:27] + 0.05, hi_lim[12:27] - 0.05)
            n_move = int(round(rng.uniform(1.2, 2.0) * fps))
            n_hold = int(round(rng.uniform(1.5, 2.5) * fps))
            s = _min_jerk(np.linspace(0.0, 1.0, n_move))[:, None]
            u_move = prev_u[None, :] * (1.0 - s) + wp[None, :] * s
            u_hold = np.repeat(wp[None, :], n_hold, axis=0)
            u_all = np.concatenate([u_move, u_hold], axis=0)
            q_seg = np.repeat(q_base[None, :], len(u_all), axis=0)
            q_seg[:, 12:27] = u_all
            segs.append(q_seg)
            prev_u = wp
        q_traj = np.clip(np.concatenate(segs, axis=0), lo_lim, hi_lim)
        root_pos = _ground_root_z(q_traj)
        root_quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (len(q_traj), 1))
        clips.append(RawClip(f"syn_stand_reach_{k:02d}", "synthetic", fps, root_pos, root_quat, q_traj))

    return clips


def process_clip_to_segments(
    clip: RawClip,
    cfg: PreprocessCfg,
    kin: H12Kinematics,
    lo_lim: np.ndarray,
    hi_lim: np.ndarray,
    collider=None,
    speed_scale: float = 1.0,
) -> list[dict[str, np.ndarray | str]]:
    """Resample, clamp, ground-align, FK-annotate, filter, and extract contiguous clean segments."""
    pos, q_wxyz, lin_vel_w, ang_vel_w, q_raw, qd = resample_clip(
        clip, target_fps=cfg.target_fps, speed_scale=speed_scale
    )
    T = len(pos)
    dt = 1.0 / cfg.target_fps

    # Enforce 2026-12-16 measured target limits BEFORE computing FK and velocities.
    q = np.clip(q_raw, lo_lim[None, :], hi_lim[None, :])
    qd = np.gradient(q, dt, axis=0)

    # Full-body FK in chunks (memory-safe on CPU/GPU)
    q_t = torch.as_tensor(q, dtype=torch.float32, device=kin.device)
    with torch.no_grad():
        soles_b = kin.sole_positions_pelvis(q_t).cpu().numpy()              # (T, 2, 3)
        wrist_pos_b, wrist_quat_b = kin.wrist_poses_pelvis(q_t)             # (T, 2, 3), (T, 2, 4) xyzw
        wrist_pos_b = wrist_pos_b.cpu().numpy()
        wrist_quat_b = wrist_quat_b.cpu().numpy()
        body_pos_b, body_rot_b = kin.tracked_bodies_pelvis(q_t, TRACKED_BODIES)
        body_pos_b = body_pos_b.cpu().numpy()                               # (T, 13, 3)
        body_rot_b = body_rot_b.cpu().numpy()                               # (T, 13, 3, 3)

    q_xyzw = np.concatenate([q_wxyz[:, 1:4], q_wxyz[:, 0:1]], axis=-1)
    R_root = Rotation.from_quat(q_xyzw).as_matrix()                         # (T, 3, 3)

    # Per-clip vertical ground alignment so 5th-percentile lowest sole sits at z = 0.0
    soles_w = pos[:, None, :] + np.einsum("tij,tfj->tfi", R_root, soles_b)
    if clip.source != "synthetic":
        z_floor_shift = float(np.percentile(np.minimum(soles_w[:, 0, 2], soles_w[:, 1, 2]), 5))
        pos = pos.copy()
        pos[:, 2] -= z_floor_shift
        soles_w[:, :, 2] -= z_floor_shift

    # Commands and contact-aligned gait phase
    cmd_vel, raw_vel = extract_velocity_commands(
        pos, q_wxyz, lin_vel_w, fps=cfg.target_fps, smooth_sigma_s=cfg.cmd_smooth_sigma_s, zero_cmd_eps=cfg.zero_cmd_eps
    )
    gait_phase, foot_contact = extract_contact_gait_phase(
        soles_w,
        cmd_vel,
        fps=cfg.target_fps,
        sole_z_max=cfg.contact_sole_z_max,
        sole_vel_max=cfg.contact_sole_vel_max,
        zero_cmd_eps=cfg.zero_cmd_eps,
    )

    # Frame feasibility / style filter
    if clip.source == "synthetic":
        good = np.ones(T, dtype=bool)
    else:
        g_b = np.einsum("tji,j->ti", R_root, np.array([0.0, 0.0, -1.0]))
        tilt = np.arccos(np.clip(-g_b[:, 2], -1.0, 1.0))
        pitch = np.abs(np.arctan2(-g_b[:, 0], -g_b[:, 2]))
        vel_ratio = np.max(np.abs(qd) / GOLEM_VEL_LIMITS[None, :], axis=-1)

        good = (
            (pos[:, 2] >= cfg.pelvis_z_min)
            & (pos[:, 2] <= cfg.pelvis_z_max)
            & (tilt <= math.radians(cfg.max_tilt_deg))
            & (pitch <= math.radians(cfg.max_pitch_deg))
            & (np.abs(cmd_vel[:, 0]) <= cfg.max_vx)
            & (np.abs(cmd_vel[:, 1]) <= cfg.max_vy)
            & (np.abs(cmd_vel[:, 2]) <= cfg.max_wz)
            & (vel_ratio <= cfg.max_golem_vel_ratio)
        )

        # cuRobo Magpie gripper self-collision check
        if cfg.check_curobo_collision and collider is not None:
            col = np.zeros(T, dtype=bool)
            q_up = torch.as_tensor(q[:, 12:27], dtype=torch.float32, device=collider.device)
            chunk = 4096
            with torch.no_grad():
                for i0 in range(0, T, chunk):
                    col[i0 : i0 + chunk] = collider.collides(q_up[i0 : i0 + chunk]).cpu().numpy()
            good &= ~col

        # Dilate bad frames so transitions near falls/collisions are cleanly excluded
        dil = int(round(cfg.bad_dilate_s * cfg.target_fps))
        if dil > 0 and (~good).any():
            good = ~binary_dilation(~good, iterations=dil)

    # Extract contiguous clean segments >= min_segment_s
    min_frames = int(round(cfg.min_segment_s * cfg.target_fps))
    padded = np.concatenate([[False], good, [False]])
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]

    # World-frame tracked body linear velocities (for BeyondMimic vel tracking)
    body_pos_w = pos[:, None, :] + np.einsum("tij,tbj->tbi", R_root, body_pos_b)
    body_lin_vel_w = np.gradient(body_pos_w, dt, axis=0)

    segments: list[dict[str, np.ndarray | str]] = []
    suffix = "" if abs(speed_scale - 1.0) < 1e-6 else f"_s{int(round(speed_scale * 100))}"
    for idx, (s, e) in enumerate(zip(starts, ends)):
        if (e - s) < min_frames:
            continue
        seg_name = f"{clip.name}{suffix}_seg{idx:02d}"
        segments.append(
            {
                "name": seg_name,
                "source": clip.source,
                "root_pos_w": pos[s:e].astype(np.float32),
                "root_quat_wxyz": q_wxyz[s:e].astype(np.float32),
                "root_lin_vel_w": lin_vel_w[s:e].astype(np.float32),
                "root_ang_vel_w": ang_vel_w[s:e].astype(np.float32),
                "joint_pos": q[s:e].astype(np.float32),
                "joint_vel": qd[s:e].astype(np.float32),
                "cmd_vel": cmd_vel[s:e].astype(np.float32),
                "gait_phase": gait_phase[s:e].astype(np.float32),
                "foot_contact": foot_contact[s:e].astype(np.float32),
                "ee_pos_b": wrist_pos_b[s:e].astype(np.float32),
                "ee_quat_b_xyzw": wrist_quat_b[s:e].astype(np.float32),
                "body_pos_b": body_pos_b[s:e].astype(np.float32),
                "body_rot_b": body_rot_b[s:e].astype(np.float32),
                "body_lin_vel_w": body_lin_vel_w[s:e].astype(np.float32),
            }
        )
    return segments


def pack_motion_library(
    segments: list[dict[str, np.ndarray | str]],
    out_path: str | Path,
    fps: float = 100.0,
    meta: dict | None = None,
) -> dict:
    """Pack a list of processed segments into one contiguous binary `.pt` cache for fast GPU load."""
    if not segments:
        raise ValueError("No valid segments to pack")
    keys = [
        "root_pos_w",
        "root_quat_wxyz",
        "root_lin_vel_w",
        "root_ang_vel_w",
        "joint_pos",
        "joint_vel",
        "cmd_vel",
        "gait_phase",
        "foot_contact",
        "ee_pos_b",
        "ee_quat_b_xyzw",
        "body_pos_b",
        "body_rot_b",
        "body_lin_vel_w",
    ]
    lengths = np.array([len(s["joint_pos"]) for s in segments], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths[:-1])])
    packed: dict = {
        "fps": float(fps),
        "joint_names": list(ALL_JOINT_NAMES),
        "tracked_bodies": list(TRACKED_BODIES),
        "clip_names": [str(s["name"]) for s in segments],
        "clip_sources": [str(s["source"]) for s in segments],
        "clip_starts": torch.from_numpy(starts),
        "clip_lengths": torch.from_numpy(lengths),
        "meta": meta or {},
    }
    for k in keys:
        packed[k] = torch.from_numpy(np.concatenate([s[k] for s in segments], axis=0))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    torch.save(packed, str(tmp_p))
    os.replace(str(tmp_p), str(out_p))
    return packed


def discover_motion_files(lafan1_dir: str | Path | None = None, amass_dir: str | Path | None = None) -> list[tuple[str, Path]]:
    """Return list of `(kind, path)` for LAFAN1 CSVs and/or internal AMASS `.npz` clips."""
    out: list[tuple[str, Path]] = []
    if lafan1_dir is not None and Path(lafan1_dir).is_dir():
        for p in sorted(glob.glob(str(Path(lafan1_dir) / "*.csv"))):
            out.append(("lafan1", Path(p)))
    if amass_dir is not None and Path(amass_dir).is_dir():
        for p in sorted(glob.glob(str(Path(amass_dir) / "**" / "*.npz"), recursive=True)):
            out.append(("amass", Path(p)))
    return out
