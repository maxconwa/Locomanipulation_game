"""Unit tests for the H1-2 motion preprocessing, FK, command extraction, and MotionLibrary.

Run (no Isaac Sim required):
    /home/max/anaconda3/bin/python3 -m pytest scripts/motion/test_motion_pipeline.py -v
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "wm"))
import _nosim  # noqa: F401, E402

import numpy as np  # noqa: E402
import pinocchio as pin  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from locomanipulation_game.motion.dataset import (  # noqa: E402
    PREPOSE_DEFAULT_Q,
    PreprocessCfg,
    RawClip,
    extract_contact_gait_phase,
    extract_velocity_commands,
    generate_prepose_and_stand_clips,
    load_lafan1_csv,
    load_measured_target_limits,
    mirror_raw_clip,
    pack_motion_library,
    process_clip_to_segments,
    resample_clip,
)
from locomanipulation_game.motion.kinematics import (  # noqa: E402
    ALL_JOINT_NAMES,
    TRACKED_BODIES,
    H12Kinematics,
    default_urdf_path,
    matrix_from_quat_wxyz,
    quat_xyzw_to_wxyz,
    rot_angle_error,
)
from locomanipulation_game.motion.library import MotionLibrary  # noqa: E402


def test_fk_matches_pinocchio_all_links_and_grasp_frames():
    """Pure-PyTorch H12Kinematics must match Pinocchio on CL_Assets h1_2_magpie.urdf within 1e-6."""
    urdf = default_urdf_path()
    kin = H12Kinematics(urdf_path=urdf, device="cpu", dtype=torch.float64)
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    q_idx = np.array([model.joints[model.getJointId(n)].idx_q for n in ALL_JOINT_NAMES])
    pelvis_id = model.getFrameId("pelvis")

    lo, hi = load_measured_target_limits()
    rng = np.random.default_rng(123)
    N = 16
    q_np = rng.uniform(lo, hi, size=(N, 27))
    q_t = torch.from_numpy(q_np)

    poses = kin.fk_pelvis(q_t)
    w_pos, w_quat_xyzw = kin.wrist_poses_pelvis(q_t)
    g_pos, g_quat_xyzw = kin.grasp_poses_pelvis(q_t)

    max_pos_err = 0.0
    max_rot_err = 0.0
    for i in range(N):
        q_pin = pin.neutral(model)
        q_pin[q_idx] = q_np[i]
        pin.framesForwardKinematics(model, data, q_pin)
        oMp = data.oMf[pelvis_id]

        for bname in TRACKED_BODIES:
            fid = model.getFrameId(bname)
            pMb = oMp.actInv(data.oMf[fid])
            p_err = float(np.linalg.norm(poses[bname][0][i].numpy() - pMb.translation))
            R_pin = torch.from_numpy(pMb.rotation)
            r_err = float(rot_angle_error(poses[bname][1][i], R_pin).item())
            max_pos_err = max(max_pos_err, p_err)
            max_rot_err = max(max_rot_err, r_err)

        for arm, (wname, gname) in enumerate(
            [("left_wrist_yaw_link", "left_grasp_frame"), ("right_wrist_yaw_link", "right_grasp_frame")]
        ):
            pMw = oMp.actInv(data.oMf[model.getFrameId(wname)])
            pMg = oMp.actInv(data.oMf[model.getFrameId(gname)])
            assert np.linalg.norm(w_pos[i, arm].numpy() - pMw.translation) < 1e-6
            assert np.linalg.norm(g_pos[i, arm].numpy() - pMg.translation) < 1e-6
            assert w_quat_xyzw[i, arm, 3] >= 0.0
            R_w = matrix_from_quat_wxyz(quat_xyzw_to_wxyz(w_quat_xyzw[i, arm]))
            assert float(rot_angle_error(R_w, torch.from_numpy(pMw.rotation)).item()) < 1e-5

    assert max_pos_err < 1e-6, f"Max link pos error {max_pos_err}"
    assert max_rot_err < 1e-5, f"Max link rot error {max_rot_err}"


@pytest.mark.parametrize(
    "vx_true,vy_true,wz_true",
    [
        (0.40, 0.00, 0.00),   # pure forward
        (-0.35, 0.00, 0.00),  # pure backward
        (0.00, 0.30, 0.00),   # pure lateral
        (0.00, 0.00, 0.75),   # pure turn in place
        (0.35, -0.20, 0.50),  # combined circular arc
        (0.00, 0.00, 0.00),   # static stand
    ],
)
def test_command_extraction_synthetic_trajectories(vx_true: float, vy_true: float, wz_true: float):
    """Extracted heading-frame (vx, vy, wz) must recover known synthetic trajectories within 1e-3."""
    fps = 100.0
    dt = 1.0 / fps
    T = 400  # 4.0 s
    t = np.arange(T, dtype=np.float64) * dt
    yaw = wz_true * t

    # Integrate world position from heading-frame velocity
    vx_w = np.cos(yaw) * vx_true - np.sin(yaw) * vy_true
    vy_w = np.sin(yaw) * vx_true + np.cos(yaw) * vy_true
    pos = np.zeros((T, 3), dtype=np.float64)
    pos[:, 2] = 0.98
    pos[1:, 0] = np.cumsum(0.5 * (vx_w[:-1] + vx_w[1:]) * dt)
    pos[1:, 1] = np.cumsum(0.5 * (vy_w[:-1] + vy_w[1:]) * dt)
    lin_vel_w = np.stack([vx_w, vy_w, np.zeros_like(vx_w)], axis=-1)

    q_wxyz = np.stack([np.cos(0.5 * yaw), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(0.5 * yaw)], axis=-1)
    cmd, raw = extract_velocity_commands(pos, q_wxyz, lin_vel_w, fps=fps, smooth_sigma_s=0.15)

    # Interior frames (away from 2*sigma boundary) must match ground truth within 1e-3
    sl = slice(60, -60)
    expected = np.array([vx_true, vy_true, wz_true])
    err_cmd = np.max(np.abs(cmd[sl] - expected))
    err_raw = np.max(np.abs(raw[sl] - expected))
    assert err_raw < 1e-4, f"Raw vel error {err_raw}"
    assert err_cmd < 1e-3, f"Filtered cmd error {err_cmd}"


def test_mirror_symmetry_and_fk_consistency():
    """Mirroring a clip must reflect y, negate vy/wz, and swap+reflect L/R wrist positions."""
    kin = H12Kinematics(device="cpu", dtype=torch.float64)
    lo, hi = load_measured_target_limits()
    rng = np.random.default_rng(7)
    T = 60
    t = np.arange(T) / 30.0
    yaw = 0.4 * t
    pos = np.stack([0.3 * t, 0.2 * t, np.full(T, 0.98)], axis=-1)
    q_wxyz = np.stack([np.cos(0.5 * yaw), np.zeros(T), np.zeros(T), np.sin(0.5 * yaw)], axis=-1)
    q = rng.uniform(lo * 0.5, hi * 0.5, size=(T, 27))
    clip = RawClip("syn_test", "synthetic", 30.0, pos, q_wxyz, q)
    mclip = mirror_raw_clip(clip)

    # Double mirror is identity
    mm = mirror_raw_clip(mclip)
    assert np.max(np.abs(mm.joint_pos - clip.joint_pos)) < 1e-12
    assert np.max(np.abs(mm.root_pos_w - clip.root_pos_w)) < 1e-12

    # FK check: mirrored left wrist pos == [orig_right_x, -orig_right_y, orig_right_z]
    w_orig, _ = kin.wrist_poses_pelvis(torch.from_numpy(clip.joint_pos))
    w_mirr, _ = kin.wrist_poses_pelvis(torch.from_numpy(mclip.joint_pos))
    expected_L = w_orig[:, 1, :].clone()
    expected_L[:, 1] *= -1.0
    expected_R = w_orig[:, 0, :].clone()
    expected_R[:, 1] *= -1.0
    assert float((w_mirr[:, 0] - expected_L).abs().max().item()) < 1e-6
    assert float((w_mirr[:, 1] - expected_R).abs().max().item()) < 1e-6


def test_contact_gait_phase_alternating_and_stand():
    """Contact-aligned gait phase must be 0 on stands and monotonic [0, 0.55) / [0.55, 1) on walks."""
    fps = 100.0
    T = 400
    t = np.arange(T) / fps
    period = 0.8
    # Alternating left/right lift
    sole = np.zeros((T, 2, 3), dtype=np.float64)
    l_swing = ((t % period) / period) >= 0.55
    r_swing = (((t + 0.5 * period) % period) / period) >= 0.55
    sole[l_swing, 0, 2] = 0.08
    sole[r_swing, 1, 2] = 0.08
    cmd_walk = np.tile(np.array([[0.4, 0.0, 0.0]]), (T, 1))
    phase_w, contact_w = extract_contact_gait_phase(sole, cmd_walk, fps=fps)
    # Stance frames have phase in [0, 0.55), swing frames in [0.55, 1.0)
    assert (phase_w[contact_w > 0.5] < 0.55 + 1e-6).all()
    assert (phase_w[contact_w < 0.5] >= 0.55 - 1e-6).all()

    # Static stand: phase must be identically 0
    sole_stand = np.zeros((T, 2, 3), dtype=np.float64)
    cmd_stand = np.zeros((T, 3), dtype=np.float64)
    phase_s, contact_s = extract_contact_gait_phase(sole_stand, cmd_stand, fps=fps)
    assert np.all(phase_s == 0.0)
    assert np.all(contact_s == 1.0)


def test_prepose_transition_continuity_and_limits():
    """Synthetic pre-pose -> upright stand clips start calmly at pre-pose, respect limits, and stay grounded."""
    kin = H12Kinematics(device="cpu", dtype=torch.float32)
    lo, hi = load_measured_target_limits()
    clips = generate_prepose_and_stand_clips(kin, lo, hi, fps=100.0, n_prepose_transitions=4, n_stand_reaches=2)
    assert len(clips) == 6
    # First clip starts exactly at nominal Paper-v0 pre-pose
    c0 = clips[0]
    assert np.max(np.abs(c0.joint_pos[0] - PREPOSE_DEFAULT_Q)) < 1e-6
    # First-step joint jump is tiny (<0.005 rad) -> no 0.5-0.8 rad engage jump
    assert np.max(np.abs(c0.joint_pos[1] - c0.joint_pos[0])) < 5e-3
    # Ends near upright knee ~0.30 rad
    assert abs(c0.joint_pos[-1, 3] - 0.30) < 0.02
    # Zero measured limit violations
    for c in clips:
        assert np.all(c.joint_pos >= lo - 1e-6) and np.all(c.joint_pos <= hi + 1e-6)


def test_lafan1_clip_pack_and_motion_library_roundtrip(tmp_path: Path):
    """End-to-end check on one real LAFAN1 clip: resample, clamp, pack, reload in MotionLibrary + ReturnSampler."""
    csv_path = REPO_ROOT / "data" / "lafan1_retargeting_h1_2" / "h1_2" / "walk1_subject1.csv"
    if not csv_path.is_file():
        pytest.skip("LAFAN1 clip not present")
    raw = load_lafan1_csv(csv_path)
    # Trim to first 300 frames (10 s) for fast test
    raw = RawClip(raw.name, raw.source, raw.fps, raw.root_pos_w[:300], raw.root_quat_wxyz[:300], raw.joint_pos[:300])
    lo, hi = load_measured_target_limits()
    kin = H12Kinematics(device="cpu")
    cfg = PreprocessCfg(check_curobo_collision=False, min_segment_s=1.0)
    segs = process_clip_to_segments(raw, cfg, kin, lo, hi, collider=None)
    assert len(segs) >= 1
    out = tmp_path / "test_lib.pt"
    pack_motion_library(segs, out, fps=100.0)

    lib = MotionLibrary(out, device="cpu")
    assert lib.total_frames > 100
    assert float((lib.joint_pos < torch.from_numpy(lo).float() - 1e-5).sum()) == 0
    assert float((lib.joint_pos > torch.from_numpy(hi).float() + 1e-5).sum()) == 0

    sampler = lib.make_return_sampler(bin_s=1.0, min_tail_s=0.5)
    cids, fids, bids = sampler.sample(32)
    assert cids.shape == (32,) and fids.shape == (32,)
    ee = lib.ee_targets_xyzw(cids, fids, lookahead=5)
    assert ee.shape == (32, 14)
    # Updating low returns on bin 0 should raise its sampling probability
    p_before = float(sampler.probabilities()[0])
    sampler.update(torch.zeros(10, dtype=torch.long), torch.zeros(10))
    sampler.update(torch.ones(10, dtype=torch.long).clamp(max=sampler.num_bins - 1), torch.full((10,), 10.0))
    if sampler.num_bins > 1:
        assert float(sampler.probabilities()[0]) > p_before


def test_exact_pretrain_rewards_differentiable():
    """XSoma-style ExactPretrainRewards must produce finite non-zero gradients wrt predicted state s_next."""
    cache = REPO_ROOT / "logs" / "motion_cache" / "lafan1_100hz.pt"
    if not cache.is_file():
        pytest.skip("lafan1_100hz.pt cache not built yet")
    from types import SimpleNamespace
    from locomanipulation_game.wm.pretrain_rewards import ExactPretrainRewards
    from locomanipulation_game.wm.schema import Group

    # Minimal mock schema containing the exact state groups ExactPretrainRewards reads
    groups = [
        Group("physics/root_pos_env", 0, 3, "float"),
        Group("physics/root_quat_w", 3, 4, "quat"),
        Group("physics/root_lin_vel_w", 7, 3, "float"),
        Group("physics/root_ang_vel_w", 10, 3, "float"),
        Group("physics/joint_pos", 13, 27, "float"),
        Group("env.command_manager._terms[motion_ref].frame_id", 40, 1, "int"),
        Group("env.command_manager._terms[motion_ref].mode_b", 41, 1, "bool"),
        Group("env.command_manager._terms[arm_targets].believed_b", 42, 14, "float"),
    ]
    r_terms = list(ExactPretrainRewards.TERM_WEIGHTS.keys())
    sch = SimpleNamespace(state_groups=groups, reward_terms=r_terms, step_dt=0.01)
    er = ExactPretrainRewards(sch, str(cache), device="cpu")
    B = 8
    s = torch.zeros(B, 56)
    s[:, 3] = 1.0  # unit quat w
    s[:, 40] = torch.arange(B, dtype=torch.float32) * 10
    s[:, 45] = 1.0  # believed_b L quat w
    s[:, 52] = 1.0  # believed_b R quat w
    s_next = s.clone().detach().requires_grad_(True)
    r = er(s, s_next)
    assert r.shape == (B, len(r_terms))
    assert torch.isfinite(r).all()
    r.sum().backward()
    assert s_next.grad is not None and torch.isfinite(s_next.grad).all()
    assert float(s_next.grad[:, :40].abs().sum().item()) > 0.0

