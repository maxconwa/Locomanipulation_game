"""The velocity command is computed as SuperMimic's velocity task computes it."""

import h12kin
import numpy as np
import pytest
import select_clips
from scipy.spatial.transform import Rotation


def make_clip(fps, pos, yaw, pitch=0.0):
    """Return a clip with the given root path (T, 3), yaw (T,) and constant pitch, joints zero."""
    r = Rotation.from_euler("z", yaw[:, None]) * Rotation.from_euler("y", pitch)
    return {
        "fps": fps,
        "root_pos": pos,
        "root_quat": r.as_quat(scalar_first=True),
        "joint_names": [],
        "joint_pos": np.zeros((len(pos), 0)),
    }


def test_straight_line_body_frame(h12):
    """A root moving at body-frame (0.8, 0.3) m/s with heading 30 deg gives commands (0.8, 0.3, 0)."""
    fps, n = 30.0, 300
    t = np.arange(n) / fps
    yaw0 = np.deg2rad(30)
    v_w = Rotation.from_euler("z", yaw0).apply([0.8, 0.3, 0.0])
    clip = make_clip(fps, t[:, None] * v_w + [0, 0, 1.0], np.full(n, yaw0))
    cmd = select_clips.clip_commands(clip)
    assert np.allclose(cmd, [0.8, 0.3, 0.0], atol=1e-6)


def test_circle_constant_yaw_rate():
    """Walking a circle at 0.5 m/s, 1 rad/s gives vx = 0.5 (shrunk by the 0.5-s window), vy = 0, wz = 1."""
    fps, n, w, v = 30.0, 400, 1.0, 0.5
    t = np.arange(n) / fps
    yaw = w * t
    pos = np.stack([v / w * np.sin(yaw), v / w * (1 - np.cos(yaw)), np.ones(n)], axis=1)
    cmd = select_clips.clip_commands(make_clip(fps, pos, yaw))
    inner = cmd[20:-20]
    # Mean of a vector rotating 1 rad/s over 25 frames at 50 Hz (+-0.24 s): |v| sin(0.24)/0.24.
    assert np.allclose(inner[:, 0], v * np.sin(0.24) / 0.24, atol=2e-3)
    assert np.allclose(inner[:, 1], 0.0, atol=2e-3)
    assert np.allclose(inner[:, 2], w, atol=1e-3)


def test_turn_in_place_and_tilted_stand():
    """Pure yaw gives no linear command; a pitched, still pelvis gives no yaw rate."""
    fps, n = 30.0, 200
    t = np.arange(n) / fps
    still = np.tile([0.0, 0.0, 1.0], (n, 1))
    cmd = select_clips.clip_commands(make_clip(fps, still, 1.5 * t))
    assert np.allclose(cmd[:, :2], 0.0, atol=1e-9) and np.allclose(cmd[:, 2], 1.5, atol=1e-6)
    cmd = select_clips.clip_commands(make_clip(fps, still, np.zeros(n), pitch=0.3))
    assert np.allclose(cmd, 0.0, atol=1e-9)


def test_resample_grid_matches_mjlab():
    """Resampling to 50 Hz uses mjlab's grid: floor(duration / dt + 1e-6) + 1 frames, endpoints kept."""
    fps, n = 30.0, 70  # duration 2.3 s -> 116 frames at 50 Hz
    pos = np.stack([np.arange(n) / fps, np.zeros(n), np.ones(n)], axis=1)
    clip = make_clip(fps, pos, np.linspace(0, 1, n))
    p, q, _ = h12kin.resample(clip, 50.0)
    assert len(p) == 116
    assert p[-1, 0] == pytest.approx(pos[-1, 0])
    assert np.allclose(q[-1], clip["root_quat"][-1])


def test_centered_mean_clamps_at_ends():
    """The 25-frame window is centered and clamps indices at the ends, as SuperMimic's."""
    x = np.arange(30, dtype=float)[:, None]
    m = h12kin.centered_mean(x, 25)
    assert m[15, 0] == pytest.approx(15.0)
    assert m[0, 0] == pytest.approx((0 * 13 + sum(range(1, 13))) / 25)


def test_matches_training_clip_velocity(tmp_path, h12):
    """select_clips' commands equal h12_train's clip_velocity on two concatenated clips, each clamped to its own frames.

    Runs in h12_train's environment (skipped in GMR's):
      cd h12_train && uv run pytest ../tools/amass/tests/test_velocity.py
    """
    goals = pytest.importorskip("h12_train.marl.goals", reason="needs h12_train's environment")
    import types

    import pkl_to_clip
    import standins
    import torch
    from h12_train.clips import load_clip
    from h12_train.motion import clip_to_motion, robot_joint_names

    clips = [
        pkl_to_clip.pkl_to_clip(standins.gmr_motion(*standins.gait(h12, seconds=4.0), h12), h12)[0],
        pkl_to_clip.pkl_to_clip(standins.gmr_motion(*standins.gait(h12, seconds=3.0, yaw_rate=1.0), h12), h12)[0],
    ]
    ours, arrays = [], []
    for i, c in enumerate(clips):
        h12kin.save_clip(tmp_path / f"{i}.npz", **c)
        ours.append(select_clips.clip_commands(c))
        arrays.append(clip_to_motion(load_clip(tmp_path / f"{i}.npz"), robot_joint_names("h12")))
    ends = np.cumsum([len(a["root_quat_w"]) for a in arrays])
    motion = types.SimpleNamespace(
        root_lin_vel_w=torch.tensor(np.concatenate([a["root_lin_vel_w"] for a in arrays])),
        root_ang_vel_w=torch.tensor(np.concatenate([a["root_ang_vel_w"] for a in arrays])),
        root_quat_w=torch.tensor(np.concatenate([a["root_quat_w"] for a in arrays])),
        motion_ends=torch.tensor(ends),
        time_step_total=int(ends[-1]),
    )
    theirs = goals.clip_velocity(motion, select_clips.WINDOW).numpy()
    assert theirs.shape == (sum(len(o) for o in ours), 3)
    assert np.allclose(theirs, np.concatenate(ours), atol=1e-5)
