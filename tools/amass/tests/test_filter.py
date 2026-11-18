"""Each feasibility rule of filter_clips fires on a clip built to break it, and the walk passes."""

import filter_clips as fc
import h12kin
import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def copy(clip):
    """Return a deep copy of a clip's arrays."""
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in clip.items()}


def set_joint(clip, h12, name, value, frames=slice(None)):
    """Set one joint (rad) over the given frames, in place."""
    clip["joint_pos"][frames, clip["joint_names"].index(name)] = value


def copy_model(h12):
    """Return a shallow copy of the H12 model whose limit arrays may be replaced."""
    out = object.__new__(type(h12))
    out.__dict__.update(h12.__dict__)
    return out


def bad(clip, h12):
    """Return the per-frame bad masks of a clip."""
    return fc.frame_metrics(clip, h12)[1]


def test_walk_passes_whole(h12, walk_clip):
    """The synthetic walk passes untrimmed."""
    row = fc.evaluate(walk_clip, h12)
    assert row["passed"] == 1 and row["seg_start"] == 0 and row["seg_end"] == row["frames"]


def test_sitting_height_pelvis(h12, walk_clip):
    """Thighs level and knees tucked under (a low sit) put the pelvis below pelvis_z_min."""
    c = copy(walk_clip)
    c["joint_pos"][:] = 0.0
    c["root_quat"][:] = [1, 0, 0, 0]
    for side in ("left", "right"):
        set_joint(c, h12, f"{side}_hip_pitch_joint", -1.57)
        set_joint(c, h12, f"{side}_knee_joint", 2.0)
    foot, _, _ = h12.clip_lowest(c)
    c["root_pos"][:, 2] -= np.median(foot)
    assert bad(c, h12)["low_pelvis"].all()
    assert fc.evaluate(c, h12)["reason"] == "low_pelvis"


def test_tilt(h12, walk_clip):
    """A pelvis pitched 50 deg is a tilt frame."""
    c = copy(walk_clip)
    r = Rotation.from_quat(h12kin.wxyz_to_xyzw(c["root_quat"])) * Rotation.from_euler("y", 50, degrees=True)
    c["root_quat"] = h12kin.xyzw_to_wxyz(r.as_quat())
    assert bad(c, h12)["tilt"].all()


def test_penetration_is_trimmed(h12, walk_clip):
    """Feet sunk 0.1 m over frames 120-140 mark those frames; the longest clean segment is kept."""
    c = copy(walk_clip)
    c["root_pos"][120:140, 2] -= 0.1
    b = bad(c, h12)["penetration"]
    assert b[120:140].all() and not b[:110].any()
    row = fc.evaluate(c, h12)
    assert row["passed"] == 1 and (row["seg_end"] <= 120 or row["seg_start"] >= 140)


def test_floating_flight(h12, walk_clip):
    """The body lifted clear of the floor for 0.6 s fails the clip on flight."""
    c = copy(walk_clip)
    t = np.arange(len(c["root_pos"])) / c["fps"]
    hop = (t > 3.0) & (t < 3.6)
    c["root_pos"][hop, 2] += 0.25 * np.sin(np.pi * (t[hop] - 3.0) / 0.6) ** 2
    row = fc.evaluate(c, h12)
    assert row["reason"] == "flight" and row["flight_max_s"] > 0.35


def test_nonfoot_contact_kneeling(h12, walk_clip):
    """Knees on the floor (shins horizontal behind) are a non-foot contact."""
    c = h12kin.slice_clip(copy(walk_clip), 0, 60)
    c["joint_pos"][:] = 0.0
    c["root_quat"][:] = [1, 0, 0, 0]
    for side in ("left", "right"):
        set_joint(c, h12, f"{side}_knee_joint", 1.57)
    _, nonfoot, _ = h12.clip_lowest(c)
    c["root_pos"][:, 2] -= nonfoot - 0.01
    assert bad(c, h12)["nonfoot_contact"].all()


def test_limit_violation(h12, walk_clip):
    """A knee bent 0.4 rad past its lower limit is a violation frame."""
    c = copy(walk_clip)
    set_joint(c, h12, "left_knee_joint", -0.4)
    assert bad(c, h12)["limit_violation"].all()
    assert fc.evaluate(c, h12)["reason"] == "limit_violation"


def test_time_at_limits_is_per_joint(h12, walk_clip):
    """One joint on its limit for 60 % of the clip fails it on at_limit; 30 % passes; the joint is named."""
    i = h12.joint_names.index("left_hip_yaw_joint")
    n = len(walk_clip["root_pos"])
    c = copy(walk_clip)
    set_joint(c, h12, "left_hip_yaw_joint", h12.upper[i], slice(0, int(0.3 * n)))
    row = fc.evaluate(c, h12)
    assert row["passed"] == 1 and row["at_limit_max_frac"] == pytest.approx(0.3, abs=0.01)
    assert row["worst_limit_joint"] == "left_hip_yaw_joint"
    set_joint(c, h12, "left_hip_yaw_joint", h12.upper[i], slice(0, int(0.6 * n)))
    row = fc.evaluate(c, h12)
    assert row["reason"] == "at_limit" and row["at_limit_max_frac"] > fc.THRESHOLDS["max_at_limit_frac"]
    assert fc.evaluate(c, h12, keep_at_limit=True)["passed"] == 1


def test_at_limit_counts_golem_target_range(h12, walk_clip):
    """A joint at golem_safety's target limit counts as at a limit even inside the model's range."""
    tight = copy_model(h12)
    i = h12.joint_names.index("left_hip_yaw_joint")
    tight.golem_upper = h12.golem_upper.copy()
    tight.golem_upper[i] = 0.2
    c = copy(walk_clip)
    set_joint(c, h12, "left_hip_yaw_joint", 0.2)
    assert fc.evaluate(c, h12)["at_limit_max_frac"] == 0.0
    row = fc.evaluate(c, tight)
    assert row["at_limit_max_frac"] == 1.0 and row["worst_limit_joint"] == "left_hip_yaw_joint"


def test_worst_joints_blank_when_zero(h12, walk_clip):
    """A clip with no joint at a limit and no joint motion names no worst joint."""
    c = copy(walk_clip)
    c["joint_pos"][:] = c["joint_pos"][0]
    row = fc.evaluate(c, h12)
    assert row["at_limit_max_frac"] == 0.0 and row["worst_limit_joint"] == ""
    assert row["joint_vel_ratio_max"] == 0.0 and row["worst_vel_joint"] == ""
    assert row["worst_golem_vel_joint"] == ""


def test_joint_velocity_spike(h12, walk_clip):
    """A one-frame 2 rad elbow jump (30 rad/s by central difference) exceeds the elbow's 20 rad/s."""
    c = copy(walk_clip)
    c["joint_pos"][150, c["joint_names"].index("left_elbow_joint")] += 2.0
    b = bad(c, h12)["joint_vel"]
    assert b[149:152].any() and not b[:140].any()


def test_root_glitch(h12, walk_clip):
    """A one-frame 0.5 m pelvis jump is a root glitch."""
    c = copy(walk_clip)
    c["root_pos"][150, 0] += 0.5
    b = bad(c, h12)["root_glitch"]
    assert b[149:152].any() and not b[:140].any()


def test_stairs_support_drift(h12, walk_clip):
    """A support surface rising 0.2 m/s (a stair climb) is support drift."""
    c = copy(walk_clip)
    c["root_pos"][:, 2] += 0.2 * np.arange(len(c["root_pos"])) / c["fps"]
    row = fc.evaluate(c, h12)
    assert row["passed"] == 0 and row["support_range"] > 1.0


def test_too_short(h12, walk_clip):
    """A 1.2 s clip is too short."""
    assert fc.evaluate(h12kin.slice_clip(walk_clip, 0, 36), h12)["reason"] == "too_short"


def test_no_trim_requires_whole_clip(h12, walk_clip):
    """With trimming off, one glitch frame fails the whole clip."""
    c = copy(walk_clip)
    c["root_pos"][150, 0] += 0.5
    assert fc.evaluate(c, h12, trim=True)["passed"] == 1
    assert fc.evaluate(c, h12, trim=False)["reason"] == "root_glitch"


def test_runs_and_dilate():
    """runs finds True runs (end exclusive) and dilate grows them, clamped at the ends."""
    m = np.array([0, 1, 1, 0, 0, 1, 0], bool)
    assert fc.runs(m) == [(1, 3), (5, 6)]
    assert fc.dilate(m, 1).tolist() == [True] * 7
    assert fc.dilate(np.array([1, 0, 0, 0], bool), 1).tolist() == [True, True, False, False]


def test_golem_estop_velocity(h12):
    """Shoulders at 8.5 rad/s pass the URDF's 9 rad/s but not 0.9 x golem_safety's 9 rad/s estop."""
    import pkl_to_clip
    import standins

    clip, _ = pkl_to_clip.pkl_to_clip(standins.gmr_motion(*standins.fast_arms(h12), h12), h12)
    b = bad(clip, h12)
    assert not b["joint_vel"].any() and b["golem_vel"].any()
    row = fc.evaluate(clip, h12)
    assert row["reason"] == "golem_vel" and row["worst_golem_vel_joint"].endswith("shoulder_pitch_joint")
    assert 0.9 < row["golem_vel_ratio_max"] < 1.0


def test_shorter_segment_passes_when_the_longest_fails(h12):
    """When the longest clean segment fails a clip rule (flight), the next longest that passes is kept."""
    import pkl_to_clip
    import standins

    clip, _ = pkl_to_clip.pkl_to_clip(standins.gmr_motion(*standins.gait(h12, seconds=20.0), h12), h12)
    fps = clip["fps"]
    clip["root_pos"][int(8 * fps), 0] += 0.5  # a one-frame glitch splits the clip at 8 s
    t = np.arange(len(clip["root_pos"])) / fps
    hop = (t > 14.0) & (t < 14.6)  # flight in the longer, later part
    clip["root_pos"][hop, 2] += 0.25 * np.sin(np.pi * (t[hop] - 14.0) / 0.6) ** 2
    row = fc.evaluate(clip, h12)
    assert row["passed"] == 1 and row["seg_start"] == 0 and row["seg_end"] < 8 * fps


def test_velocity_limits_required(h12, tmp_path):
    """A missing URDF, or a joint without a velocity limit, raises instead of disabling the rule."""
    with pytest.raises(FileNotFoundError, match="submodule update --init third_party/CL_Assets"):
        h12kin.urdf_velocity_limits(h12.joint_names, tmp_path / "missing.urdf")
    urdf = tmp_path / "one.urdf"
    urdf.write_text(
        '<robot name="r"><joint name="torso_joint" type="revolute">'
        '<limit lower="-1" upper="1" velocity="23" effort="1"/></joint></robot>'
    )
    assert h12kin.urdf_velocity_limits(["torso_joint"], urdf).tolist() == [23.0]
    with pytest.raises(ValueError, match="left_knee_joint"):
        h12kin.urdf_velocity_limits(["torso_joint", "left_knee_joint"], urdf)


def test_high_pelvis(h12, walk_clip):
    """A pelvis held 0.4 m higher is a high-pelvis frame."""
    c = copy(walk_clip)
    c["root_pos"][:, 2] += 0.4
    assert bad(c, h12)["high_pelvis"].all()


def test_airborne_share(h12, walk_clip):
    """Repeated hops (0.3 s up, 0.1 s down) pass the flight rule but fail on the airborne share."""
    c = copy(walk_clip)
    t = np.arange(len(c["root_pos"])) / c["fps"]
    phase = t % 0.4
    up = phase < 0.3
    c["root_pos"][up, 2] += 0.2 * np.sin(np.pi * phase[up] / 0.3)
    row = fc.evaluate(c, h12)
    assert row["flight_max_s"] <= fc.THRESHOLDS["max_flight_s"]
    assert row["reason"] == "airborne" and row["airborne_frac"] > 0.5
