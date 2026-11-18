"""Tests of the GMR pkl -> kinematic clip conversion and of the model it relies on."""

import pickle

import h12kin
import mujoco
import numpy as np
import pkl_to_clip
import pytest
import standins
from scipy.spatial.transform import Rotation

CL_ASSETS_XML = h12kin.REPO_ROOT / "third_party" / "CL_Assets" / "mujoco_assets" / "h1_2_handless.xml"


def test_root_quat_becomes_wxyz(h12, walk_motion):
    """A GMR xyzw root rotation comes out of the conversion as the same rotation in wxyz."""
    motion = dict(walk_motion)
    yaw = Rotation.from_euler("z", np.linspace(0, 2.0, len(motion["root_pos"]))[:, None])
    motion["root_rot"] = yaw.as_quat()  # scipy's as_quat is xyzw, GMR's order
    clip, _ = pkl_to_clip.pkl_to_clip(motion, h12, reground=False)
    expected = yaw.as_quat(scalar_first=True)
    assert np.allclose(clip["root_quat"], expected, atol=1e-9)
    assert np.allclose(clip["root_quat"][0], [1, 0, 0, 0])


def test_quat_sign_continuity(h12, walk_motion):
    """Sign flips between neighbouring GMR quaternions are removed."""
    motion = dict(walk_motion)
    rot = motion["root_rot"].copy()
    rot[::2] *= -1.0
    motion["root_rot"] = rot
    clip, _ = pkl_to_clip.pkl_to_clip(motion, h12, reground=False)
    assert (np.sum(clip["root_quat"][1:] * clip["root_quat"][:-1], axis=1) > 0).all()


def test_fields_names_and_fps(h12, walk_motion):
    """The clip keeps fps and joint values and names the model's 27 joints."""
    clip, _ = pkl_to_clip.pkl_to_clip(walk_motion, h12, reground=False)
    assert clip["fps"] == walk_motion["fps"]
    assert clip["joint_names"] == h12.joint_names and len(h12.joint_names) == 27
    assert np.array_equal(clip["joint_pos"], walk_motion["dof_pos"])
    assert np.array_equal(clip["root_pos"], walk_motion["root_pos"])


def test_reground_puts_the_median_foot_on_the_floor(h12, walk_motion):
    """GMR's origin-based grounding leaves the soles ~4 cm low; re-grounding lifts the median to 0."""
    raw, _ = pkl_to_clip.pkl_to_clip(walk_motion, h12, reground=False)
    foot_raw, _, _ = h12.clip_lowest(raw)
    assert -0.06 < np.median(foot_raw) < -0.02
    clip, shift = pkl_to_clip.pkl_to_clip(walk_motion, h12)
    foot, _, _ = h12.clip_lowest(clip)
    assert abs(np.median(foot)) < 1e-9
    assert shift == pytest.approx(np.median(foot_raw))


def test_zero_pose_soles_sit_below_ankle_origin(h12):
    """At the zero pose the sole is 0.045 m below the ankle-roll origin (why GMR's grounding is low)."""
    zero = {
        "fps": 30.0,
        "root_pos": np.array([[0, 0, 1.03]]),
        "root_quat": np.array([[1.0, 0, 0, 0]]),
        "joint_names": h12.joint_names,
        "joint_pos": np.zeros((1, 27)),
    }
    foot, _, low = h12.clip_lowest(zero)
    xpos, _ = h12.fk(zero["root_pos"], zero["root_quat"], zero["joint_pos"])
    ankle = xpos[0, h12.foot_ids[0], 2]
    assert ankle - foot[0] == pytest.approx(0.045, abs=0.002)


def test_cli_mirrors_tree_skips_existing_and_saves_contract(tmp_path, h12, walk_motion):
    """The CLI mirrors the tree, writes the clip contract, and skips clips that exist."""
    src, out = tmp_path / "pkl", tmp_path / "clips"
    standins.write_pkl(src / "KIT" / "3" / "a_stageii.pkl", walk_motion)
    standins.write_pkl(src / "CMU" / "b_stageii.pkl", walk_motion)
    (src / "CMU" / "broken_stageii.pkl").write_bytes(b"not a pickle")
    assert pkl_to_clip.main([str(src), str(out), "--workers", "2"]) == 0
    clip_path = out / "KIT" / "3" / "a_stageii.npz"
    with np.load(clip_path, allow_pickle=False) as z:
        assert set(z.files) == set(h12kin.CLIP_KEYS)
        assert z["fps"].shape == () and z["joint_names"].dtype.kind == "U"
        assert z["root_quat"].shape == (len(walk_motion["root_pos"]), 4)
    assert (out / "CMU" / "b_stageii.npz").exists()
    assert not (out / "CMU" / "broken_stageii.npz").exists()
    assert not list(out.rglob("*.tmp"))
    mtime = clip_path.stat().st_mtime_ns
    pkl_to_clip.main([str(src), str(out), "--workers", "1"])
    assert clip_path.stat().st_mtime_ns == mtime


def test_glob_input(tmp_path, h12, walk_motion):
    """A glob keeps paths relative to its fixed prefix."""
    src = tmp_path / "pkl"
    standins.write_pkl(src / "KIT" / "x_stageii.pkl", walk_motion)
    standins.write_pkl(src / "CMU" / "y_stageii.pkl", walk_motion)
    pkl_to_clip.main([str(src / "KIT" / "*.pkl"), str(tmp_path / "out"), "--workers", "1"])
    assert (tmp_path / "out" / "x_stageii.npz").exists()
    assert not (tmp_path / "out" / "y_stageii.npz").exists()


def test_gmr_pkl_keys_round_trip(tmp_path, walk_motion):
    """The stand-in pkls carry exactly the keys GMR's batch retarget writes."""
    p = tmp_path / "m.pkl"
    standins.write_pkl(p, walk_motion)
    with open(p, "rb") as f:
        m = pickle.load(f)
    assert set(m) == {"fps", "root_pos", "root_rot", "dof_pos", "local_body_pos", "link_body_list"}


@pytest.mark.skipif(not CL_ASSETS_XML.exists(), reason="third_party/CL_Assets not initialised")
def test_gmr_model_matches_cl_assets(h12):
    """GMR's H1-2 has CL_Assets' joints, order, axes and zero pose; only the shoulder-roll limits differ."""
    cl = mujoco.MjModel.from_xml_path(str(CL_ASSETS_XML))
    gm = h12.model
    names = [cl.joint(j).name for j in range(cl.njnt) if cl.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    assert names == h12.joint_names
    for n in names:
        a, b = gm.joint(n), cl.joint(n)
        assert np.allclose(a.axis, b.axis) and np.allclose(gm.body_pos[a.bodyid], cl.body_pos[b.bodyid])
        assert np.allclose(gm.body_quat[a.bodyid], cl.body_quat[b.bodyid])
        if n in ("left_shoulder_roll_joint", "right_shoulder_roll_joint"):
            assert np.allclose(np.abs(a.range), [0.19, 3.4] if n.startswith("left") else [3.4, 0.19])
        else:
            assert np.allclose(a.range, b.range)
    assert np.allclose(gm.qpos0, cl.qpos0)


def test_velocity_limits_from_urdf(h12):
    """Every joint has a URDF velocity limit (rad/s)."""
    assert np.isfinite(h12.vel_limit).all() and (h12.vel_limit > 0).all()
