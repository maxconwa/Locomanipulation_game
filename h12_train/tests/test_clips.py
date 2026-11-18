"""Tests of the kinematic clip format, the SOMA CSV reader and joint mapping."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import standing_clip, walking_clip
from scipy.spatial.transform import Rotation

from h12_train.clips import (
  ClipError,
  joint_permutation,
  load_clip,
  make_clip,
  read_soma_csv,
  save_clip,
)
from h12_train.motion import (
  clip_to_motion,
  convention_problem,
  conversion_report,
  report_problems,
  robot_joint_names,
)


def _random_clip(t: int = 40, n: int = 5, fps: float = 30.0):
  """Return a clip with random motion."""
  rng = np.random.default_rng(0)
  quat = Rotation.random(t, random_state=1).as_quat(scalar_first=True)
  return make_clip(
    fps,
    rng.normal(size=(t, 3)),
    quat,
    [f"j{i}" for i in range(n)],
    rng.normal(size=(t, n)),
  )


def test_round_trip(tmp_path):
  """A saved clip loads back with the same values."""
  clip = _random_clip()
  save_clip(tmp_path / "c.npz", clip)
  back = load_clip(tmp_path / "c.npz")
  assert back.fps == clip.fps
  assert back.joint_names == clip.joint_names
  for key in ("root_pos", "root_quat", "joint_pos"):
    np.testing.assert_array_equal(getattr(back, key), getattr(clip, key))


def test_make_clip_makes_quaternions_sign_continuous():
  """Flipped quaternion signs are made continuous; the rotations are unchanged."""
  clip = _random_clip()
  quat = clip.root_quat.copy()
  quat[::2] *= -1
  again = make_clip(clip.fps, clip.root_pos, quat, clip.joint_names, clip.joint_pos)
  assert np.all(np.sum(again.root_quat[1:] * again.root_quat[:-1], axis=1) >= 0)
  np.testing.assert_allclose(
    np.abs(np.sum(again.root_quat * clip.root_quat, axis=1)), 1.0
  )


@pytest.mark.parametrize(
  "field, value, match",
  [
    ("fps", 0.0, "fps"),
    ("joint_pos", np.zeros((40, 4)), "joint_pos"),
    ("root_pos", np.full((40, 3), np.nan), "non-finite"),
    ("joint_names", ["a", "a", "b", "c", "d"], "duplicates"),
  ],
)
def test_validate_rejects_bad_fields(field, value, match):
  """Bad shapes, values and names raise ClipError."""
  clip = _random_clip()
  setattr(clip, field, value)
  with pytest.raises(ClipError, match=match):
    clip.validate()


def test_load_rejects_missing_keys(tmp_path):
  """A file without every clip key raises ClipError naming the keys."""
  np.savez(tmp_path / "bad.npz", fps=30.0)
  with pytest.raises(ClipError, match="missing keys"):
    load_clip(tmp_path / "bad.npz")


def _write_soma_csv(path, root_cm, euler_deg, joints_deg, names):
  """Write a SOMA retargeter CSV: Frame, root translation (cm), root xyz Euler (deg), joints (deg)."""
  header = ["Frame", "root_translateX", "root_translateY", "root_translateZ"]
  header += ["root_rotateX", "root_rotateY", "root_rotateZ", *names]
  rows = [[i, *root_cm[i], *euler_deg[i], *joints_deg[i]] for i in range(len(root_cm))]
  np.savetxt(path, np.array(rows), delimiter=",", header=",".join(header), comments="")


def _rx(a):
  """Return the rotation matrix of ``a`` rad about x."""
  c, s = np.cos(a), np.sin(a)
  return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
  """Return the rotation matrix of ``a`` rad about y."""
  c, s = np.cos(a), np.sin(a)
  return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
  """Return the rotation matrix of ``a`` rad about z."""
  c, s = np.cos(a), np.sin(a)
  return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_read_soma_csv_matches_hand_built_rotations(tmp_path):
  """A synthetic SOMA CSV reads as a 120 fps clip in m and rad, its root orientation the
  extrinsic x-y-z Euler rotation Rz Ry Rx built by hand (not by scipy)."""
  names = list(robot_joint_names("h12"))
  euler = np.array([[0.0, 0.0, 90.0], [30.0, 0.0, 0.0], [10.0, -20.0, 45.0]])
  root = np.array([[0.0, 0.0, 100.0], [10.0, -5.0, 99.0], [20.0, 0.0, 98.0]])
  joints = np.tile(np.linspace(-20.0, 20.0, len(names)), (3, 1))
  _write_soma_csv(tmp_path / "w.csv", root, euler, joints, names)
  clip = read_soma_csv(tmp_path / "w.csv")
  assert clip.fps == 120.0 and clip.num_frames == 3
  assert list(clip.joint_names) == names
  np.testing.assert_allclose(clip.root_pos, root / 100)
  np.testing.assert_allclose(clip.joint_pos, np.deg2rad(joints))
  got = Rotation.from_quat(clip.root_quat, scalar_first=True).as_matrix()
  for i, (x, y, z) in enumerate(np.deg2rad(euler)):
    np.testing.assert_allclose(got[i], _rz(z) @ _ry(y) @ _rx(x), atol=1e-12)
  # A 90 deg yaw turns the pelvis's forward axis to world +y.
  np.testing.assert_allclose(got[0] @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)


def test_read_soma_csv_rejects_other_csvs(tmp_path):
  """A CSV without the SOMA header raises ClipError."""
  (tmp_path / "x.csv").write_text("a,b\n1,2\n")
  with pytest.raises(ClipError, match="not a SOMA CSV"):
    read_soma_csv(tmp_path / "x.csv")


def test_joint_permutation_reorders_by_name():
  """Clip columns are reordered into robot order by name."""
  perm = joint_permutation(["b", "c", "a"], ["a", "b", "c"])
  assert list(np.array(["b", "c", "a"])[perm]) == ["a", "b", "c"]


def test_joint_permutation_names_unknown_and_missing_joints():
  """Unknown and missing joints are both named in the error."""
  with pytest.raises(
    ClipError, match=r"unknown to the robot \['x'\].*missing from the clip \['c'\]"
  ):
    joint_permutation(["a", "b", "x"], ["a", "b", "c"])


def test_clip_to_motion_maps_joints_by_name_and_resamples():
  """A clip with shuffled joint columns becomes a 50 Hz motion in robot joint order."""
  clip = standing_clip(seconds=1.0, fps=30.0)
  names = list(clip.joint_names)
  order = np.random.default_rng(0).permutation(len(names))
  shuffled = make_clip(
    clip.fps,
    clip.root_pos,
    clip.root_quat,
    [names[i] for i in order],
    clip.joint_pos[:, order],
  )
  motion = clip_to_motion(shuffled, robot_joint_names("h12"))
  assert list(motion["joint_names"]) == list(robot_joint_names("h12"))
  assert motion["joint_pos"].shape == (51, 27)
  np.testing.assert_allclose(
    motion["joint_pos"], np.tile(clip.joint_pos[0], (51, 1)), atol=1e-6
  )
  np.testing.assert_allclose(motion["joint_vel"], 0.0, atol=1e-6)


def test_clip_to_motion_velocities():
  """A tilted root yawing at 1 rad/s about world z and moving at 1 m/s gives those world velocities."""
  fps, t = 120.0, 241
  time = np.arange(t) / fps
  rot = Rotation.from_euler("z", time[:, None]) * Rotation.from_euler("y", 0.5)
  pos = np.stack([time, np.zeros(t), np.ones(t)], axis=1)
  clip = make_clip(fps, pos, rot.as_quat(scalar_first=True), ["j"], np.zeros((t, 1)))
  motion = clip_to_motion(clip, ["j"])
  np.testing.assert_allclose(
    motion["root_lin_vel_w"], [[1.0, 0.0, 0.0]] * 101, atol=1e-5
  )
  np.testing.assert_allclose(
    motion["root_ang_vel_w"], [[0.0, 0.0, 1.0]] * 101, atol=1e-5
  )
  assert float(motion["fps"][0]) == 50.0


def test_make_clip_rejects_non_unit_quaternions_before_normalising():
  """A root quaternion scaled by 2 (a wrong layout or units) raises instead of being normalised away."""
  clip = _random_clip()
  with pytest.raises(ClipError, match="not unit"):
    make_clip(
      clip.fps, clip.root_pos, 2.0 * clip.root_quat, clip.joint_names, clip.joint_pos
    )


def test_convention_check_flags_xyzw_written_clips():
  """An upright clip turned 90 deg is clean as wxyz and flagged, with the xyzw hint, when its quaternions are xyzw."""
  wxyz = Rotation.from_euler("z", np.full((10, 1), np.pi / 2)).as_quat(
    scalar_first=True
  )
  assert convention_problem(wxyz) is None
  problem = convention_problem(wxyz[:, [1, 2, 3, 0]])
  assert problem is not None and "xyzw" in problem


def test_conversion_report_counts_limit_and_floor_problems():
  """The walking clip is clean; a hip yaw at 5 rad and a pelvis sunk 0.3 m are counted per frame."""
  names = robot_joint_names("h12")
  assert report_problems(conversion_report(clip_to_motion(walking_clip(), names))) == []
  bad = standing_clip(seconds=1.0)
  bad.joint_pos = bad.joint_pos.copy()
  bad.joint_pos[:15, list(bad.joint_names).index("left_hip_yaw_joint")] = 5.0
  bad.root_pos = bad.root_pos.copy()
  bad.root_pos[:, 2] -= 0.3
  report = conversion_report(clip_to_motion(bad, names))
  # Clip frames 0-14 (to 0.467 s) and the blend toward frame 15 put motion frames 0-24 past it.
  assert report["joint_limit_frames"] == 25
  assert report["joint_limit_excess_rad"] == pytest.approx(5.0 - 0.43)
  assert report["sole_penetration_frames"] == 51
  assert report["min_sole_m"] == pytest.approx(-0.3, abs=0.01)
