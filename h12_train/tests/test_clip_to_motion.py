"""Tests of the clip_to_motion script: nested inputs, output names, failures and exit codes."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import standing_clip

from h12_train.clips import save_clip
from h12_train.scripts import clip_to_motion
from h12_train.scripts.motion_files import check_motion_fps


def test_cli_skips_existing_and_fails_on_bad_joints(tmp_path, capsys):
  """The script writes, skips on rerun, and exits 1 on a clip with a foreign joint."""
  save_clip(tmp_path / "in" / "a.npz", standing_clip(seconds=0.5))
  assert clip_to_motion.main([str(tmp_path / "in"), str(tmp_path / "out")]) == 0
  assert clip_to_motion.main([str(tmp_path / "in"), str(tmp_path / "out")]) == 0
  assert "0 written (0 with warnings), 1 skipped" in capsys.readouterr().out
  bad = standing_clip(seconds=0.5)
  bad.joint_names = ("waist_yaw_joint",) + bad.joint_names[1:]
  save_clip(tmp_path / "in2" / "b.npz", bad)
  assert (
    clip_to_motion.main([str(tmp_path / "in2" / "*.npz"), str(tmp_path / "out")]) == 1
  )
  assert "waist_yaw_joint" in capsys.readouterr().err


def _nested_tree(root):
  """Write an AMASS-like tree with repeated stems: CMU/01/walk, KIT/3/walk, KIT/4/walk, KIT/4/run."""
  clip = standing_clip(seconds=0.3)
  for rel in ("CMU/01/walk.npz", "KIT/3/walk.npz", "KIT/4/walk.npz", "KIT/4/run.npz"):
    save_clip(root / rel, clip)


def test_nested_directory_converts_every_clip_named_by_its_relative_path(tmp_path):
  """A nested tree with repeated stems converts every clip, each output named by its path."""
  _nested_tree(tmp_path / "selected")
  assert (
    clip_to_motion.main(
      [str(tmp_path / "selected"), str(tmp_path / "out"), "--workers", "1"]
    )
    == 0
  )
  assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
    "CMU__01__walk.npz",
    "KIT__3__walk.npz",
    "KIT__4__run.npz",
    "KIT__4__walk.npz",
  ]


def test_recursive_glob_names_outputs_relative_to_its_fixed_prefix(tmp_path):
  """A ``**`` glob reaches every depth; names are relative to the glob's leading directory."""
  _nested_tree(tmp_path / "selected")
  pattern = str(tmp_path / "selected" / "KIT" / "**" / "*.npz")
  assert clip_to_motion.main([pattern, str(tmp_path / "out")]) == 0
  assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
    "3__walk.npz",
    "4__run.npz",
    "4__walk.npz",
  ]


def test_two_files_with_one_stem_fail_before_writing(tmp_path):
  """Two file inputs that would both write walk.npz stop the script before any output."""
  _nested_tree(tmp_path / "selected")
  files = [str(tmp_path / "selected" / "KIT" / d / "walk.npz") for d in ("3", "4")]
  with pytest.raises(SystemExit, match="both convert to walk.npz"):
    clip_to_motion.main([*files, str(tmp_path / "out")])
  assert not (tmp_path / "out").exists()


def test_no_clips_found_exits_non_zero(tmp_path, capsys):
  """An input directory without clips exits 1."""
  (tmp_path / "empty").mkdir()
  assert clip_to_motion.main([str(tmp_path / "empty"), str(tmp_path / "out")]) == 1
  assert "no clips found" in capsys.readouterr().err


def test_pool_reports_corrupt_and_out_of_range_clips_and_converts_the_rest(
  tmp_path, capsys
):
  """With 4 workers and 22 clips, a truncated npz fails alone, a hip yaw past its limit
  converts with a warning, the 20 good clips convert, and the exit code is 1."""
  src = tmp_path / "in"
  clip = standing_clip(seconds=0.5)
  for i in range(20):
    save_clip(src / f"c{i:02d}.npz", clip)
  (src / "bad.npz").write_bytes((src / "c00.npz").read_bytes()[:200])
  beyond = standing_clip(seconds=0.5)
  beyond.joint_pos = beyond.joint_pos.copy()
  beyond.joint_pos[:, 0] = 5.0
  save_clip(src / "beyond.npz", beyond)
  assert clip_to_motion.main([str(src), str(tmp_path / "out"), "--workers", "4"]) == 1
  out, err = capsys.readouterr()
  assert (
    "22 clips" in out and "21 written (1 with warnings)" in out and "1 failed" in out
  )
  assert "bad.npz: error: BadZipFile" in err
  assert "beyond.npz: warning:" in err and "past joint limits" in err
  assert len(list((tmp_path / "out").iterdir())) == 21


def test_checks_error_fails_out_of_range_clips(tmp_path):
  """``--checks error`` fails a clip past its joint limits."""
  beyond = standing_clip(seconds=0.5)
  beyond.joint_pos = beyond.joint_pos.copy()
  beyond.joint_pos[:, 0] = 5.0
  save_clip(tmp_path / "beyond.npz", beyond)
  assert (
    clip_to_motion.main(
      [str(tmp_path / "beyond.npz"), str(tmp_path / "out"), "--checks", "error"]
    )
    == 1
  )


def test_training_refuses_motions_at_another_rate(tmp_path):
  """check_motion_fps names a motion whose fps is not the env step rate."""
  save_clip(tmp_path / "a.npz", standing_clip(seconds=0.3))
  clip_to_motion.main([str(tmp_path / "a.npz"), str(tmp_path / "out")])
  check_motion_fps([str(tmp_path / "out" / "a.npz")], 0.02)
  data = dict(np.load(tmp_path / "out" / "a.npz"))
  data["fps"] = np.array([30.0])
  np.savez(tmp_path / "out" / "b.npz", **data)
  with pytest.raises(ValueError, match="b.npz"):
    check_motion_fps([str(tmp_path / "out" / "b.npz")], 0.02)
