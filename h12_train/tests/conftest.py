"""Shared fixtures: procedurally generated H1-2 clips and motions; no mocap file is needed."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from h12_train.clips import make_clip, save_clip
from h12_train.motion import robot_joint_names
from h12_train.scripts.clip_to_motion import convert_one

requires_gpu = pytest.mark.skipif(
  not torch.cuda.is_available(), reason="needs a CUDA GPU"
)
# The knees-bent keyframe (h12_constants.KNEES_BENT_KEYFRAME), by joint-name suffix.
KEYFRAME = {
  "hip_pitch": -0.3,
  "knee": 0.6,
  "ankle_pitch": -0.3,
  "shoulder_pitch": 0.3,
  "elbow": 0.3,
}
KEYFRAME_ROOT_HEIGHT = 0.993  # m


def keyframe_pose(names) -> np.ndarray:
  """Return the knees-bent keyframe's joint positions in ``names`` order, shoulder rolls included."""
  names = list(names)
  q = np.array(
    [
      next((v for k, v in KEYFRAME.items() if n.endswith(f"_{k}_joint")), 0.0)
      for n in names
    ]
  )
  q[names.index("left_shoulder_roll_joint")] = 0.2
  q[names.index("right_shoulder_roll_joint")] = -0.2
  return q


def standing_clip(seconds: float = 2.0, fps: float = 30.0):
  """Return a clip holding the H1-2's knees-bent keyframe pose for ``seconds``."""
  names = robot_joint_names("h12")
  t = int(seconds * fps) + 1
  root_pos = np.tile([0.0, 0.0, KEYFRAME_ROOT_HEIGHT], (t, 1))
  root_quat = np.tile([1.0, 0.0, 0.0, 0.0], (t, 1))
  return make_clip(
    fps, root_pos, root_quat, names, np.tile(keyframe_pose(names), (t, 1))
  )


def walking_clip(
  seconds: float = 4.0, fps: float = 30.0, speed: float = 0.5, yaw_rate: float = 0.1
):
  """Return a procedural walking-like clip: legs and arms swinging about the keyframe at
  0.9 Hz while the pelvis moves forward at ``speed`` (m/s) and turns at ``yaw_rate`` (rad/s).

  Each ankle pitch cancels its hip pitch and knee, so the soles stay parallel to the
  pelvis; it is a kinematic test signal, not a physically consistent gait.
  """
  names = list(robot_joint_names("h12"))
  t = np.arange(int(seconds * fps) + 1) / fps
  phase = 2 * math.pi * 0.9 * t
  q = np.tile(keyframe_pose(names), (len(t), 1))
  for side, sign in (("left", 1.0), ("right", -1.0)):
    s = sign * np.sin(phase)
    hip = -0.3 + 0.3 * s
    knee = 0.6 + 0.25 * np.maximum(-s, 0.0)
    q[:, names.index(f"{side}_hip_pitch_joint")] = hip
    q[:, names.index(f"{side}_knee_joint")] = knee
    q[:, names.index(f"{side}_ankle_pitch_joint")] = -(hip + knee)
    q[:, names.index(f"{side}_shoulder_pitch_joint")] = 0.3 - 0.25 * s
    q[:, names.index(f"{side}_elbow_joint")] = 0.3 + 0.1 * np.abs(s)
  q[:, names.index("torso_joint")] = 0.05 * np.sin(phase)
  yaw = yaw_rate * t
  root_pos = np.stack(
    [
      speed * np.cumsum(np.cos(yaw)) / fps,
      speed * np.cumsum(np.sin(yaw)) / fps,
      KEYFRAME_ROOT_HEIGHT - 0.01 * np.cos(2 * phase),
    ],
    axis=1,
  )
  root_quat = Rotation.from_euler("z", yaw[:, None]).as_quat(scalar_first=True)
  return make_clip(fps, root_pos, root_quat, names, q)


def motion_from_clip(tmp: Path, name: str, clip) -> Path:
  """Save ``clip`` and convert it with clip_to_motion; return the motion file."""
  save_clip(tmp / f"{name}_clip.npz", clip)
  out = tmp / f"{name}.npz"
  assert convert_one(
    tmp / f"{name}_clip.npz", out, robot_joint_names("h12"), "off"
  ).startswith("done")
  return out


@pytest.fixture(scope="session")
def standing_motion(tmp_path_factory) -> Path:
  """Return an mjlab motion file of the standing clip, made by clip_to_motion."""
  return motion_from_clip(
    tmp_path_factory.mktemp("motion"), "standing", standing_clip()
  )


@pytest.fixture(scope="session")
def walk_motion(tmp_path_factory) -> Path:
  """Return an mjlab motion file of the procedural walking clip, made by clip_to_motion."""
  return motion_from_clip(tmp_path_factory.mktemp("motion"), "walk", walking_clip())
