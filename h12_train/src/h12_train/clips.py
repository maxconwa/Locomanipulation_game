"""Read, write and validate kinematic clips, and read SOMA retargeter CSVs as clips.

A clip is one ``.npz`` with ``fps`` (scalar), ``root_pos`` (T, 3; pelvis position, m,
world, z up), ``root_quat`` (T, 4; pelvis orientation, wxyz, world), ``joint_names``
(N,; the robot's joint names) and ``joint_pos`` (T, N; rad). It is the contract between
the data pipeline (``tools/amass``) and training (``docs/supermimic/plan.md``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

QUAT_NORM_TOLERANCE = 1e-3  # largest |norm - 1| of a stored root quaternion
CLIP_KEYS = ("fps", "root_pos", "root_quat", "joint_names", "joint_pos")

# SOMA retargeter CSV layout: Frame, root translation (cm), root xyz Euler (deg), joints (deg).
SOMA_CSV_FPS = 120.0
_SOMA_ROOT_COLUMNS = (
  "Frame",
  "root_translateX",
  "root_translateY",
  "root_translateZ",
  "root_rotateX",
  "root_rotateY",
  "root_rotateZ",
)


class ClipError(ValueError):
  """A clip that breaks the format."""


@dataclass
class Clip:
  """One kinematic clip: the pelvis pose and the joint positions per frame."""

  fps: float
  root_pos: np.ndarray
  root_quat: np.ndarray
  joint_names: tuple[str, ...]
  joint_pos: np.ndarray

  @property
  def num_frames(self) -> int:
    """Return the number of frames."""
    return int(self.joint_pos.shape[0])

  @property
  def duration(self) -> float:
    """Return the time from the first frame to the last, ``(num_frames - 1) / fps``, s."""
    return (self.num_frames - 1) / self.fps

  def validate(self) -> None:
    """Raise ClipError unless every field has the format's shape and values."""
    if not np.isfinite(self.fps) or self.fps <= 0:
      raise ClipError(f"fps must be positive, got {self.fps}")
    t = self.num_frames
    if t < 2:
      raise ClipError(f"a clip needs at least 2 frames, got {t}")
    n = len(self.joint_names)
    if n == 0:
      raise ClipError("joint_names is empty")
    if len(set(self.joint_names)) != n:
      raise ClipError("joint_names has duplicates")
    for name, arr, shape in (
      ("root_pos", self.root_pos, (t, 3)),
      ("root_quat", self.root_quat, (t, 4)),
      ("joint_pos", self.joint_pos, (t, n)),
    ):
      if arr.shape != shape:
        raise ClipError(f"{name} has shape {arr.shape}, expected {shape}")
      if not np.all(np.isfinite(arr)):
        raise ClipError(f"{name} has non-finite values")
    norms = np.linalg.norm(self.root_quat, axis=1)
    if np.max(np.abs(norms - 1.0)) > QUAT_NORM_TOLERANCE:
      raise ClipError(
        f"root_quat is not unit (norms {norms.min():.4f}..{norms.max():.4f})"
      )


def make_clip(
  fps: float,
  root_pos: np.ndarray,
  root_quat: np.ndarray,
  joint_names,
  joint_pos: np.ndarray,
) -> Clip:
  """Build a validated clip, as float64 arrays with a unit, sign-continuous quaternion.

  Raises ClipError when ``root_quat`` is not unit to 1e-3 as given: it is normalised
  only to remove float rounding, never to hide a wrong layout or scale.
  """
  quat = np.asarray(root_quat, dtype=np.float64)
  if quat.ndim != 2 or quat.shape[1] != 4 or not np.all(np.isfinite(quat)):
    raise ClipError(f"root_quat must be finite with shape (T, 4), got {quat.shape}")
  norms = np.linalg.norm(quat, axis=1)
  if np.max(np.abs(norms - 1.0)) > QUAT_NORM_TOLERANCE:
    raise ClipError(
      f"root_quat is not unit (norms {norms.min():.4f}..{norms.max():.4f})"
    )
  quat = quat / norms[:, None]
  # q and -q are one rotation; flipping to the previous frame's hemisphere keeps
  # interpolation and finite differences smooth.
  flips = np.cumprod(np.where(np.sum(quat[1:] * quat[:-1], axis=1) < 0, -1.0, 1.0))
  quat[1:] *= flips[:, None]
  clip = Clip(
    fps=float(np.asarray(fps).reshape(())),
    root_pos=np.asarray(root_pos, dtype=np.float64),
    root_quat=quat,
    joint_names=tuple(str(n) for n in joint_names),
    joint_pos=np.asarray(joint_pos, dtype=np.float64),
  )
  clip.validate()
  return clip


def save_clip(path: str | os.PathLike, clip: Clip) -> None:
  """Validate the clip and write it to ``path`` as an uncompressed npz."""
  clip.validate()
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  np.savez(
    path,
    fps=np.float64(clip.fps),
    root_pos=clip.root_pos,
    root_quat=clip.root_quat,
    joint_names=np.array(clip.joint_names),
    joint_pos=clip.joint_pos,
  )


def load_clip(path: str | os.PathLike) -> Clip:
  """Read and validate the clip at ``path``; raise ClipError naming the file if bad."""
  with np.load(path, allow_pickle=False) as data:
    missing = [k for k in CLIP_KEYS if k not in data]
    if missing:
      raise ClipError(f"{path}: missing keys {missing}")
    try:
      return make_clip(
        data["fps"],
        data["root_pos"],
        data["root_quat"],
        data["joint_names"],
        data["joint_pos"],
      )
    except ClipError as e:
      raise ClipError(f"{path}: {e}") from e


def read_soma_csv(path: str | os.PathLike, fps: float = SOMA_CSV_FPS) -> Clip:
  """Read a SOMA retargeter CSV (header row, root cm and xyz Euler deg, joints deg) as a clip."""
  with open(path) as f:
    header = f.readline().strip().split(",")
  if tuple(header[: len(_SOMA_ROOT_COLUMNS)]) != _SOMA_ROOT_COLUMNS:
    raise ClipError(f"{path}: not a SOMA CSV, header starts {header[:7]}")
  rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
  if rows.shape[1] != len(header):
    raise ClipError(f"{path}: {rows.shape[1]} columns, header has {len(header)}")
  root_pos = rows[:, 1:4] * 0.01  # cm -> m
  # scipy's lowercase 'xyz' is extrinsic, as tools/render_motion.py reads these CSVs.
  xyzw = Rotation.from_euler("xyz", rows[:, 4:7], degrees=True).as_quat()
  root_quat = xyzw[:, [3, 0, 1, 2]]
  joint_names = header[len(_SOMA_ROOT_COLUMNS) :]
  joint_pos = np.deg2rad(rows[:, len(_SOMA_ROOT_COLUMNS) :])
  return make_clip(fps, root_pos, root_quat, joint_names, joint_pos)


def joint_permutation(clip_joints, robot_joints) -> np.ndarray:
  """Return indices that reorder clip joint columns into ``robot_joints`` order.

  Raises ClipError naming every clip joint the robot does not have and every robot
  joint the clip lacks.
  """
  clip_joints = [str(n) for n in clip_joints]
  robot_joints = [str(n) for n in robot_joints]
  unknown = [n for n in clip_joints if n not in robot_joints]
  missing = [n for n in robot_joints if n not in clip_joints]
  if unknown or missing:
    raise ClipError(
      f"joint mismatch: unknown to the robot {unknown}, missing from the clip {missing}"
    )
  index = {n: i for i, n in enumerate(clip_joints)}
  return np.array([index[n] for n in robot_joints], dtype=np.int64)
