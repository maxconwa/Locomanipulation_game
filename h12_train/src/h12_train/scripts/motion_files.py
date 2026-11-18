"""Resolve a ``--motion-file`` argument into motion files and check their frame rate."""

from __future__ import annotations

import glob
import os

import numpy as np


def resolve_motion_files(spec: str) -> list[str]:
  """Return the files a file, directory, glob or comma-separated list names, sorted per part."""
  files: list[str] = []
  for part in (p.strip() for p in spec.split(",")):
    path = os.path.expanduser(part)
    matches = (
      sorted(glob.glob(path, recursive=True))
      if any(c in path for c in "*?[]")
      else [path]
    )
    if not matches or not all(os.path.exists(m) for m in matches):
      raise FileNotFoundError(f"no motion file matches {part!r}")
    files.extend(matches)
  return files


def check_motion_fps(files: list[str], step_dt: float) -> None:
  """Raise ValueError naming every ``.npz`` motion whose ``fps`` is not ``1 / step_dt``.

  mjlab's ``MotionLoader`` plays one motion frame per env step whatever the file's
  ``fps``, so a motion at another rate would play at the wrong speed. Packed motion
  directories store no rate and are not checked.
  """
  rate = 1.0 / step_dt
  wrong = []
  for f in files:
    if os.path.isdir(f):
      continue
    with np.load(f) as data:
      fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    if abs(fps - rate) > 1e-6 * rate:
      wrong.append(f"{f} ({fps:g} Hz)")
  if wrong:
    raise ValueError(f"motions not at the env's {rate:g} Hz: {', '.join(wrong[:10])}")
