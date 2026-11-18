"""Convert kinematic clips to mjlab tracking motions at the env's 50 Hz.

Usage:
  uv run python -m h12_train.scripts.clip_to_motion <input> [<input> ...] <out dir>
      [--robot h12|g1] [--overwrite] [--workers N] [--checks warn|error|off]

Each input is a clip ``.npz``, a SOMA retargeter ``.csv`` (read as a clip at 120 fps),
a directory (its ``*.npz`` and ``*.csv`` at any depth) or a quoted glob (``**`` matches
any depth). Each clip becomes ``<out dir>/<name>.npz``, where ``<name>`` is its path
relative to its input root with ``/`` replaced by ``__`` and the suffix dropped: a
directory input is its own root (``KIT/3/walk.npz`` under it becomes ``KIT__3__walk``),
a glob's root is its longest leading path without glob characters, and a file input's
root is its own directory (its name is its stem). Two clips with one name fail before
anything is written. Clips are written at ``motion.MOTION_FPS`` (mjlab plays one frame
per env step and ignores the stored rate), their joints mapped by name onto the robot's;
a clip with a joint the robot lacks, or missing one it has, fails.

``--checks`` (H1-2 only; ``motion.conversion_report``): ``warn`` (default) prints each
clip's frames past joint limits, frames with a sole below the floor and a pelvis that
is not upright (a likely xyzw quaternion) and converts it; ``error`` fails such a clip;
``off`` skips the checks. Existing outputs are skipped unless ``--overwrite``.

Exit codes: 0 when every clip converted or was skipped, 1 when any clip failed (after
converting the rest) or no input clip was found.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from h12_train.clips import ClipError, load_clip, read_soma_csv
from h12_train.motion import (
  clip_to_motion,
  conversion_report,
  report_problems,
  robot_joint_names,
)

_SUFFIXES = (".npz", ".csv")
_GLOB_CHARS = "*?["
CHECK_MODES = ("warn", "error", "off")


def _glob_root(pattern: str) -> Path:
  """Return the longest leading directory of ``pattern`` that has no glob characters."""
  fixed = []
  for part in Path(pattern).parts:
    if any(c in part for c in _GLOB_CHARS):
      break
    fixed.append(part)
  return Path(*fixed) if fixed else Path(".")


def output_name(src: Path, root: Path) -> str:
  """Return a clip's output name: its path relative to ``root``, ``/`` as ``__``, no suffix."""
  rel = src.relative_to(root) if src.is_relative_to(root) else Path(src.name)
  return "__".join(rel.with_suffix("").parts)


def expand_inputs(inputs: list[str]) -> list[tuple[Path, str]]:
  """Return (clip file, output name) of every clip the inputs name, sorted by file.

  Raises SystemExit when a glob matches no clip or two clips share an output name.
  """
  found: dict[Path, str] = {}
  for item in inputs:
    item = os.path.expanduser(item)
    if os.path.isdir(item):
      root = Path(item)
      matches = [p for p in root.rglob("*") if p.suffix in _SUFFIXES and p.is_file()]
    elif os.path.isfile(item):
      root = Path(item).parent
      matches = [Path(item)]
    else:
      root = _glob_root(item)
      matches = [
        Path(p) for p in glob.glob(item, recursive=True) if Path(p).suffix in _SUFFIXES
      ]
      if not matches:
        raise SystemExit(f"no clips match {item!r}")
    for p in matches:
      found.setdefault(p, output_name(p, root))
  names: dict[str, Path] = {}
  for p, name in sorted(found.items()):
    if name in names:
      raise SystemExit(f"{names[name]} and {p} both convert to {name}.npz")
    names[name] = p
  return sorted(found.items())


def convert_one(
  src: Path,
  dst: Path,
  robot_joints: tuple[str, ...],
  checks: str = "warn",
  overwrite: bool = False,
) -> str:
  """Convert one clip to ``dst``; return 'done', 'skipped' or 'done (warning: ...)'.

  Raises ClipError on a bad clip, or with ``checks='error'`` on a failed check.
  """
  if dst.exists() and not overwrite:
    return "skipped"
  clip = read_soma_csv(src) if src.suffix == ".csv" else load_clip(src)
  arrays = clip_to_motion(clip, robot_joints)
  problems = report_problems(conversion_report(arrays)) if checks != "off" else []
  if problems and checks == "error":
    raise ClipError("; ".join(problems))
  # Written under a temporary name and renamed, so an interrupted run leaves no partial file.
  tmp = dst.with_name(f".{dst.stem}.tmp.npz")
  np.savez(tmp, **arrays)
  os.replace(tmp, dst)
  return f"done (warning: {'; '.join(problems)})" if problems else "done"


def _worker(args: tuple) -> tuple[str, str]:
  """Convert one clip in a pool process; return (source, status or 'error: ...').

  Every exception is caught, so one unreadable file (a truncated zip, a missing key)
  fails only its own clip.
  """
  src = args[0]
  try:
    return str(src), convert_one(*args)
  except Exception as e:
    return str(src), f"error: {type(e).__name__}: {e}"


def main(argv: list[str] | None = None) -> int:
  """Convert the clips named on the command line; return the exit code."""
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("paths", nargs="+", help="clip inputs, then the output directory")
  parser.add_argument("--robot", default="h12", choices=("h12", "g1"))
  parser.add_argument(
    "--overwrite", action="store_true", help="rewrite existing outputs"
  )
  parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
  parser.add_argument(
    "--checks", default="warn", choices=CHECK_MODES, help="H1-2 conversion checks"
  )
  args = parser.parse_args(argv)
  if len(args.paths) < 2:
    parser.error("give at least one input and the output directory")
  *inputs, out = args.paths
  out_dir = Path(os.path.expanduser(out))
  clips = expand_inputs(inputs)
  if not clips:
    print(f"[clip_to_motion] no clips found in {inputs}", file=sys.stderr)
    return 1
  out_dir.mkdir(parents=True, exist_ok=True)
  robot_joints = robot_joint_names(args.robot)
  checks = args.checks if args.robot == "h12" else "off"

  jobs = [
    (src, out_dir / f"{name}.npz", robot_joints, checks, args.overwrite)
    for src, name in clips
  ]
  counts = {"done": 0, "skipped": 0, "error": 0, "warned": 0}
  if args.workers <= 1 or len(jobs) < 8:
    results = [_worker(job) for job in jobs]
  else:
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
      chunk = max(1, len(jobs) // (args.workers * 8))
      results = list(pool.map(_worker, jobs, chunksize=chunk))
  for src, status in results:
    if status.startswith("error"):
      counts["error"] += 1
      print(f"[clip_to_motion] {src}: {status}", file=sys.stderr)
    elif status.startswith("done (warning"):
      counts["done"] += 1
      counts["warned"] += 1
      print(f"[clip_to_motion] {src}: {status[6:-1]}", file=sys.stderr)
    else:
      counts[status] += 1
  print(
    f"[clip_to_motion] {len(clips)} clips -> {out_dir}: {counts['done']} written "
    f"({counts['warned']} with warnings), {counts['skipped']} skipped (exist), {counts['error']} failed"
  )
  return 1 if counts["error"] else 0


if __name__ == "__main__":
  sys.exit(main())
