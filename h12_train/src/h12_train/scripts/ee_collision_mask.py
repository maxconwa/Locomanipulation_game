"""Mark the clip frames whose arm pose self-collides on a standing robot.

Usage (from the h12_train project)::

  uv run python -m h12_train.scripts.ee_collision_mask --motions '<motions>/*.npz' --out <mask>.npz [--workers N]

Stage 2 draws its tool-frame commands from clip frames (``goals.sample_commands``). The
AMASS retarget has no collision terms, so some frames put a gripper inside the hip or
thigh. For every frame this sets the torso and arm joints to the clip's, the legs to the
default pose (the command is given in the pelvis frame to a robot whose legs do
something else), and runs MuJoCo's collision pass on the training collision model; a
frame with any contact is marked. ``--out`` gets ``names`` (file stems, sorted),
``lengths`` (frames per file) and ``collide`` (uint8, the files' frames concatenated).
``CommandSamplingCfg.ee_collision_mask`` names the file for a stage-2 run. CPU only.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tyro

_SIM = None
ARM_FIRST = 12  # joint order: 12 leg joints, then the torso and both arms


def _mask(path: str) -> np.ndarray:
  """Return the per-frame collision flags of one motion file."""
  global _SIM
  import mujoco

  if _SIM is None:
    import triton  # noqa: F401
    import mjlab  # noqa: F401

    from h12_train.scripts.render_stage1 import CpuSim

    _SIM = CpuSim()
  sim = _SIM
  m, d = sim.model, sim.data
  clip = np.load(path)
  assert [str(n) for n in clip["joint_names"]] == list(sim.joint_names), path
  q = clip["joint_pos"]
  d.qpos[:] = 0
  d.qpos[sim.qroot + 2], d.qpos[sim.qroot + 3] = 1.2, 1.0  # off the floor, upright
  d.qpos[sim.qadr] = sim.default
  out = np.zeros(len(q), np.uint8)
  arm = sim.qadr[ARM_FIRST:]
  for i in range(len(q)):
    d.qpos[arm] = q[i, ARM_FIRST:]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    out[i] = d.ncon > 0
  return out


@dataclass
class Args:
  """Command-line options of ee_collision_mask."""

  motions: str
  """A glob of motion files."""
  out: str
  workers: int = 16


def main() -> None:
  """Compute and save the mask."""
  import glob

  args = tyro.cli(Args)
  os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
  files = sorted(glob.glob(args.motions))
  if not files:
    raise SystemExit(f"no motion files match {args.motions}")
  with Pool(args.workers) as pool:
    masks = pool.map(_mask, files, chunksize=16)
  collide = np.concatenate(masks)
  np.savez_compressed(
    args.out,
    names=np.array([Path(f).stem for f in files]),
    lengths=np.array([len(x) for x in masks]),
    collide=collide,
  )
  sys.stdout.write(
    f"{len(files)} files, {len(collide)} frames, {100 * collide.mean():.2f}% self-colliding -> {args.out}\n"
  )


if __name__ == "__main__":
  main()
