"""A minimal deployment loop built from an export directory alone: export.yaml, legs.pt, arms.pt.

Usage (a self-check on a rollout recorded by ``scripts/export.py``)::

  uv run python -m h12_train.scripts.deploy_reference <export dir>

``DeployPolicy`` uses only what ``export.yaml`` states (and the H1-2 MJCF it names, for
``tool_frames_in_pelvis``) to turn raw robot readings into both agents' actions and
the joints' position targets, the way a robot-side controller must: the proprio frame
from the torso IMU quaternion and gyro and the measured joints, the history ring with
its start-up padding, the commands, the action-to-target rule and the PD law. Run as a
script, it replays the ``deploy_parity.npz`` recording that export wrote and prints the
largest difference to the training-side actions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from h12_train.assets import H12_XML


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
  """Return ``R^T (0, 0, -1)`` for the IMU orientation ``R`` (world from IMU) given as wxyz; upright is (0, 0, -1)."""
  w, x, y, z = quat_wxyz
  # The third row of R, negated: R^T e_z is R's third row.
  return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


class DeployPolicy:
  """Both agents' TorchScript actors, their shared proprio history and the target rule."""

  def __init__(self, export_dir: str | Path):
    """Load ``export.yaml``, ``legs.pt`` and ``arms.pt`` from ``export_dir``."""
    export_dir = Path(export_dir)
    self.spec = yaml.safe_load((export_dir / "export.yaml").read_text())
    s = self.spec
    self.joint_names = s["joint_names"]
    self.default = np.array(s["default_joint_pos"])
    self.scale = np.array(s["action_scale"])
    self.low = np.array([s["target_limits"][j][0] for j in self.joint_names])
    self.high = np.array([s["target_limits"][j][1] for j in self.joint_names])
    self.kp, self.kd = np.array(s["kp"]), np.array(s["kd"])
    self.history_length = s["history_length"]
    self.policies = {
      a: torch.jit.load(str(export_dir / s[a]["policy"])) for a in ("legs", "arms")
    }
    self.slices = {
      a: slice(s[a]["joint_indices"][0], s[a]["joint_indices"][-1] + 1)
      for a in ("legs", "arms")
    }
    self.history: np.ndarray | None = None
    self.last_action = np.zeros(len(self.joint_names))

  def frame(
    self, imu_quat: np.ndarray, gyro: np.ndarray, q: np.ndarray, dq: np.ndarray
  ) -> np.ndarray:
    """Return one proprio frame: gravity, gyro, ``q - default``, ``dq``, the last action (87)."""
    return np.concatenate(
      [projected_gravity(imu_quat), gyro, q - self.default, dq, self.last_action]
    )

  def reset(self) -> None:
    """Forget the history; the next ``step`` pads it with its own frame and a zero last action."""
    self.history = None
    self.last_action = np.zeros(len(self.joint_names))

  def step(
    self,
    imu_quat: np.ndarray,
    gyro: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
    vel_cmd: np.ndarray,
    ee_cmd: np.ndarray,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Return both agents' raw action (27, legs then arms) and the joints' position targets (rad).

    ``imu_quat`` (wxyz, world from the torso IMU), ``gyro`` (rad/s, IMU frame), ``q``
    and ``dq`` (the encoders, joint_names order), ``vel_cmd`` ``[vx, vy, wz]`` and
    ``ee_cmd`` (18) as export.yaml defines them.
    """
    frame = self.frame(imu_quat, gyro, q, dq)
    if self.history is None:
      self.history = np.repeat(frame[None], self.history_length, axis=0)
    else:
      self.history = np.concatenate([self.history[1:], frame[None]])
    hist = torch.as_tensor(self.history, dtype=torch.float32)[None]
    cmds = {"legs": vel_cmd, "arms": ee_cmd}
    with torch.no_grad():
      action = np.concatenate(
        [
          self.policies[a](hist, torch.as_tensor(cmds[a], dtype=torch.float32)[None])[
            0
          ].numpy()
          for a in ("legs", "arms")
        ]
      )
    self.last_action = action.astype(np.float64)
    target = np.clip(self.default + self.scale * action, self.low, self.high)
    return action, target

  def torque(self, target: np.ndarray, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """Return the PD law's torque: ``kp (target - q) + kd (0 - dq)``, no feed-forward."""
    return self.kp * (target - q) - self.kd * dq


def tool_frames_in_pelvis(
  q: np.ndarray, joint_names: list[str], offset: list[float]
) -> np.ndarray:
  """Return both tool frames' poses in the pelvis frame (18: per side position + rot6d) for joint positions ``q``.

  Forward kinematics of the H1-2 MJCF with the pelvis at the origin: the pose of
  ``<side>_wrist_yaw_link`` moved by ``offset`` (m) in its own frame.
  """
  model = mujoco.MjModel.from_xml_path(str(H12_XML))
  data = mujoco.MjData(model)
  data.qpos[:7] = [
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
  ]  # the pelvis at the origin, unrotated
  for name, v in zip(joint_names, q, strict=True):
    data.qpos[model.jnt_qposadr[model.joint(name).id]] = v
  mujoco.mj_kinematics(model, data)
  out = []
  for side in ("left", "right"):
    body = model.body(f"{side}_wrist_yaw_link").id
    rot = data.xmat[body].reshape(3, 3)
    pos = data.xpos[body] + rot @ np.asarray(offset)
    out.append(np.concatenate([pos, rot[:, :2].reshape(-1)]))
  return np.concatenate(out)


def replay(export_dir: Path, recording: dict) -> float:
  """Return the largest |action difference| between ``DeployPolicy`` and the recorded training-side actions."""
  policy = DeployPolicy(export_dir)
  worst = 0.0
  for env in range(recording["actions"].shape[1]):
    policy.reset()
    for t in range(recording["actions"].shape[0]):
      if recording["reset"][t, env]:
        policy.reset()
      action, _ = policy.step(
        recording["imu_quat"][t, env],
        recording["gyro"][t, env],
        recording["q"][t, env],
        recording["dq"][t, env],
        recording["vel_cmd"][t, env],
        recording["ee_cmd"][t, env],
      )
      worst = max(worst, float(np.abs(action - recording["actions"][t, env]).max()))
  return worst


def main(argv: list[str] | None = None) -> int:
  """Replay an export directory's parity recording; exit 1 above the tolerance."""
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("export_dir", type=Path)
  parser.add_argument("--tolerance", type=float, default=1e-4)
  args = parser.parse_args(argv)
  recording = dict(np.load(args.export_dir / "deploy_parity.npz"))
  worst = replay(args.export_dir, recording)
  print(
    f"[deploy_reference] max |action diff| {worst:.3g} over {recording['actions'].shape[:2]} (steps, envs)"
  )
  return 0 if worst <= args.tolerance else 1


if __name__ == "__main__":
  sys.exit(main())
