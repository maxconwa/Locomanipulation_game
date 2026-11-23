"""Write a stage-2 run's export in the layout the repository's ``evals/`` load, so its scorecards run unchanged.

Usage (from the h12_train project; the run needs ``scripts.export`` first)::

  uv run python -m h12_train.scripts.export_for_evals <stage-2 run dir>

``evals/mujoco`` drives an export through ``MarlMujoco``: it calls ``legs.pt`` and
``arms.pt`` with one observation vector each and applies the legs' action as
``default + scale * action`` and the arms' as IK plus a residual. This writes, to
``logs/evals/<run>/mujoco/exports/export_<iteration>`` (where ``evals`` caches a
checkpoint's export) and with ``<run>/checkpoints/agent_<iteration>.pt`` pointing at the
run's checkpoint so ``--checkpoint`` resolves to it:

- ``legs.pt`` / ``arms.pt``: each wraps *both* of the run's exported actors. ``evals``
  gives every actor the same observation (set by ``legs_obs_terms`` /
  ``arms_obs_terms`` below: torso IMU gravity and gyro, ``q - default``, ``dq``, the
  velocity command, both wrist goals), so each wrapper rebuilds the 87-wide proprio frame
  and the 10-frame history the actors trained on, steps both actors and returns its own
  body's action. The history and the last action live in the tensors ``evals`` carries
  for recurrent actors (``hidden_size``), so an episode reset clears them. The arms'
  command is the tool frames of the two wrist goals (``lmg_deploy.supermimic``'s
  conversion).
- ``policy.yaml`` + ``export.yaml``: the run's gains, default pose, action scales and
  target limits under the keys ``evals`` reads. ``arm_ik.trajectory`` with a zero posture
  action and a residual cutoff far above the control rate makes the arms' target
  ``default + scale * action``: the run's own action rule.
- ``arm_goals.npz``: the arm goal table (``arm_seed_table``), wrist poses of clip frames
  with both tool frames ``--ee-front-x`` in front of the pelvis: the arms' training
  distribution.

What ``evals`` fixes and this cannot change: the torso joint is held at 0 rad (the arms
actor's torso action is computed, fed back as its last action, and not applied); each
arm's goal is drawn from the table independently (training drew both from one frame);
the joint velocity noise is +-1.5 rad/s (training: +-0.5); a robot starts standing at
the default pose (training: clip frames). ``command_ranges`` gives the legs scorecard
its range edge per axis, applied with both signs: the trained ranges' smaller side.
"""

from __future__ import annotations

import os

# Nothing is rendered here: any MUJOCO_GL but osmesa keeps render_stage1 from re-executing itself for OSMesa.
os.environ["MUJOCO_GL"] = "egl"

import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

from h12_train.scripts import render_stage1 as s1  # noqa: E402  (first: it fixes the import order)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402
import yaml  # noqa: E402
from supermimic.utils.helpers import rot6d_to_matrix  # noqa: E402

from h12_train.marl import goals  # noqa: E402
from h12_train.scripts import render_stage2 as s2  # noqa: E402
from h12_train.scripts.render_stage1 import MOTIONS, REPO_ROOT, CpuSim  # noqa: E402

PROPRIO = 60  # gravity 3, gyro 3, q - default 27, dq 27; the frame adds the last action (27)
FRAME = 87
OBS_TERMS = ["projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "velocity_commands", "ee_targets"]
CL_MJCF = REPO_ROOT / "third_party" / "CL_Assets" / "mujoco_assets" / "h1_2_magpie.xml"


@dataclass
class Args:
  """Command-line options of export_for_evals."""

  run_dir: tyro.conf.Positional[Path]
  ee_front_x: float = 0.25
  ee_pool: int = 40
  """Motions (drawn with seed 0) whose frames make the arm goal table."""
  lmg_deploy_dir: Path | None = None
  """Also write the export GOLEM's ``lmg_deploy`` runs (``legs.pt``, ``arms.pt``, ``export.yaml``) to this folder,
  beside the package's own deploy template: its observation order, and the arms' action with the torso's first
  (``torso_action_scale``)."""


class EvalsActor(torch.nn.Module):
  """Both exported actors behind the call ``evals`` makes of a recurrent actor: ``(obs, h, c) -> (action, h, c)``."""

  def __init__(self, legs, arms, body: str, history_length: int, offset: list[float], deploy: bool = False):
    super().__init__()
    self.legs, self.arms = legs, arms
    self.is_legs = body == "legs"
    # lmg_deploy's layout: its observation order (DEPLOY_TERMS), and the arms' action keeps the torso's
    self.deploy = deploy
    self.history_length = history_length
    self.num_layers = 1
    self.frame, self.proprio = FRAME, PROPRIO
    self.hidden_size = history_length * FRAME + 27 + 1  # history, last action, started flag
    self.register_buffer("offset", torch.tensor(offset, dtype=torch.float32))

  def tool_command(self, ee: torch.Tensor) -> torch.Tensor:
    """Return the arms' command (1, 18) for wrist goals ``ee`` (2, 7): xyz and quaternion xyzw, pelvis frame."""
    x, y, z, w = ee[:, 3], ee[:, 4], ee[:, 5], ee[:, 6]
    rot = torch.stack(
      [
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
      ],
      dim=-1,
    ).view(2, 3, 3)
    pos = ee[:, :3] + (rot @ self.offset[:, None])[:, :, 0]
    return torch.cat([pos, rot[:, :, :2].reshape(2, 6)], dim=-1).reshape(1, 18)

  def forward(self, obs: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
    n = self.history_length * self.frame
    state = h[0]
    if self.deploy:  # gyro, gravity, velocity command, wrist goals, q - default, dq
      proprio = torch.cat([obs[:, 3:6], obs[:, 0:3], obs[:, 23:77]], dim=-1)
      vel, ee = obs[:, 6:9], obs[:, 9:23].view(2, 7)
    else:
      proprio = obs[:, :self.proprio]
      vel = obs[:, self.proprio : self.proprio + 3]
      ee = obs[:, self.proprio + 3 : self.proprio + 17].view(2, 7)
    frame = torch.cat([proprio, state[:, n : n + 27]], dim=-1)
    if float(state[0, n + 27]) < 0.5:
      history = frame.unsqueeze(1).repeat(1, self.history_length, 1)
    else:
      history = torch.cat([state[:, :n].view(1, self.history_length, self.frame)[:, 1:], frame.unsqueeze(1)], dim=1)
    legs = self.legs(history, vel)
    arms = self.arms(history, self.tool_command(ee))
    new = torch.cat([history.flatten(1), legs, arms, torch.ones(1, 1)], dim=-1).unsqueeze(0)
    # evals holds the torso joint itself: the arms' action is the 14 arm joints'; lmg_deploy takes the torso's too
    out = legs if self.is_legs else (arms if self.deploy else arms[:, 1:])
    return out, new, c


def rest_pose(default: list[float]) -> list[list[float]]:
  """Return both wrists' pose (xyz, quaternion wxyz) in the pelvis frame at the default joint pose, on evals' model."""
  from evals.mujoco.sim import ALL_NAMES, relative

  m = mujoco.MjModel.from_xml_path(str(CL_MJCF))
  d = mujoco.MjData(m)
  for name, q in zip(ALL_NAMES, default, strict=True):
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]] = q
  mujoco.mj_forward(m, d)
  out = []
  for side in ("left", "right"):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")
    out.append(relative(d.qpos[0:3], d.qpos[3:7], np.r_[d.xpos[b], d.xquat[b]]).tolist())
  return out


def goal_table(args: Args, offset: np.ndarray) -> np.ndarray:
  """Return wrist goals (rows, 2, 7: xyz, quaternion wxyz, pelvis frame) of clip frames with both tool frames in front."""
  sim = CpuSim()
  names = sorted(p.name for p in MOTIONS.glob("*.npz"))
  names = random.Random(0).sample(names, min(args.ee_pool, len(names)))
  load = lambda n: s2.MotionLoader(str(MOTIONS / n), sim.fk, device="cpu")  # noqa: E731
  ee = torch.cat([goals.ClipTables(load(m)).ee for m in (*s1.DEFAULT_MOTIONS, *names)])
  ee = ee[(ee[..., 0] >= args.ee_front_x).all(-1)]
  rot = rot6d_to_matrix(ee[..., 3:]).numpy()  # (rows, 2, 3, 3)
  pos = ee[..., :3].numpy() - rot @ offset
  quat = np.zeros((*rot.shape[:2], 4))
  for i in range(rot.shape[0]):
    for a in range(2):
      mujoco.mju_mat2Quat(quat[i, a], rot[i, a].reshape(-1).astype(np.float64))
  quat *= np.where(quat[..., :1] < 0, -1.0, 1.0)
  return np.concatenate([pos, quat], axis=-1)


def main() -> None:
  import sys

  sys.path.insert(0, str(REPO_ROOT))
  from evals.common import outputs

  args = tyro.cli(Args)
  run_dir = args.run_dir.resolve()
  src = run_dir / "export"
  cfg = yaml.safe_load((src / "export.yaml").read_text())
  step = json.loads((run_dir / "checkpoint.json").read_text())["iteration"]
  out = outputs.eval_dir(run_dir.name, "mujoco", "exports") / f"export_{step}"
  out.mkdir(parents=True, exist_ok=True)
  offset = cfg["arms"]["command"]["end_effector"]["offset_m"]
  for body in ("legs", "arms"):
    actors = [torch.jit.load(str(src / f"{a}.pt"), map_location="cpu").eval() for a in ("legs", "arms")]
    wrapper = torch.jit.script(EvalsActor(*actors, body, cfg["history_length"], offset).eval())
    wrapper.save(str(out / f"{body}.pt"))
  table = goal_table(args, np.array(offset))
  np.savez(out / "arm_goals.npz", poses_0=table[:, 0], poses_1=table[:, 1])
  ranges = cfg["legs"]["command"]["trained_ranges"]
  names = cfg["joint_names"]
  scale = cfg["action_scale"]
  policy = {
    "control_dt": cfg["control_dt"],
    "kp": cfg["kp"],
    "kd": cfg["kd"],
    "default_joint_pos": cfg["default_joint_pos"],
    "legs": {"policy": "legs.pt", "action_scale": 0.25},
    "arms": {"policy": "arms.pt", "residual_scale": 0.05, "max_ik_step": 100.0, "residual_cutoff_hz": 1000.0},
    "leg_action_scales": scale[:12],
    "arm_residual_scales": scale[13:],
    "max_ik_step": 100.0,  # the trajectory target reaches the default pose in one step
    "residual_cutoff_hz": 1000.0,  # no low-pass on the arms' action
    "arm_ik": {
      "trajectory": True, "trajectory_max_vel": None, "posture_actions": False, "posture_from_command": False,
      "posture_scale": 0.0, "posture_gain": 0.0, "limit_margin": 0.0, "gravity_offset": False,
    },
    "clip_actions": 100.0,
    "command_filter_tau": 0.0,
    "gait_period": 0.8,  # the policies have no gait clock: the scorecard's averaging window
    "zero_cmd_eps": 0.1,
    "gait_phase_cos": False,
    "imu": {"frame": "imu_link", "offset": [0.0, 0.0, 0.0]},
    "legs_obs_terms": OBS_TERMS,
    "arms_obs_terms": OBS_TERMS,
    "target_limits": cfg["target_limits"],
    "rest_pose": rest_pose(cfg["default_joint_pos"]),
    "arm_goals": True,
    "arm_goal_frame": "pelvis",
    "arm_goal_keeps_walking": True,
    "arm_seed_table": "arm_goals.npz",
    # the range edge the legs scorecard commands with both signs: each trained range's smaller side
    "command_ranges": {k: [-min(abs(v[0]), abs(v[1])), min(abs(v[0]), abs(v[1]))] for k, v in ranges.items()},
  }
  assert names == __import__("evals.mujoco.sim", fromlist=["ALL_NAMES"]).ALL_NAMES, "joint orders differ"
  (out / "policy.yaml").write_text(yaml.safe_dump(policy, sort_keys=False))
  (out / "export.yaml").write_text(yaml.safe_dump({"source": {"run": run_dir.name, "iteration": step, "trainer": "h12_train"}}, sort_keys=False))
  link = run_dir / "checkpoints" / f"agent_{step}.pt"
  if not link.exists():
    os.link(run_dir / "checkpoint.pt", link)  # a hard link: evals resolve the path to find the run
  shutil.copy(src / "export.yaml", out / "h12_train_export.txt")
  print(f"[export_for_evals] {out}\n[export_for_evals] checkpoint for evals: {link}\n"
        f"[export_for_evals] arm goal table: {len(table)} rows")
  if args.lmg_deploy_dir is not None:
    write_lmg_deploy(args.lmg_deploy_dir, src, cfg, policy)


DEPLOY_TERMS = ["base_ang_vel", "projected_gravity", "velocity_commands", "ee_targets", "joint_pos", "joint_vel"]


def write_lmg_deploy(out: Path, src: Path, cfg: dict, policy: dict) -> None:
  """Write the run's export for GOLEM's ``lmg_deploy`` to ``out``: the actors and an ``export.yaml`` over its template.

  ``policy`` is the settings written for ``evals``; the differences are ``lmg_deploy``'s observation order, the
  torso driven by the arms' first action, the trained command ranges, and the keys only ``lmg_deploy`` reads.
  """
  out.mkdir(parents=True, exist_ok=True)
  offset = cfg["arms"]["command"]["end_effector"]["offset_m"]
  for body in ("legs", "arms"):
    actors = [torch.jit.load(str(src / f"{a}.pt"), map_location="cpu").eval() for a in ("legs", "arms")]
    torch.jit.script(EvalsActor(*actors, body, cfg["history_length"], offset, deploy=True).eval()).save(str(out / f"{body}.pt"))
  scale = cfg["action_scale"]
  export = {k: v for k, v in policy.items() if k not in ("arm_seed_table", "gait_period")}
  export.update({
    "legs": {"policy": "legs.pt", "num_obs": 77, "num_actions": 12, "action_scale": 0.25},
    "arms": {"policy": "arms.pt", "num_obs": 77, "num_actions": 15, "residual_scale": 0.05, "residual_cutoff_hz": 1000.0,
             "ee_frames": ["left_wrist_yaw_link", "right_wrist_yaw_link"], "ik_damping": 0.05, "max_ik_step": 100.0},
    "torso_action_scale": scale[12],  # the arms' first action drives the torso joint
    "arm_ik": {**policy["arm_ik"], "rot_weight": 0.3},
    "legs_obs_terms": DEPLOY_TERMS,
    "arms_obs_terms": DEPLOY_TERMS,
    "torque_headroom": None,  # the run's targets are bounded by target_limits only
    "command_ranges": cfg["legs"]["command"]["trained_ranges"],
    "imu": {"frame": "imu_link"},
    "source": {**{k: v for k, v in cfg["source"].items() if not isinstance(v, (list, dict))}, "trainer": "h12_train",
               "history_length": cfg["history_length"], "tool_frame_offset_m": offset},
  })
  (out / "export.yaml").write_text(yaml.safe_dump(export, sort_keys=False))
  print(f"[export_for_evals] lmg_deploy export: {out}")


if __name__ == "__main__":
  main()
