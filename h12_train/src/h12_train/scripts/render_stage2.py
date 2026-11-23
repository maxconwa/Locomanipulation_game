"""Render a stage-2 run's checkpoints on the CPU in real MuJoCo, with the commands drawn.

Usage (from the h12_train project)::

  uv run python -m h12_train.scripts.render_stage2 ../data/runs/<stage-2 run> \\
    [--checkpoints <file> ...] [--delay-steps 2]

The scene, the rendering and the observation are ``render_stage1``'s (the training scene
on CPU MuJoCo through OSMesa; nominal gains and masses). The robot starts from the first
frame of ``--start-motion`` and runs ``COMMANDS`` one after another, ``--seconds`` each:
a velocity command for the legs and both tool frames' poses for the arms. The poses are
clip frames of ``--ee-motions`` with both tool frames at least ``--ee-front-x`` in front
of the pelvis, so each is a pose the robot's arms have been in: held (the frame nearest
``HOLD_TARGET``), or stepping every ``MOVE_PERIOD`` s through three such frames, low,
middle and high. A robot that falls is put back at the start frame and goes on with the
next command.

Drawn per frame: the commanded pelvis-frame velocity as a blue arrow above the head
and the measured one as a green arrow (1 m of arrow per 1 m/s); each tool frame's
commanded pose as a coordinate frame (x red, y green, z blue; thick) and the measured
one as a thinner, translucent frame, their origins joined by a yellow line; text lines
with the command's name, the commanded and measured ``vx vy`` (m/s) and yaw rate
(deg/s) and both tool frames' position and orientation errors. ``<out>/metrics.csv``
gets one row per checkpoint and command, over the command's second half: the mean
velocity error (m/s), the commanded and the mean measured yaw rate and the mean
yaw-rate error (deg/s), the tool frames' position (m) and orientation (deg) errors,
the median swing clearance (cm: the highest the foot's lowest point gets in a swing)
and the mean foot speed while touching the floor (cm/s), and when the robot fell. Three
commands turn in place (0.5 rad/s each way, 1 rad/s).
``--delay-steps`` holds every target back that many physics steps (5 ms each).
"""

from __future__ import annotations

import os
import sys

_SYSTEM_LIBSTDCXX = "/lib/x86_64-linux-gnu/libstdc++.so.6"
if os.environ.get(
  "MUJOCO_GL", "osmesa"
) == "osmesa" and _SYSTEM_LIBSTDCXX not in os.environ.get("LD_PRELOAD", ""):
  env = dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa")
  env["LD_PRELOAD"] = ":".join(
    p for p in (_SYSTEM_LIBSTDCXX, env.get("LD_PRELOAD")) if p
  )
  os.execve(
    sys.executable,
    [sys.executable, "-m", "h12_train.scripts.render_stage2", *sys.argv[1:]],
    env,
  )

# Triton before OSMesa (see render_stage1.py).
import triton  # noqa: E402, F401

# isort: split
import csv  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
from collections import deque  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import mjlab  # noqa: E402, F401

# isort: split
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402
from mjlab.tasks.tracking.mdp.commands import MotionLoader  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from supermimic.utils.helpers import rot6d_to_matrix  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from h12_train.marl import goals  # noqa: E402
from h12_train.marl.actors import (  # noqa: E402
  CommandActor,
  build_imitation_actor,
  build_latent_prior,
)
from h12_train.marl.config import (  # noqa: E402
  ACTION_DIMS,
  AGENTS,
  GRASP_OFFSET,
  WRISTS,
  CommandSamplingCfg,
)
from h12_train.scripts.render_stage1 import (  # noqa: E402
  DEFAULT_MOTIONS,
  MOTIONS,
  CpuSim,
  checkpoint_label,
  checkpoint_list,
)

# name, [vx m/s, vy m/s, wz rad/s] in the pelvis frame, tool frames held or circling.
COMMANDS: tuple[tuple[str, tuple[float, float, float], str], ...] = (
  ("stand", (0.0, 0.0, 0.0), "hold"),
  ("forward 0.5", (0.5, 0.0, 0.0), "hold"),
  ("forward 1.0", (1.0, 0.0, 0.0), "hold"),
  ("turn in place left 0.5", (0.0, 0.0, 0.5), "hold"),
  ("turn in place right 0.5", (0.0, 0.0, -0.5), "hold"),
  ("turn in place left 1.0", (0.0, 0.0, 1.0), "hold"),
  ("sidestep left 0.3", (0.0, 0.3, 0.0), "hold"),
  ("backward 0.3", (-0.3, 0.0, 0.0), "hold"),
  ("slow forward 0.2", (0.2, 0.0, 0.0), "hold"),
  ("slow backward 0.2", (-0.2, 0.0, 0.0), "hold"),
  ("slow sidestep right 0.2", (0.0, -0.2, 0.0), "hold"),
  ("slow turn right 0.3", (0.0, 0.0, -0.3), "hold"),
  ("stand again", (0.0, 0.0, 0.0), "hold"),
  ("stand, hands moving", (0.0, 0.0, 0.0), "move"),
  ("forward 0.5, hands moving", (0.5, 0.0, 0.0), "move"),
)
HOLD_TARGET = (
  0.35,
  0.25,
  0.10,
)  # m, pelvis frame, the left tool frame; the right mirrored
MOVE_PERIOD = 1.3  # s per pose of a "move" command
BLUE, GREEN = (0.2, 0.4, 1.0, 1.0), (0.2, 0.9, 0.3, 1.0)
AXES = ((1.0, 0.1, 0.1), (0.1, 0.9, 0.1), (0.2, 0.3, 1.0))  # x, y, z
YELLOW = (1.0, 0.9, 0.2, 1.0)


@dataclass
class Args:
  run_dir: tyro.conf.Positional[Path]
  checkpoints: tuple[str, ...] = ()
  """Checkpoint files; default every ``it_*.pt`` in ``checkpoints/``, then ``checkpoint.pt``."""
  start_motion: str = DEFAULT_MOTIONS[0]
  """The clip whose first frame the robot starts from."""
  ee_motions: tuple[str, ...] = field(default_factory=lambda: DEFAULT_MOTIONS)
  """Clips whose frames the arms' commands are taken from, besides ``--ee-pool``."""
  ee_pool: int = 150
  """Also take frames from this many clips of data/motions/h12_amass (a fixed draw)."""
  ee_front_x: float = 0.25
  """m: only frames with both tool frames this far in front of the pelvis are used."""
  out: Path | None = None
  """Output directory; default ``<run_dir>/renders``."""
  seconds: float = 4.0
  """Seconds per command."""
  delay_steps: int = 0
  """Physics steps every target is held back."""
  width: int = 640
  height: int = 480
  skip_existing: bool = True


def load_actors(run_dir: Path, checkpoint: Path, goal_dims: dict[str, int]):
  """Return both stage-2 actors from a checkpoint, on the CPU, in eval mode, and the history length."""
  meta = json.loads((run_dir / "run.json").read_text())
  runner = meta["runner"]
  state = torch.load(checkpoint, map_location="cpu", weights_only=False)
  state = state.get("actors", state)
  decoder_history = runner.get("decoder_history_length") or runner["history_length"]
  actors = {}
  for a in AGENTS:
    imitation = build_imitation_actor(
      87,
      ACTION_DIMS[a],
      goal_dims[a],
      runner["latent_dim"],
      tuple(runner["actor_hidden_dims"]),
      decoder_history,
    )
    prior = None
    if runner.get("command_prior"):
      prior = build_latent_prior(
        87,
        decoder_history,
        tuple(runner["command_prior_hidden_dims"]),
        runner["latent_dim"],
      )
    actor = CommandActor(
      imitation,
      goals.COMMAND_DIMS[a],
      tuple(runner["command_hidden_dims"]),
      meta["sampling"]["prior_weight"],
      runner.get("command_proprio", False),
      prior,
      history_length=runner["history_length"],
    )
    actor.load_state_dict(state[a])
    actors[a] = actor.eval()
  return actors, runner["history_length"]


class Feet:
  """Foot clearance and slip on the CPU sim: the feet's collision geoms, their floor contacts, the ankles."""

  def __init__(self, sim: CpuSim):
    m = sim.model
    name = lambda t, i: mujoco.mj_id2name(m, t, i) or ""  # noqa: E731
    self.sim = sim
    self.geoms = {
      s: [
        g
        for g in range(m.ngeom)
        if re.search(rf"{s}_foot[1-4]_collision$", name(mujoco.mjtObj.mjOBJ_GEOM, g))
      ]
      for s in ("left", "right")
    }
    self.ankle = {
      s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"robot/{s}_ankle_roll_link")
      for s in self.geoms
    }
    self.robot_bodies = set(sim.body_ids)

  def read(self) -> dict[str, tuple[float, bool, np.ndarray]]:
    """Return per foot: its lowest point's height (m), whether it touches the floor, the ankle's xy (m)."""
    m, d = self.sim.model, self.sim.data
    out = {}
    for s, geoms in self.geoms.items():
      touching = False
      for c in d.contact[: d.ncon]:
        g1, g2 = int(c.geom[0]), int(c.geom[1])
        if (g1 in geoms) != (g2 in geoms):
          other = g2 if g1 in geoms else g1
          touching |= int(m.geom_bodyid[other]) not in self.robot_bodies
      height = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in geoms)
      out[s] = (height, touching, d.xpos[self.ankle[s]][:2].copy())
    return out

  @staticmethod
  def summary(samples: list[dict], dt: float) -> tuple[float, float]:
    """Return the median swing clearance (cm) and the mean foot speed in contact (cm/s) of ``samples``.

    A swing is a run of at least three control steps without floor contact; its
    clearance is the highest the foot's lowest point gets. NaN without swings or contact.
    """
    peaks, slips = [], []
    for s in ("left", "right"):
      h = np.array([x[s][0] for x in samples])
      con = np.array([x[s][1] for x in samples])
      xy = np.array([x[s][2] for x in samples])
      i = 0
      while i < len(h):
        if con[i]:
          i += 1
          continue
        j = i
        while j < len(h) and not con[j]:
          j += 1
        if j - i >= 3:
          peaks.append(h[i:j].max())
        i = j
      if len(h) > 1:
        v = np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt
        slips.extend(v[con[1:] & con[:-1]])
    return (
      float(np.median(peaks)) * 100 if peaks else float("nan"),
      float(np.mean(slips)) * 100 if slips else float("nan"),
    )


def pelvis_frame(sim: CpuSim) -> tuple[np.ndarray, np.ndarray]:
  """Return the pelvis's world position (3,) and rotation (3, 3)."""
  return sim.data.xpos[sim.pelvis].copy(), sim.data.xmat[sim.pelvis].reshape(3, 3)


def measured(sim: CpuSim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Return the pelvis-frame ``[vx, vy, wz]`` and both tool frames' pelvis-frame positions (2, 3) and rotations (2, 3, 3)."""
  pos, rot = pelvis_frame(sim)
  v = rot.T @ sim.data.qvel[sim.vroot : sim.vroot + 3]
  wz = sim.data.qvel[sim.vroot + 5]  # the free joint's angular velocity is body-frame
  tools, rots = [], []
  for w in WRISTS:
    b = sim.tracked[w]
    wrist = sim.data.xmat[b].reshape(3, 3)
    tools.append(rot.T @ (sim.data.xpos[b] + wrist @ np.array(GRASP_OFFSET) - pos))
    rots.append(rot.T @ wrist)
  return np.array([v[0], v[1], wz]), np.array(tools), np.array(rots)


def _add(scene: mujoco.MjvScene, kind, size, pos, rgba) -> mujoco.MjvGeom | None:
  """Append one decorative geom to ``scene`` and return it (None when the scene is full)."""
  if scene.ngeom >= scene.maxgeom:
    return None
  geom = scene.geoms[scene.ngeom]
  mujoco.mjv_initGeom(
    geom,
    kind,
    np.asarray(size, float),
    np.asarray(pos, float),
    np.eye(3).flatten(),
    np.asarray(rgba, np.float32),
  )
  scene.ngeom += 1
  return geom


def draw_frame(scene, origin, rot, length: float, width: float, alpha: float) -> None:
  """Add a coordinate frame to ``scene``: x red, y green, z blue axes of ``rot``'s columns from ``origin``."""
  for i, rgb in enumerate(AXES):
    geom = _add(
      scene, mujoco.mjtGeom.mjGEOM_CYLINDER, (width,) * 3, origin, (*rgb, alpha)
    )
    if geom is not None:
      mujoco.mjv_connector(
        geom, mujoco.mjtGeom.mjGEOM_CYLINDER, width, origin, origin + length * rot[:, i]
      )


def draw_commands(sim, scene, vel_cmd, ee_cmd, vel, tools, tool_rots) -> None:
  """Add the velocity arrows and the commanded and measured tool frames to ``scene``.

  ``ee_cmd`` is ``(positions (2, 3), rotations (2, 3, 3))`` in the pelvis frame. The
  commanded frames are long, thick and opaque; the measured ones short, thin and
  translucent; a yellow line joins each pair's origins.
  """
  pos, rot = pelvis_frame(sim)
  for v, rgba, lift in ((vel_cmd, BLUE, 0.92), (vel, GREEN, 0.86)):
    start = pos + np.array([0.0, 0.0, lift])
    end = start + rot @ np.array([v[0], v[1], 0.0])
    if np.linalg.norm(end - start) > 0.02:
      geom = _add(scene, mujoco.mjtGeom.mjGEOM_ARROW, (0.03, 0.03, 0.03), start, rgba)
      if geom is not None:
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, start, end)
  for target, target_rot, tool, tool_rot in zip(*ee_cmd, tools, tool_rots, strict=True):
    wt, wa = pos + rot @ target, pos + rot @ tool
    draw_frame(scene, wt, rot @ target_rot, 0.14, 0.008, 1.0)
    draw_frame(scene, wa, rot @ tool_rot, 0.09, 0.005, 0.55)
    geom = _add(scene, mujoco.mjtGeom.mjGEOM_LINE, (1, 1, 1), wt, YELLOW)
    if geom is not None:
      mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2.0, wt, wa)


def annotate(frame: np.ndarray, lines: list[str]) -> np.ndarray:
  """Return ``frame`` with ``lines`` written in its top-left corner."""
  image = Image.fromarray(frame)
  draw = ImageDraw.Draw(image)
  for i, line in enumerate(lines):
    draw.text((8, 6 + 14 * i), line, fill=(255, 255, 255))
  return np.asarray(image)


def front_poses(ee: torch.Tensor, front_x: float) -> tuple[torch.Tensor, torch.Tensor]:
  """Return the held pose (2, 9) and the three "move" poses (3, 2, 9) among the frames ``ee`` (T, 2, 9).

  Only frames with both tool frames ``front_x`` m in front of the pelvis are candidates.
  """
  front = ee[(ee[..., 0] >= front_x).all(-1)]
  if front.shape[0] < 3:
    raise SystemExit(f"fewer than 3 frames have both tool frames {front_x} m in front")
  x, y, z = HOLD_TARGET
  target = torch.tensor([[x, y, z], [x, -y, z]])
  hold = front[(front[..., :3] - target).norm(dim=-1).sum(-1).argmin()]
  order = front[:, :, 2].mean(-1).argsort()
  picks = order[[int(q * (len(order) - 1)) for q in (0.1, 0.5, 0.9)]]
  return hold, front[picks]


def run_schedule(sim, actors, history_length, start, poses, args, renderer, camera):
  """Run every command in turn; return the frames and one metrics row per command."""
  option = mujoco.MjvOption()
  per = int(args.seconds / sim.control_dt)
  frames, rows = [], []
  sim.set_state(sim.data, start, 0, velocities=True)
  last_action, history = np.zeros(sim.model.nu), None
  pending = deque()  # targets waiting out the delay, one per physics step
  feet = Feet(sim)
  for name, vel_cmd, mode in COMMANDS:
    vel_cmd = np.array(vel_cmd)
    errs, yaw_rates, steps, fell_at = [], [], [], None
    for i in range(per):
      t = i * sim.control_dt
      hold, moving = poses
      ee = moving[int(t / MOVE_PERIOD) % len(moving)] if mode == "move" else hold
      obs = sim.proprio(last_action)
      history = (
        np.repeat(obs[None], history_length, 0)
        if history is None
        else np.concatenate([history[1:], obs[None]])
      )
      hist = torch.as_tensor(history, dtype=torch.float32)[None]
      cmds = {
        "legs": torch.as_tensor(vel_cmd, dtype=torch.float32)[None],
        "arms": ee.flatten()[None],
      }
      with torch.no_grad():
        action = torch.cat(
          [
            actors[a](
              TensorDict({"history": hist, "goal_command": cmds[a]}, batch_size=[1])
            )
            for a in AGENTS
          ],
          dim=-1,
        )[0]
      last_action = action.numpy().astype(np.float64)
      target = np.clip(sim.default + sim.scale * last_action, sim.low, sim.high)
      for _ in range(sim.decimation):
        pending.append(target)
        if len(pending) > args.delay_steps:
          sim.data.ctrl[sim.ctrl_of] = pending.popleft()
        mujoco.mj_step(sim.model, sim.data)
      vel, tools, tool_rots = measured(sim)
      ee_pos = ee[:, :3].numpy()
      ee_rot = rot6d_to_matrix(ee[:, 3:]).numpy()
      ee_err = np.linalg.norm(tools - ee_pos, axis=-1)
      # deg between the commanded and the measured tool-frame orientation
      trace = np.einsum("nij,nij->n", ee_rot, tool_rots)
      ori_err = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
      if i >= per // 2:
        errs.append(
          (
            np.linalg.norm(vel[:2] - vel_cmd[:2]),
            abs(vel[2] - vel_cmd[2]),
            *ee_err,
            *ori_err,
          )
        )
        yaw_rates.append(vel[2])
        steps.append(feet.read())
      fell = sim.fell()
      if i % 2 == 1 or fell:  # 25 fps
        camera.lookat[:] = sim.data.xpos[sim.pelvis]
        renderer.update_scene(sim.data, camera, option)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        draw_commands(
          sim, renderer.scene, vel_cmd, (ee_pos, ee_rot), vel, tools, tool_rots
        )
        frames.append(
          annotate(
            renderer.render(),
            [
              f"{name}" + ("   FELL" if fell else ""),
              "cmd   vx %+.2f  vy %+.2f m/s  yaw %+.0f deg/s   (blue arrow)"
              % (vel_cmd[0], vel_cmd[1], np.degrees(vel_cmd[2])),
              "robot vx %+.2f  vy %+.2f m/s  yaw %+.0f deg/s   (green arrow)"
              % (vel[0], vel[1], np.degrees(vel[2])),
              "hand error  L %.2f m %.0f deg   R %.2f m %.0f deg"
              % (ee_err[0], ori_err[0], ee_err[1], ori_err[1]),
              "hand frames: thick = command, thin = robot (x red, y green, z blue)",
            ],
          )
        )
      if fell:
        fell_at = round((i + 1) * sim.control_dt, 2)
        sim.set_state(sim.data, start, 0, velocities=True)
        last_action, history = np.zeros(sim.model.nu), None
        pending.clear()
        break
    e = np.mean(errs, 0) if errs else [float("nan")] * 6
    yaw = float(np.degrees(np.mean(yaw_rates))) if yaw_rates else float("nan")
    clearance, slip = Feet.summary(steps, sim.control_dt)
    rows.append(
      {
        "command": name,
        "vel_err_mps": round(float(e[0]), 3),
        "yaw_rate_cmd_degps": round(float(np.degrees(vel_cmd[2])), 1),
        "yaw_rate_mean_degps": round(yaw, 1),
        "yaw_rate_err_degps": round(float(np.degrees(e[1])), 1),
        "ee_pos_err_left_m": round(float(e[2]), 3),
        "ee_pos_err_right_m": round(float(e[3]), 3),
        "ee_ori_err_left_deg": round(float(e[4]), 1),
        "ee_ori_err_right_deg": round(float(e[5]), 1),
        "swing_clearance_cm": round(clearance, 1),
        "foot_slip_cmps": round(slip, 1),
        "fell_at_s": "" if fell_at is None else fell_at,
      }
    )
  return frames, rows


def main() -> None:
  args = tyro.cli(Args)
  import imageio.v2 as imageio

  torch.set_num_threads(max(1, os.cpu_count() // 2))
  out = args.out or args.run_dir / "renders"
  out.mkdir(parents=True, exist_ok=True)
  sim = CpuSim()

  def load(name: str) -> MotionLoader:
    path = Path(name) if os.sep in name else MOTIONS / name
    return MotionLoader(str(path), sim.fk, device="cpu")

  start = load(args.start_motion)
  tables = goals.ClipTables(start, CommandSamplingCfg())
  t0, aux0 = torch.tensor([0]), torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
  goal_dims = {
    "legs": goals.legs_goal(start, t0, aux0).shape[-1],
    "arms": goals.arms_goal(tables, t0).shape[-1],
  }
  pool = sorted(p.name for p in MOTIONS.glob("*.npz"))
  pool = random.Random(0).sample(pool, min(args.ee_pool, len(pool)))
  ee = torch.cat([goals.ClipTables(load(m)).ee for m in (*args.ee_motions, *pool)])
  poses = front_poses(ee, args.ee_front_x)
  renderer = mujoco.Renderer(sim.model, args.height, args.width)
  camera = mujoco.MjvCamera()
  camera.distance, camera.azimuth, camera.elevation = 3.2, 135.0, -15.0
  metrics_path = out / "metrics.csv"
  new_file = not metrics_path.exists()
  fields = [
    "checkpoint",
    "command",
    "vel_err_mps",
    "yaw_rate_cmd_degps",
    "yaw_rate_mean_degps",
    "yaw_rate_err_degps",
    "ee_pos_err_left_m",
    "ee_pos_err_right_m",
    "ee_ori_err_left_deg",
    "ee_ori_err_right_deg",
    "swing_clearance_cm",
    "foot_slip_cmps",
    "fell_at_s",
  ]
  with open(metrics_path, "a", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=fields)
    if new_file:
      writer.writeheader()
    for ckpt in checkpoint_list(args):
      label = checkpoint_label(ckpt)
      video = out / f"{label}.mp4"
      if args.skip_existing and video.exists():
        print(f"[render_stage2] {label}: exists, skipped")
        continue
      actors, history_length = load_actors(args.run_dir, ckpt, goal_dims)
      frames, rows = run_schedule(
        sim, actors, history_length, start, poses, args, renderer, camera
      )
      for row in rows:
        writer.writerow({"checkpoint": label, **row})
        print(f"[render_stage2] {label} {row}")
      fh.flush()
      imageio.mimsave(
        video, frames, fps=round(0.5 / sim.control_dt), macro_block_size=8
      )
      print(f"[render_stage2] {video}")
  renderer.close()
  sys.stdout.flush()
  os._exit(0)  # skip OSMesa's context teardown, which raises in this PyOpenGL


if __name__ == "__main__":
  main()
