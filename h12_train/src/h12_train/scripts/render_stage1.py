"""Render stage-1 checkpoints tracking clips in plain CPU MuJoCo, offscreen on the CPU.

Usage (from the h12_train project)::

  uv run python -m h12_train.scripts.render_stage1 <stage-1 run dir> [--checkpoints ...] [--motions ...]

Nothing here touches the GPU: the actors run on the CPU, the physics is MuJoCo's C
engine (not mujoco_warp, which trains them), and the frames come from OSMesa
(``MUJOCO_GL=osmesa``, libosmesa6). OSMesa's LLVM needs a newer libstdc++ than a
conda Python ships, so the script re-executes itself with the system one preloaded.

The model is the training scene compiled on the CPU (``Scene(imitation_env_cfg().scene)``
with the env's ``sim.mujoco`` options): the same MJCF, actuators (position actuators with
GOLEM's kp/kd), armature, collisions, timestep and decimation. No domain randomisation
(nominal COM, friction, zero encoder bias) and no observation noise. Each clip starts
from its first frame's pose and velocity, as training episodes start from clip states;
the actors get the training observation (``deploy_reference.DeployPolicy.frame``: torso
IMU gravity and gyro, ``q - default``, ``dq``, last action) and their stage-1 goals
(``goals.legs_goal``/``arms_goal``); the target rule is the action term's
(``default + scale * action``, clipped to golem_safety's target limits).

Because the physics differs from training's, a policy that falls here but not in training
points at a sim-to-sim gap as much as at the policy; ``metrics.csv`` gives the numbers.

Per checkpoint, ``<out>/<checkpoint>.mp4`` plays the clips one after another (25 fps, the robot
solid, the reference a translucent ghost; no shadows or reflections, which make
llvmpipe four times slower), and ``<out>/metrics.csv`` gets one row per
checkpoint and clip: mean tracked-body position error (m, world, the robot's minus the
reference's), mean pelvis position error, mean joint error (rad), and when the robot fell
(pelvis under 0.6 m or tilted past 1 rad, as stage 1's terminations; the clip then
stops early).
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
    [sys.executable, "-m", "h12_train.scripts.render_stage1", *sys.argv[1:]],
    env,
  )

# Triton (pulled in by torch.compile users below) bundles its own LLVM; loaded after
# OSMesa's (which PyOpenGL loads RTLD_GLOBAL) it segfaults, so load it first.
import triton  # noqa: E402, F401

# isort: split
import csv  # noqa: E402
import json  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

# mjlab before supermimic (see eval_commands.py).
import mjlab  # noqa: E402, F401

# isort: split
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402
from mjlab.scene import Scene  # noqa: E402
from mjlab.tasks.tracking.mdp.commands import MotionLoader  # noqa: E402
from mjlab.utils.forward_kinematics import ForwardKinematics  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from h12_train.marl import goals  # noqa: E402
from h12_train.marl.actors import build_imitation_actor  # noqa: E402
from h12_train.marl.config import ACTION_DIMS, AGENTS, CommandSamplingCfg  # noqa: E402
from h12_train.marl.env_cfgs import imitation_env_cfg  # noqa: E402
from h12_train.marl.runs import REPO_ROOT  # noqa: E402
from h12_train.robot.h12_constants import GOLEM_TARGET_LIMITS, H12_ACTION_SCALE  # noqa: E402
from h12_train.scripts.deploy_reference import projected_gravity  # noqa: E402
from h12_train.tasks import TRACKED_BODIES  # noqa: E402

MOTIONS = REPO_ROOT / "data" / "motions" / "h12_amass"
DEFAULT_MOTIONS = (
  "KIT__317__walking_medium10_stageii.npz",  # walk, 0.63 m/s
  "KIT__348__turn_left05_stageii.npz",  # walk and turn left
  "CMU__142__142_14_stageii.npz",  # fast, 1.5 m/s, turning
  "BMLrub__rub011__0030_scamper_stageii.npz",  # tier 2: arms, base slow
)
FALL_HEIGHT, FALL_TILT = 0.6, 1.0  # stage 1's sim terminations' thresholds (README)
GHOST_RGBA = (0.3, 0.6, 1.0, 0.3)


@dataclass
class Args:
  run_dir: tyro.conf.Positional[Path]
  checkpoints: tuple[str, ...] = ()
  """Checkpoint files; default every ``it_*.pt`` in the run's ``kept/`` and ``checkpoints/``, then ``checkpoint.pt``."""
  motions: tuple[str, ...] = field(default_factory=lambda: DEFAULT_MOTIONS)
  """Motion files (a bare name is looked up in data/motions/h12_amass)."""
  out: Path | None = None
  """Output directory; default ``<run_dir>/renders``."""
  seconds: float = 10.0
  """At most this much of each clip."""
  width: int = 640
  height: int = 480
  skip_existing: bool = True
  """Skip checkpoints whose video exists."""


class CpuSim:
  """The training scene on CPU MuJoCo, with the indices the script reads."""

  def __init__(self):
    cfg = imitation_env_cfg()
    cfg.scene.num_envs = 1
    self.model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.apply(self.model)
    self.decimation = cfg.decimation
    self.control_dt = self.model.opt.timestep * cfg.decimation
    m = self.model
    name = lambda t, i: mujoco.mj_id2name(m, t, i)  # noqa: E731
    self.data = mujoco.MjData(m)
    self.ref = mujoco.MjData(m)
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    assert len(free) == 1, "expected one floating base"
    self.qroot, self.vroot = m.jnt_qposadr[free[0]], m.jnt_dofadr[free[0]]
    # The robot's hinge joints in tree order: the entity's joint order, which the motions,
    # the observations and the policies' actions use (legs 0-11, torso and arms 12-26).
    # The actuators are in another order (mjlab groups them by actuator cfg); the action
    # term maps by name, so ``self.ctrl_of`` maps each joint to its actuator.
    jids = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    self.joint_names = [name(mujoco.mjtObj.mjOBJ_JOINT, j).split("/")[-1] for j in jids]
    self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
    self.vadr = np.array([m.jnt_dofadr[j] for j in jids])
    act_of_joint = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
    self.ctrl_of = np.array([act_of_joint[j] for j in jids])
    assert m.nu == len(jids) == 27
    robot_bodies = [
      b
      for b in range(m.nbody)
      if (name(mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("robot/")
    ]
    body_names = [
      name(mujoco.mjtObj.mjOBJ_BODY, b).split("/")[-1] for b in robot_bodies
    ]
    self.body_ids = robot_bodies
    self.tracked = np.array([robot_bodies[body_names.index(n)] for n in TRACKED_BODIES])
    self.pelvis = robot_bodies[body_names.index("pelvis")]
    self.imu = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robot/imu_in_torso")
    assert self.imu >= 0, "no imu_in_torso site"
    self.fk = ForwardKinematics(
      m,
      torch.tensor(robot_bodies),
      torch.tensor(self.qadr),
      torch.tensor([body_names.index(n) for n in TRACKED_BODIES]),
      device="cpu",
    )
    default = cfg.scene.entities["robot"].init_state.joint_pos
    self.default = np.array([_match(default, n) for n in self.joint_names])
    self.scale = np.array([H12_ACTION_SCALE[n] for n in self.joint_names])
    self.low = np.array([GOLEM_TARGET_LIMITS[n][0] for n in self.joint_names])
    self.high = np.array([GOLEM_TARGET_LIMITS[n][1] for n in self.joint_names])

  def set_state(
    self, d: mujoco.MjData, motion: MotionLoader, t: int, velocities: bool
  ) -> None:
    """Put ``d`` in the clip's frame ``t`` (the root's world twist turned into MuJoCo's free-joint velocity)."""
    quat = motion.root_quat_w[t].numpy()
    d.qpos[self.qroot : self.qroot + 3] = motion.root_pos_w[t].numpy()
    d.qpos[self.qroot + 3 : self.qroot + 7] = quat
    d.qpos[self.qadr] = motion.joint_pos[t].numpy()
    d.qvel[:] = 0.0
    if velocities:
      rot = np.zeros(9)
      mujoco.mju_quat2Mat(rot, quat)
      d.qvel[self.vroot : self.vroot + 3] = motion.root_lin_vel_w[t].numpy()
      d.qvel[self.vroot + 3 : self.vroot + 6] = (
        rot.reshape(3, 3).T @ motion.root_ang_vel_w[t].numpy()
      )
      d.qvel[self.vadr] = motion.joint_vel[t].numpy()
    mujoco.mj_forward(self.model, d)

  def proprio(self, last_action: np.ndarray) -> np.ndarray:
    """Return the actors' observation frame (87): torso IMU gravity and gyro, q - default, dq, last action."""
    d = self.data
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[self.imu])
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_SITE, self.imu, vel, 1)
    return np.concatenate(
      [
        projected_gravity(quat),
        vel[:3],
        d.qpos[self.qadr] - self.default,
        d.qvel[self.vadr],
        last_action,
      ]
    )

  def root_pose(self) -> torch.Tensor:
    """Return the pelvis's world ``[pos, quat wxyz]`` (1, 7), the stage-1 legs goal's ``aux_state``."""
    return torch.tensor(
      self.data.qpos[self.qroot : self.qroot + 7], dtype=torch.float32
    )[None]

  def fell(self) -> bool:
    """Return whether stage 1's sim terminations would end the episode (absolute height and tilt)."""
    up = self.data.xmat[self.pelvis].reshape(3, 3)[2, 2]
    return self.data.xpos[self.pelvis, 2] < FALL_HEIGHT or up < np.cos(FALL_TILT)


def _match(table: dict, joint: str) -> float:
  """Return the value of the first regex key of ``table`` matching ``joint`` (mjlab's init_state style)."""
  import re

  for pattern, value in table.items():
    if re.fullmatch(pattern, joint):
      return float(value)
  return 0.0


def load_actors(
  run_dir: Path, checkpoint: Path, obs_dim: int, goal_dims: dict[str, int]
) -> dict:
  """Return both stage-1 actors from a checkpoint (a ``training_state`` or ``actors.pt``), on the CPU, in eval mode."""
  runner = json.loads((run_dir / "run.json").read_text())["runner"]
  state = torch.load(checkpoint, map_location="cpu", weights_only=False)
  state = state.get("actors", state)
  actors = {}
  for a in AGENTS:
    actor = build_imitation_actor(
      obs_dim,
      ACTION_DIMS[a],
      goal_dims[a],
      runner["latent_dim"],
      tuple(runner["actor_hidden_dims"]),
      runner["history_length"],
    )
    actor.load_state_dict(state[a])
    actors[a] = actor.eval()
  return actors, runner["history_length"]


def add_ghost(sim: CpuSim, scene: mujoco.MjvScene, option: mujoco.MjvOption) -> None:
  """Append the reference pose's geoms to ``scene``, translucent."""
  start = scene.ngeom
  mujoco.mjv_addGeoms(
    sim.model,
    sim.ref,
    option,
    mujoco.MjvPerturb(),
    mujoco.mjtCatBit.mjCAT_DYNAMIC,
    scene,
  )
  for i in range(start, scene.ngeom):
    scene.geoms[i].rgba[:] = GHOST_RGBA


def run_clip(
  sim,
  actors,
  history_length,
  motion,
  tables,
  max_steps,
  renderer,
  camera,
  option,
  frames,
):
  """Roll the actors out on one clip; append frames; return the clip's metrics."""
  sim.set_state(sim.data, motion, 0, velocities=True)
  last_action = np.zeros(sim.model.nu)
  history = None
  steps = min(motion.time_step_total - 1, max_steps)
  body_err, pelvis_err, joint_err, fell_at = [], [], [], None
  for t in range(steps):
    frame = sim.proprio(last_action)
    history = (
      np.repeat(frame[None], history_length, 0)
      if history is None
      else np.concatenate([history[1:], frame[None]])
    )
    times = torch.tensor([t])
    agent_goals = {
      "legs": goals.legs_goal(motion, times, sim.root_pose()),
      "arms": goals.arms_goal(tables, times),
    }
    hist = torch.as_tensor(history, dtype=torch.float32)[None]
    with torch.no_grad():
      action = (
        torch.cat(
          [
            actors[a](
              TensorDict(
                {"history": hist, "goal_motion": agent_goals[a]}, batch_size=[1]
              )
            )
            for a in AGENTS
          ],
          dim=-1,
        )[0]
        .numpy()
        .astype(np.float64)
      )
    last_action = action
    sim.data.ctrl[sim.ctrl_of] = np.clip(
      sim.default + sim.scale * action, sim.low, sim.high
    )
    for _ in range(sim.decimation):
      mujoco.mj_step(sim.model, sim.data)
    sim.set_state(sim.ref, motion, t + 1, velocities=False)
    body_err.append(
      np.linalg.norm(
        sim.data.xpos[sim.tracked] - sim.ref.xpos[sim.tracked], axis=-1
      ).mean()
    )
    pelvis_err.append(
      np.linalg.norm(sim.data.xpos[sim.pelvis] - sim.ref.xpos[sim.pelvis])
    )
    joint_err.append(np.abs(sim.data.qpos[sim.qadr] - sim.ref.qpos[sim.qadr]).mean())
    fell = sim.fell()
    if t % 2 == 1 or fell:  # 25 fps
      camera.lookat[:] = sim.data.xpos[sim.pelvis]
      renderer.update_scene(sim.data, camera, option)
      add_ghost(sim, renderer.scene, option)
      # Shadows and floor reflections quadruple llvmpipe's frame time (230 vs 56 ms).
      renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
      renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
      frames.append(renderer.render())
    if fell:
      fell_at = (t + 1) * sim.control_dt
      break
  return {
    "steps": len(body_err),
    "clip_s": steps * sim.control_dt,
    "body_pos_err_m": float(np.mean(body_err)),
    "pelvis_pos_err_m": float(np.mean(pelvis_err)),
    "joint_err_rad": float(np.mean(joint_err)),
    "fell_at_s": "" if fell_at is None else round(fell_at, 2),
  }


def checkpoint_list(args: Args) -> list[Path]:
  """Return the checkpoints to render, oldest first."""
  if args.checkpoints:
    return [Path(c) for c in args.checkpoints]
  found = {}
  for sub in ("kept", "checkpoints"):
    for p in sorted((args.run_dir / sub).glob("it_*.pt")):
      found.setdefault(p.name, p)
  paths = [found[k] for k in sorted(found)]
  return paths + [args.run_dir / "checkpoint.pt"]


def checkpoint_label(path: Path) -> str:
  """Return ``it_<iteration>`` for a checkpoint path."""
  if path.name.startswith("it_"):
    return path.stem
  info = path.with_name("checkpoint.json")
  return (
    f"it_{json.loads(info.read_text())['iteration']:08d}"
    if info.exists()
    else path.stem
  )


def main() -> None:
  args = tyro.cli(Args)
  import imageio.v2 as imageio

  torch.set_num_threads(max(1, os.cpu_count() // 2))
  out = args.out or args.run_dir / "renders"
  out.mkdir(parents=True, exist_ok=True)
  sim = CpuSim()
  clips = []
  for m in args.motions:
    path = Path(m) if os.sep in m else MOTIONS / m
    motion = MotionLoader(str(path), sim.fk, device="cpu")
    assert list(motion.fk.joint_names) == sim.joint_names, (
      "FK joint order differs from the script's"
    )
    clips.append((path.stem, motion, goals.ClipTables(motion, CommandSamplingCfg())))
  _, motion0, tables0 = clips[0]
  t0, aux0 = torch.tensor([0]), torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
  goal_dims = {
    "legs": goals.legs_goal(motion0, t0, aux0).shape[-1],
    "arms": goals.arms_goal(tables0, t0).shape[-1],
  }
  renderer = mujoco.Renderer(sim.model, args.height, args.width)
  option = mujoco.MjvOption()
  camera = mujoco.MjvCamera()
  camera.distance, camera.azimuth, camera.elevation = 3.0, 135.0, -15.0
  metrics_path = out / "metrics.csv"
  new_file = not metrics_path.exists()
  fields = [
    "checkpoint",
    "clip",
    "steps",
    "clip_s",
    "body_pos_err_m",
    "pelvis_pos_err_m",
    "joint_err_rad",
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
        print(f"[render_stage1] {label}: exists, skipped")
        continue
      actors, history_length = load_actors(args.run_dir, ckpt, 87, goal_dims)
      frames = []
      for name, motion, tables in clips:
        row = run_clip(
          sim,
          actors,
          history_length,
          motion,
          tables,
          int(args.seconds / sim.control_dt),
          renderer,
          camera,
          option,
          frames,
        )
        writer.writerow({"checkpoint": label, "clip": name, **row})
        fh.flush()
        print(f"[render_stage1] {label} {name}: {row}")
      imageio.mimsave(
        video, frames, fps=round(0.5 / sim.control_dt), macro_block_size=8
      )
      print(f"[render_stage1] {video}")
  renderer.close()
  sys.stdout.flush()
  os._exit(0)  # skip OSMesa's context teardown, which raises in this PyOpenGL


if __name__ == "__main__":
  main()
