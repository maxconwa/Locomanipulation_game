"""Tests of the H1-2 entity, the registered tasks and the clip_to_motion script."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch
from conftest import requires_gpu, standing_clip
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import list_tasks, load_env_cfg

import h12_train.tasks as tasks
from h12_train.robot.h12_constants import (
  H12_ARTICULATION,
  KNEES_BENT_KEYFRAME,
  get_h12_robot_cfg,
)

# golem_safety's caps on every relayed command (config/h12/*_safety_*.yaml): kp, kd.
GOLEM_KP_MAX, GOLEM_KD_MAX = 500.0, 30.0


def test_tasks_are_registered():
  """Both H1-2 tasks are in mjlab's registry."""
  assert {tasks.TRACKING_TASK_ID, tasks.GENCOORD_TASK_ID} <= set(list_tasks())


def test_gains_pass_golem_safety_unclipped():
  """Every actuator's kp and kd is within golem_safety's caps."""
  for a in H12_ARTICULATION.actuators:
    assert a.stiffness <= GOLEM_KP_MAX and a.damping <= GOLEM_KD_MAX, (
      a.target_names_expr
    )


def test_entity_compiles_with_every_joint_actuated():
  """The entity compiles with 27 actuators, the IMU sensors and named foot geoms."""
  model = Entity(get_h12_robot_cfg()).spec.compile()
  assert model.nu == 27
  sensors = {model.sensor(i).name for i in range(model.nsensor)}
  assert {"imu_ang_vel", "imu_lin_vel"} <= sensors
  assert sum("_foot" in model.geom(g).name for g in range(model.ngeom)) == 8


def test_keyframe_puts_the_soles_on_the_floor():
  """The keyframe's root height leaves the lowest sole within 5 mm of the floor."""
  model = Entity(get_h12_robot_cfg()).spec.compile()
  data = mujoco.MjData(model)
  data.qpos[:3] = KNEES_BENT_KEYFRAME.pos
  pose = standing_clip(seconds=0.1)
  for name, q in zip(pose.joint_names, pose.joint_pos[0], strict=True):
    data.qpos[model.jnt_qposadr[model.joint(name).id]] = q
  mujoco.mj_kinematics(model, data)
  soles = [
    data.geom_xpos[g][2] - model.geom_size[g][0]
    for g in range(model.ngeom)
    if "_foot" in model.geom(g).name
  ]
  assert abs(min(soles)) < 0.005


def test_gencoord_matches_supermimic_g1_layout():
  """The H1-2 GenCoord cfg has the G1 GenCoord cfg's groups, events, rewards and terms."""
  h12 = load_env_cfg(tasks.GENCOORD_TASK_ID)
  g1 = load_env_cfg("SuperMimic-GenCoord-G1")
  assert h12.observations.keys() == g1.observations.keys()
  for group in g1.observations:
    assert h12.observations[group].terms.keys() == g1.observations[group].terms.keys()
  assert h12.events.keys() == g1.events.keys()
  assert h12.rewards.keys() == g1.rewards.keys()
  assert h12.terminations.keys() == g1.terminations.keys()
  assert h12.rewards["joint_limit"].weight == g1.rewards["joint_limit"].weight
  assert h12.commands["motion"].anchor_body_name == "pelvis"


def test_motion_rate_is_the_env_control_rate():
  """clip_to_motion writes motions at the tasks' control rate, the rate mjlab plays them at."""
  from h12_train.motion import MOTION_FPS

  for task_id in (tasks.TRACKING_TASK_ID, tasks.GENCOORD_TASK_ID):
    cfg = load_env_cfg(task_id)
    assert MOTION_FPS * cfg.decimation * cfg.sim.mujoco.timestep == pytest.approx(1.0)


@requires_gpu
@pytest.mark.parametrize("task_id", [tasks.TRACKING_TASK_ID, tasks.GENCOORD_TASK_ID])
def test_task_builds_and_steps(task_id, standing_motion):
  """Each task builds a 2-env sim on the standing motion and steps it with zero actions.

  It proves the task builds with 27 actions, gives finite observations and rewards
  (GenCoord: the 67-wide full state) and does not fall or terminate in the first 0.2 s
  from the keyframe. It does not prove the robot stands longer: the zero action holds the
  keyframe with PD gains alone, which is not a balance controller.
  """
  cfg = load_env_cfg(task_id)
  cfg.commands["motion"].motion_file = str(standing_motion)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  try:
    obs, _ = env.reset()
    assert env.action_manager.total_action_dim == 27
    for _ in range(10):
      obs, reward, terminated, truncated, _ = env.step(
        torch.zeros(2, 27, device="cuda:0")
      )
    assert torch.isfinite(reward).all()
    for group in obs.values():
      assert torch.isfinite(group).all()
    if task_id == tasks.GENCOORD_TASK_ID:
      assert obs["full_state"].shape[-1] == 13 + 2 * 27
    assert not terminated.any()
    robot = env.scene["robot"]
    assert np.all(robot.data.root_link_pos_w[:, 2].cpu().numpy() > 0.9)
  finally:
    env.close()


@pytest.mark.parametrize(
  "module",
  [
    "h12_train.scripts.train_imitation",
    "h12_train.scripts.train_commands",
    "h12_train.scripts.eval_commands",
    "h12_train.scripts.export",
    "h12_train.scripts.deploy_reference",
    "h12_train.scripts.clip_to_motion",
    "h12_train.robot.h12_constants",
    "h12_train.marl.runner",
  ],
)
def test_every_entry_module_imports_in_a_fresh_interpreter(module):
  """Each script and entry module imports first in a fresh process (no circular import through
  mjlab's entry point), and clip_to_motion does so without mjlab or torch."""
  import subprocess
  import sys

  code = f"import sys, {module}; print('mjlab' in sys.modules, 'torch' in sys.modules)"
  out = subprocess.run(
    [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
  )
  assert out.returncode == 0, out.stderr[-2000:]
  if module.endswith("clip_to_motion"):
    assert out.stdout.split() == ["False", "False"]
