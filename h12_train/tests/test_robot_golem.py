"""The H1-2 entity runs GOLEM's gains inside golem_safety's limits, and the actors read the torso IMU."""

from __future__ import annotations

import os
import re
from pathlib import Path

import mujoco
import pytest
import yaml
from mjlab.entity import Entity
from mjlab.tasks.registry import load_env_cfg

import h12_train.tasks as tasks
from h12_train.assets import H12_XML
from h12_train.robot.h12_constants import (
  ACTION_SCALE,
  ESTOP_LIMITS,
  GOLEM_TARGET_LIMITS,
  H12_ACTION_SCALE,
  H12_ARTICULATION,
  get_h12_robot_cfg,
)

# A GOLEM checkout: $GOLEM_DIR, default ~/GOLEM.
GOLEM = Path(os.environ.get("GOLEM_DIR", "~/GOLEM")).expanduser() / "core_ws" / "src"
ALMI = GOLEM / "golem_lowerbody_rl/config/h12/policies/almi.yaml"
UPPER_IK = GOLEM / "golem_upper_ik/config/h12/safety_split.yaml"
JOINT_TABLE = GOLEM / "golem_safety/robots/h12.yaml"
RELAX_SPLIT = GOLEM / "golem_safety/config/h12/relax_safety_split.yaml"
requires_golem = pytest.mark.skipif(
  not JOINT_TABLE.exists(),
  reason=f"GOLEM checkout not found: no {JOINT_TABLE} (set GOLEM_DIR)",
)

UPPER_JOINTS = [
  "torso_joint",
  *[
    f"{side}_{j}_joint"
    for side in ("left", "right")
    for j in (
      "shoulder_pitch",
      "shoulder_roll",
      "shoulder_yaw",
      "elbow",
      "wrist_roll",
      "wrist_pitch",
      "wrist_yaw",
    )
  ],
]


def _gain_table() -> dict[str, tuple[float, float, float]]:
  """Return joint -> (kp, kd, effort) of the entity's actuators."""
  names = [
    j.name
    for j in Entity(get_h12_robot_cfg()).spec.joints
    if j.type != mujoco.mjtJoint.mjJNT_FREE
  ]
  out = {}
  for name in names:
    acts = [
      a
      for a in H12_ARTICULATION.actuators
      if any(re.fullmatch(p, name) for p in a.target_names_expr)
    ]
    assert len(acts) == 1, name
    out[name] = (acts[0].stiffness, acts[0].damping, acts[0].effort_limit)
  return out


@requires_golem
def test_leg_gains_are_golems_leg_policys():
  """Each leg joint's kp and kd are the default leg policy's (almi.yaml)."""
  spec = yaml.safe_load(ALMI.read_text())
  legs = spec["observed_joints"][:12]
  table = _gain_table()
  for name, kp, kd in zip(
    legs, spec["action"]["kp"], spec["action"]["kd"], strict=True
  ):
    assert table[name][:2] == (pytest.approx(kp), pytest.approx(kd)), name


@requires_golem
def test_torso_and_arm_gains_are_golem_upper_iks():
  """The torso's and each arm joint's kp and kd are golem_upper_ik's safety_split gains."""
  gains = yaml.safe_load(UPPER_IK.read_text())["gains"]
  table = _gain_table()
  for name, kp, kd in zip(UPPER_JOINTS, gains["kp"], gains["kd"], strict=True):
    assert table[name][:2] == (pytest.approx(kp), pytest.approx(kd)), name


@requires_golem
def test_limits_are_golem_safetys():
  """Efforts, joint ranges and target limits match golem_safety's table and relax_safety_split."""
  joints = yaml.safe_load(JOINT_TABLE.read_text())["joints"]
  clip = yaml.safe_load(RELAX_SPLIT.read_text())["limits"]["clip"]
  table = _gain_table()
  model = Entity(get_h12_robot_cfg()).spec.compile()
  for j in joints:
    name, (lo, hi) = j["name"], j["position"]
    assert table[name][2] == pytest.approx(j["effort"]), name
    assert tuple(model.joint(name).range) == (pytest.approx(lo), pytest.approx(hi)), (
      name
    )
    off = clip["position_offset"]
    assert GOLEM_TARGET_LIMITS[name] == (
      pytest.approx(lo + off),
      pytest.approx(hi - off),
    ), name
  for kp, kd, _ in table.values():
    assert kp <= clip["kp_max"] and kd <= clip["kd_max"]


def test_action_scale_is_mjlabs_rule_capped_at_the_games():
  """Each joint's action scale is min(0.25, 0.25 * effort / kp) rad per unit action."""
  table = _gain_table()
  assert set(H12_ACTION_SCALE) == set(table)
  for name, (kp, _, effort) in table.items():
    assert H12_ACTION_SCALE[name] == pytest.approx(
      min(ACTION_SCALE, ACTION_SCALE * effort / kp)
    ), name
  assert H12_ACTION_SCALE["left_knee_joint"] == 0.25
  assert H12_ACTION_SCALE["left_elbow_joint"] == pytest.approx(0.03)


def _per_slot(section: dict, key: str, n: int) -> list[float]:
  """Return a golem_safety limits value per slot: a list as is, a scalar broadcast."""
  value = section.get(key)
  return list(value) if isinstance(value, list) else [value] * n


@requires_golem
def test_estop_limits_are_golem_safetys():
  """ESTOP_LIMITS equal golem_safety's relax_safety_split estop limits, derived from its
  joint table as config.cpp's derive_limits does."""
  joints = yaml.safe_load(JOINT_TABLE.read_text())["joints"]
  estop = yaml.safe_load(RELAX_SPLIT.read_text())["limits"]["estop"]
  n = len(joints)
  offset = _per_slot(estop, "position_offset", n)
  vel = _per_slot(estop, "velocity_ratio", n)
  tau = _per_slot(estop, "torque_ratio", n)
  assert [j["name"] for j in joints] == list(ESTOP_LIMITS)
  for i, j in enumerate(joints):
    lim = ESTOP_LIMITS[j["name"]]
    assert lim.q_low == pytest.approx(j["position"][0] + offset[i]), j["name"]
    assert lim.q_high == pytest.approx(j["position"][1] - offset[i]), j["name"]
    assert lim.dq == pytest.approx(j["velocity"] * vel[i]), j["name"]
    assert lim.tau == pytest.approx(j["effort"] * tau[i]), j["name"]


@pytest.mark.parametrize("task_id", [tasks.TRACKING_TASK_ID, tasks.GENCOORD_TASK_ID])
def test_tasks_clip_targets_to_golem_safetys_range(task_id):
  """Both H1-2 tasks' action terms clip each joint's target to its MJCF range shrunk by
  1 mm (relax_safety_split's clip) and scale it by the per-joint table."""
  action = load_env_cfg(task_id).actions["joint_pos"]
  model = mujoco.MjModel.from_xml_path(str(H12_XML))
  expected = {
    model.joint(j).name: (model.jnt_range[j][0] + 0.001, model.jnt_range[j][1] - 0.001)
    for j in range(model.njnt)
    if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  }
  assert set(action.clip) == set(expected) and len(expected) == 27
  for name, (lo, hi) in expected.items():
    assert action.clip[name] == (pytest.approx(lo), pytest.approx(hi)), name
  assert action.scale == H12_ACTION_SCALE


def test_gencoord_actor_reads_the_torso_imu():
  """SuperMimic's H1-2 actor group reads the torso IMU's up vector and gyro."""
  terms = load_env_cfg(tasks.GENCOORD_TASK_ID).observations["actor"].terms
  assert terms["projected_gravity"].params["sensor_name"] == "robot/imu_torso_upvector"
  assert terms["base_ang_vel"].params["sensor_name"] == "robot/imu_torso_ang_vel"


def test_magpie_grippers_are_rigid_wrist_masses():
  """Each wrist carries a jointless 0.5056 kg gripper and the Magpie tool-frame site."""
  model = Entity(get_h12_robot_cfg()).spec.compile()
  assert model.nu == 27 and model.njnt == 28  # 27 hinges and the free joint
  for side in ("left", "right"):
    body = model.body(f"{side}_gripper")
    assert model.body(body.parentid[0]).name == f"{side}_wrist_yaw_link"
    assert body.mass[0] == pytest.approx(0.5056)
    assert body.jntnum[0] == 0
    site = model.site(f"{side}_grasp_frame")
    assert tuple(site.pos) == pytest.approx((0.231991, 0.0, 0.000625))
  # The handless H1-2 weighs 66.984 kg (CL_Assets h1_2_handless.xml).
  assert model.body_subtreemass[1] == pytest.approx(66.984 + 2 * 0.5056, abs=1e-3)


# CL_Assets, the source of the H1-2 models: $CL_ASSETS_DIR, default the repository's submodule.
CL_ASSETS = Path(
  os.environ.get(
    "CL_ASSETS_DIR", Path(__file__).resolve().parents[2] / "third_party" / "CL_Assets"
  )
)
CL_MAGPIE = CL_ASSETS / "mujoco_assets" / "h1_2_magpie.xml"
CL_URDF = CL_ASSETS / "ros_assets" / "h1_2_handless.urdf"
requires_cl_assets = pytest.mark.skipif(
  not CL_MAGPIE.exists(),
  reason=f"CL_Assets not found: no {CL_MAGPIE} (git submodule update, or CL_ASSETS_DIR)",
)


@requires_cl_assets
def test_torso_imu_site_is_the_urdfs_imu_link():
  """The actors' IMU site sits on torso_link at the CL_Assets URDF's imu_link origin, unrotated."""
  import xml.etree.ElementTree as ET

  joint = next(
    j for j in ET.parse(CL_URDF).getroot().iter("joint") if j.get("name") == "imu_joint"
  )
  assert joint.find("parent").get("link") == "torso_link"
  origin = joint.find("origin")
  model = Entity(get_h12_robot_cfg()).spec.compile()
  site = model.site("imu_in_torso")
  assert model.body(site.bodyid[0]).name == "torso_link"
  assert tuple(site.pos) == pytest.approx([float(v) for v in origin.get("xyz").split()])
  assert [float(v) for v in origin.get("rpy").split()] == [0.0, 0.0, 0.0]
  assert tuple(site.quat) == pytest.approx((1.0, 0.0, 0.0, 0.0))


def _subtree_inertia(model, data, wrist: int, bodies: list[int]):
  """Return the mass, CoM and inertia tensor about the CoM of ``bodies``, in the ``wrist`` body's frame."""
  import numpy as np

  rot, origin = data.xmat[wrist].reshape(3, 3), data.xpos[wrist]
  mass = sum(model.body_mass[b] for b in bodies)
  com = (
    sum(model.body_mass[b] * rot.T @ (data.xipos[b] - origin) for b in bodies) / mass
  )
  inertia = np.zeros((3, 3))
  for b in bodies:
    r = rot.T @ data.ximat[b].reshape(3, 3)
    c = rot.T @ (data.xipos[b] - origin) - com
    inertia += r @ np.diag(model.body_inertia[b]) @ r.T + model.body_mass[b] * (
      c @ c * np.eye(3) - np.outer(c, c)
    )
  return mass, com, inertia


@requires_cl_assets
def test_rigid_grippers_carry_the_cl_assets_gripper_subtrees_inertia():
  """Each rigid gripper's mass, CoM and inertia in the wrist frame equal CL_Assets h1_2_magpie.xml's
  gripper subtree at its zero joint angles."""
  import numpy as np

  src = mujoco.MjModel.from_xml_path(str(CL_MAGPIE))
  src_data = mujoco.MjData(src)
  mujoco.mj_kinematics(src, src_data)
  ours = mujoco.MjModel.from_xml_path(str(H12_XML))
  ours_data = mujoco.MjData(ours)
  mujoco.mj_kinematics(ours, ours_data)
  for side in ("left", "right"):
    wrist = src.body(f"{side}_wrist_yaw_link").id

    def under_wrist(b, wrist=wrist):
      """Return whether body ``b`` hangs below the wrist (and is not it)."""
      while b not in (0, wrist):
        b = src.body_parentid[b]
      return b == wrist

    sub = [b for b in range(src.nbody) if b != wrist and under_wrist(b)]
    m_src, c_src, i_src = _subtree_inertia(src, src_data, wrist, sub)
    m, c, i = _subtree_inertia(
      ours,
      ours_data,
      ours.body(f"{side}_wrist_yaw_link").id,
      [ours.body(f"{side}_gripper").id],
    )
    assert m == pytest.approx(m_src, abs=1e-4), side
    np.testing.assert_allclose(c, c_src, atol=1e-6)
    np.testing.assert_allclose(i, i_src, atol=1e-7)


def test_foot_contacts_are_the_soles_capsules_with_their_friction():
  """The 8 sole capsules collide with condim 3, friction 0.6 and priority 1; every other collision geom condim 1."""
  model = Entity(get_h12_robot_cfg()).spec.compile()
  feet = [
    g
    for g in range(model.ngeom)
    if re.fullmatch(r"(left|right)_foot[1-4]_collision", model.geom(g).name)
  ]
  assert len(feet) == 8
  for g in feet:
    assert model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE
    assert model.geom_condim[g] == 3 and model.geom_priority[g] == 1
    assert model.geom_friction[g][0] == pytest.approx(0.6)
    assert model.geom_contype[g] == 1 and model.geom_conaffinity[g] == 1
  others = [
    g
    for g in range(model.ngeom)
    if model.geom(g).name.endswith("_collision") and g not in feet
  ]
  assert others and all(model.geom_condim[g] == 1 for g in others)
