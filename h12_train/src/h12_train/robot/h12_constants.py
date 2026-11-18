"""Unitree H1-2 (27 DoF, Magpie grippers as rigid wrist masses) as an mjlab entity, modelled on mjlab's G1.

Gains are the ones GOLEM runs on this robot: the legs' are GOLEM's leg policies'
(golem_lowerbody_rl ``config/h12/policies/almi.yaml``, the default policy), the torso's
and arms' are golem_upper_ik's (``config/h12/safety_split.yaml``, the controller config
paired with golem_safety's ``relax_safety_split``); its integral term is not modelled.
Every kp and kd is inside golem_safety's caps (kp 500, kd 30). Effort limits are
golem_safety's joint table (``robots/h12.yaml``, equal to the MJCF's
``actuatorfrcrange``), and ``GOLEM_TARGET_LIMITS`` is the range golem_safety clips every
position target to under ``relax_safety_split``: the table's position range shrunk by its
``limits.clip.position_offset`` (1 mm). Each joint's action scale is mjlab's rule
``0.25 * effort / kp`` rad per unit action, capped at 0.25 rad (the loco-manipulation
game's leg scale): 0.25 on the legs and torso, 0.03-0.05 on the arms.

``ESTOP_LIMITS`` are the limits past which golem_safety latches its estop under
``relax_safety_split`` (``limits.estop``, derived as its ``config.cpp`` ``derive_limits``
does): the joint table's position range shrunk by ``position_offset`` (0.1 mm; widened
0.1 rad on the wrist pitch and yaw), ``velocity`` times ``velocity_ratio`` (3 on the
ankles) and ``effort`` times ``torque_ratio`` (1.58334 ankle pitch, 1.2 elbows, 2 wrist
pitch and yaw). golem_safety latches on a measured ``q`` outside the range, ``|dq|`` or
``|tau_est|`` above the limit (``safety_core.cpp`` ``limit_violation``).

Each joint's armature is the reflected inertia of the Unitree motor whose peak torque
matches its effort limit, from the actuator models in Unitree's unitree_rl_lab
(``unitree_actuators.py``); Unitree publishes none for the H1-2. Unmeasured on the real
H1-2.

The task's pelvis IMU sensors (``imu_ang_vel``, ``imu_lin_vel``, ``imu_upvector``, site
``imu_in_pelvis``) are the critics'; the actors observe the torso IMU (site
``imu_in_torso``: gyro ``imu_torso_ang_vel``, up vector ``imu_torso_upvector``), where the
real H1-2's ``rt/lowstate`` IMU is.
"""

import re
from dataclasses import dataclass

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from h12_train.assets import H12_XML

##
# MJCF and assets.
##

assert H12_XML.exists()


def get_spec() -> mujoco.MjSpec:
  """Return a fresh MjSpec of the H1-2."""
  return mujoco.MjSpec.from_file(str(H12_XML))


##
# Actuator config.
##

# Reflected inertias, kg m^2, of Unitree's motor models (unitree_rl_lab).
ARMATURE_M107_15 = 0.063259741  # peak 150-183 N m: hips and torso (200 N m)
ARMATURE_M107_24 = 0.160478022  # peak 240-293 N m: knees (300 N m)
ARMATURE_N7520_14P3 = 0.01017752  # peak 71-83 N m: shoulder pitch and roll (40 N m)
ARMATURE_N5020_16 = (
  0.003609725  # peak 25-32 N m: shoulder yaw, elbow, wrists (18-19 N m)
)


def _actuator(
  names: tuple[str, ...], kp: float, kd: float, effort: float, armature: float
) -> BuiltinPositionActuatorCfg:
  """Return a position actuator group: kp N m/rad, kd N m s/rad, effort N m."""
  return BuiltinPositionActuatorCfg(
    target_names_expr=names,
    stiffness=kp,
    damping=kd,
    effort_limit=effort,
    armature=armature,
  )


# Legs: golem_lowerbody_rl almi.yaml action.kp / action.kd.
H12_ACTUATOR_HIP = _actuator(
  (".*_hip_yaw_joint", ".*_hip_pitch_joint", ".*_hip_roll_joint"),
  200.0,
  2.5,
  200.0,
  ARMATURE_M107_15,
)
H12_ACTUATOR_KNEE = _actuator((".*_knee_joint",), 300.0, 4.0, 300.0, ARMATURE_M107_24)
# The ankles are a parallel linkage of two motors per foot, modelled as serial pitch and
# roll joints (as the MJCF does); as mjlab does for the G1's ankles, each joint's armature
# is two N5020-class motors' at a nominal 1:1 linkage ratio.
H12_ACTUATOR_ANKLE_PITCH = _actuator(
  (".*_ankle_pitch_joint",), 40.0, 2.0, 60.0, 2 * ARMATURE_N5020_16
)
H12_ACTUATOR_ANKLE_ROLL = _actuator(
  (".*_ankle_roll_joint",), 40.0, 2.0, 40.0, 2 * ARMATURE_N5020_16
)
# Torso and arms: golem_upper_ik safety_split.yaml gains.kp / gains.kd.
H12_ACTUATOR_TORSO = _actuator(("torso_joint",), 160.0, 10.0, 200.0, ARMATURE_M107_15)
H12_ACTUATOR_SHOULDER_PITCH = _actuator(
  (".*_shoulder_pitch_joint",), 240.0, 12.0, 40.0, ARMATURE_N7520_14P3
)
H12_ACTUATOR_SHOULDER_ROLL = _actuator(
  (".*_shoulder_roll_joint",), 200.0, 12.0, 40.0, ARMATURE_N7520_14P3
)
H12_ACTUATOR_SHOULDER_YAW = _actuator(
  (".*_shoulder_yaw_joint",), 150.0, 12.0, 18.0, ARMATURE_N5020_16
)
H12_ACTUATOR_ELBOW = _actuator(
  (".*_elbow_joint",), 150.0, 12.0, 18.0, ARMATURE_N5020_16
)
H12_ACTUATOR_WRIST = _actuator(
  (".*_wrist_.*_joint",), 120.0, 12.0, 19.0, ARMATURE_N5020_16
)

# rad: golem_safety relax_safety_split limits.clip.position_offset.
GOLEM_CLIP_POSITION_OFFSET = 0.001
# rad per unit action: the largest action scale, the loco-manipulation game's leg scale
# (lmg_deploy h12.yaml).
ACTION_SCALE = 0.25

# rad/s: golem_safety robots/h12.yaml's joint velocity limits, by joint name pattern.
GOLEM_VELOCITY_LIMITS: dict[str, float] = {
  ".*_hip_.*_joint": 23.0,
  ".*_knee_joint": 14.0,
  ".*_ankle_.*_joint": 9.0,
  "torso_joint": 23.0,
  ".*_shoulder_(pitch|roll)_joint": 9.0,
  ".*_shoulder_yaw_joint": 20.0,
  ".*_elbow_joint": 20.0,
  ".*_wrist_.*_joint": 31.4,
}
# relax_safety_split limits.estop, by joint name pattern (the first match applies).
ESTOP_POSITION_OFFSET: dict[str, float] = {
  ".*_wrist_(pitch|yaw)_joint": -0.10,
  ".*": 0.0001,
}  # rad
ESTOP_VELOCITY_RATIO: dict[str, float] = {".*_ankle_.*_joint": 3.0, ".*": 1.0}
ESTOP_TORQUE_RATIO: dict[str, float] = {
  ".*_ankle_pitch_joint": 1.58334,
  ".*_elbow_joint": 1.2,
  ".*_wrist_(pitch|yaw)_joint": 2.0,
  ".*": 1.0,
}

##
# Keyframe config.
##

# Knees bent with the feet flat (hip + knee + ankle pitch = 0); the height puts the
# soles on the floor (tests/test_tasks.py test_keyframe_puts_the_soles_on_the_floor).
KNEES_BENT_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.993),
  joint_pos={
    ".*_hip_pitch_joint": -0.3,
    ".*_knee_joint": 0.6,
    ".*_ankle_pitch_joint": -0.3,
    ".*_shoulder_pitch_joint": 0.3,
    "left_shoulder_roll_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    ".*_elbow_joint": 0.3,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

FOOT_GEOMS = r"^(left|right)_foot[1-4]_collision$"

# Every collision geom, self collisions included: feet condim 3 and friction 0.6,
# the rest condim 1, as the G1's.
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={FOOT_GEOMS: 3, ".*_collision": 1},
  priority={FOOT_GEOMS: 1, ".*": 0},
  friction={FOOT_GEOMS: (0.6,)},
)

FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(FOOT_GEOMS,),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)

##
# Final config.
##

H12_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    H12_ACTUATOR_HIP,
    H12_ACTUATOR_KNEE,
    H12_ACTUATOR_ANKLE_PITCH,
    H12_ACTUATOR_ANKLE_ROLL,
    H12_ACTUATOR_TORSO,
    H12_ACTUATOR_SHOULDER_PITCH,
    H12_ACTUATOR_SHOULDER_ROLL,
    H12_ACTUATOR_SHOULDER_YAW,
    H12_ACTUATOR_ELBOW,
    H12_ACTUATOR_WRIST,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_h12_robot_cfg() -> EntityCfg:
  """Return a fresh H1-2 entity config (a new instance, so callers may mutate it)."""
  return EntityCfg(
    init_state=KNEES_BENT_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=H12_ARTICULATION,
  )


def _first_match(table: dict[str, float], name: str) -> float:
  """Return the value of the first pattern in ``table`` that fully matches ``name``."""
  return next(v for p, v in table.items() if re.fullmatch(p, name))


def joint_names() -> tuple[str, ...]:
  """Return the hinge joint names in entity (MJCF) order."""
  return tuple(
    j.name for j in get_spec().joints if j.type != mujoco.mjtJoint.mjJNT_FREE
  )


@dataclass(frozen=True)
class JointActuator:
  """One joint's actuator: kp N m/rad, kd N m s/rad, effort N m."""

  kp: float
  kd: float
  effort: float


def actuator(name: str) -> JointActuator:
  """Return the actuator gains and effort limit of joint ``name``."""
  acts = [
    a
    for a in H12_ARTICULATION.actuators
    if any(re.fullmatch(p, name) for p in a.target_names_expr)
  ]
  assert len(acts) == 1, name
  return JointActuator(
    float(acts[0].stiffness), float(acts[0].damping), float(acts[0].effort_limit)
  )


# Joint name -> rad per unit action: min(0.25, 0.25 * effort / kp).
H12_ACTION_SCALE: dict[str, float] = {
  n: min(ACTION_SCALE, ACTION_SCALE * actuator(n).effort / actuator(n).kp)
  for n in joint_names()
}


@dataclass(frozen=True)
class EstopLimit:
  """golem_safety's estop limits of one joint: position range rad, |dq| rad/s, |tau| N m."""

  q_low: float
  q_high: float
  dq: float
  tau: float


def _estop_limits() -> dict[str, EstopLimit]:
  """Return golem_safety's relax_safety_split estop limits per joint, entity order."""
  out = {}
  for joint in get_spec().joints:
    if joint.type == mujoco.mjtJoint.mjJNT_FREE:
      continue
    name, (lo, hi) = joint.name, joint.range
    offset = _first_match(ESTOP_POSITION_OFFSET, name)
    out[name] = EstopLimit(
      q_low=float(lo) + offset,
      q_high=float(hi) - offset,
      dq=_first_match(GOLEM_VELOCITY_LIMITS, name)
      * _first_match(ESTOP_VELOCITY_RATIO, name),
      tau=actuator(name).effort * _first_match(ESTOP_TORQUE_RATIO, name),
    )
  return out


# Joint name -> golem_safety's estop limits (tests/test_robot_golem.py checks them
# against GOLEM's robots/h12.yaml and relax_safety_split.yaml when GOLEM is present).
ESTOP_LIMITS: dict[str, EstopLimit] = _estop_limits()


def _target_limits() -> dict[str, tuple[float, float]]:
  """Return golem_safety's clip range of each joint's position target, rad."""
  limits = {}
  for joint in get_spec().joints:
    if joint.type == mujoco.mjtJoint.mjJNT_FREE:
      continue
    lo, hi = joint.range
    limits[joint.name] = (
      float(lo) + GOLEM_CLIP_POSITION_OFFSET,
      float(hi) - GOLEM_CLIP_POSITION_OFFSET,
    )
  return limits


# Joint name -> (low, high) rad. The MJCF's joint ranges equal golem_safety's joint table
# (tests/test_tasks.py checks it against GOLEM's robots/h12.yaml when GOLEM is present).
GOLEM_TARGET_LIMITS: dict[str, tuple[float, float]] = _target_limits()
