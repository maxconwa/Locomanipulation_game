"""Turn kinematic clips into mjlab tracking motions.

An mjlab motion ``.npz`` holds ``fps`` (1,; always ``MOTION_FPS``, see below), ``joint_names`` (N,), ``joint_pos`` and
``joint_vel`` (T, N), ``root_pos_w`` (T, 3), ``root_quat_w`` (T, 4, wxyz),
``root_lin_vel_w`` and ``root_ang_vel_w`` (T, 3, world frame), the joints in the robot
entity's order. mjlab's ``MotionLoader`` computes the tracked bodies from these with
forward kinematics when training starts, so no body poses are stored. ``MotionLoader``
ignores ``fps`` and plays one motion frame per env step, so motions are written at the
env's control rate, ``MOTION_FPS`` (50 Hz = 1 / (decimation * timestep) of the H1-2
tasks; tests/test_tasks.py checks it), and the training scripts refuse a motion file
whose ``fps`` differs.

``conversion_report`` checks a clip against the H1-2 for conversion: the pelvis upright
(a clip whose pelvis is mostly tilted past 60 deg, while reading its quaternions as
xyzw would make it upright, was most likely written xyzw), joint positions inside the
MJCF's ranges (golem_safety's joint table, tests/test_robot_golem.py) and the soles
above the floor.
"""

from __future__ import annotations

import math
from functools import cache

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from h12_train.assets import H12_XML
from h12_train.clips import Clip, joint_permutation

MOTION_FPS = 50.0  # Hz, the H1-2 tasks' control rate
UPRIGHT_TILT = math.radians(
  60.0
)  # rad, median pelvis tilt past which a clip is not upright
SOLE_PENETRATION = 0.02  # m, sole depth below the floor that counts as penetrating


@cache
def robot_joint_names(robot: str) -> tuple[str, ...]:
  """Return the robot entity's hinge joint names in entity (MJCF) order."""
  if robot == "h12":
    # Read from the MJCF directly, so converting clips does not import mjlab.
    spec = mujoco.MjSpec.from_file(str(H12_XML))
  elif robot == "g1":
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

    spec = get_spec()
  else:
    raise ValueError(f"unknown robot {robot!r}; expected 'h12' or 'g1'")
  return tuple(j.name for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE)


def resample(
  clip: Clip, fps: float = MOTION_FPS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Return root_pos, root_quat (wxyz) and joint_pos at ``fps`` over the clip's span.

  Positions and joints are linearly interpolated, the orientation slerped; the last
  output frame is the clip's last when the span is a whole number of output steps.
  """
  t_in = np.arange(clip.num_frames) / clip.fps
  # The tolerance keeps float rounding from dropping an end point on the output grid.
  n_out = math.floor(clip.duration * fps + 1e-6) + 1
  t_out = np.minimum(np.arange(n_out) / fps, t_in[-1])
  root_pos = np.stack(
    [np.interp(t_out, t_in, clip.root_pos[:, k]) for k in range(3)], axis=1
  )
  joint_pos = np.stack(
    [
      np.interp(t_out, t_in, clip.joint_pos[:, k])
      for k in range(clip.joint_pos.shape[1])
    ],
    axis=1,
  )
  rot = Rotation.from_quat(clip.root_quat, scalar_first=True)
  root_quat = Slerp(t_in, rot)(t_out).as_quat(scalar_first=True)
  # Keep the sign continuous, as the clip's is.
  flips = np.cumprod(
    np.where(np.sum(root_quat[1:] * root_quat[:-1], axis=1) < 0, -1.0, 1.0)
  )
  root_quat[1:] *= flips[:, None]
  return root_pos, root_quat, joint_pos


def world_ang_vel(root_quat: np.ndarray, dt: float) -> np.ndarray:
  """Return the world-frame angular velocity (T, 3) of wxyz orientations sampled every dt.

  Central differences inside, the neighbouring value repeated at both ends, as mjlab's
  csv_to_npz computes it.
  """
  rot = Rotation.from_quat(root_quat, scalar_first=True)
  if len(rot) < 3:
    omega = (rot[1:] * rot[:-1].inv()).as_rotvec() / dt
    return np.repeat(omega, len(rot), axis=0)
  omega = (rot[2:] * rot[:-2].inv()).as_rotvec() / (2.0 * dt)
  return np.concatenate([omega[:1], omega, omega[-1:]], axis=0)


def clip_to_motion(clip: Clip, robot_joints) -> dict[str, np.ndarray]:
  """Return the mjlab motion arrays of a clip at ``MOTION_FPS``, joints mapped by name to ``robot_joints``.

  Raises ``ClipError`` when the clip has a joint the robot lacks or lacks one it has.
  """
  perm = joint_permutation(clip.joint_names, robot_joints)
  root_pos, root_quat, joint_pos = resample(clip, MOTION_FPS)
  joint_pos = joint_pos[:, perm]
  dt = 1.0 / MOTION_FPS
  return {
    "fps": np.array([MOTION_FPS]),
    "joint_names": np.array(list(robot_joints)),
    "joint_pos": joint_pos.astype(np.float32),
    "joint_vel": np.gradient(joint_pos, dt, axis=0).astype(np.float32),
    "root_pos_w": root_pos.astype(np.float32),
    "root_quat_w": root_quat.astype(np.float32),
    "root_lin_vel_w": np.gradient(root_pos, dt, axis=0).astype(np.float32),
    "root_ang_vel_w": world_ang_vel(root_quat, dt).astype(np.float32),
  }


def pelvis_tilt(root_quat: np.ndarray) -> np.ndarray:
  """Return the angle (rad) between the pelvis z axis and the world z axis, per wxyz quaternion."""
  w, x, y, _ = np.moveaxis(root_quat, -1, 0)
  # The world z component of the body z axis is 1 - 2 (x^2 + y^2).
  return np.arccos(np.clip(1.0 - 2.0 * (x**2 + y**2), -1.0, 1.0))


def convention_problem(root_quat: np.ndarray) -> str | None:
  """Return why a clip's wxyz root quaternions look wrong for an upright humanoid, or None.

  A median pelvis tilt past ``UPRIGHT_TILT`` is reported; when reading the same numbers
  as xyzw makes the pelvis upright, the report says the clip was likely written xyzw. A
  clip read with the wrong layout whose heading stays near +x is still upright and is
  not caught.
  """
  tilt = float(np.median(pelvis_tilt(root_quat)))
  if tilt <= UPRIGHT_TILT:
    return None
  as_xyzw = float(np.median(pelvis_tilt(root_quat[:, [3, 0, 1, 2]])))
  hint = (
    " (upright if read as xyzw: the clip was likely written xyzw)"
    if as_xyzw <= UPRIGHT_TILT
    else ""
  )
  return f"median pelvis tilt {math.degrees(tilt):.0f} deg{hint}"


def conversion_report(motion: dict[str, np.ndarray]) -> dict[str, float | int | str]:
  """Return the H1-2 conversion checks of a motion (``clip_to_motion``'s arrays).

  ``joint_limit_frames``: frames with a joint outside the MJCF's range;
  ``joint_limit_excess_rad``: the largest excess; ``sole_penetration_frames``: frames
  whose lowest sole is more than ``SOLE_PENETRATION`` below the floor (z = 0);
  ``min_sole_m``: the lowest sole height; ``convention``: ``convention_problem``'s text,
  absent when upright.
  """
  model = _h12_model()
  names = [str(n) for n in motion["joint_names"]]
  qadr = [model.jnt_qposadr[model.joint(n).id] for n in names]
  lo = np.array([model.jnt_range[model.joint(n).id][0] for n in names])
  hi = np.array([model.jnt_range[model.joint(n).id][1] for n in names])
  q = motion["joint_pos"].astype(np.float64)
  excess = np.maximum(lo - q, 0.0) + np.maximum(q - hi, 0.0)
  data = mujoco.MjData(model)
  soles = [g for g in range(model.ngeom) if "_foot" in (model.geom(g).name or "")]
  lowest = np.empty(len(q))
  for t in range(len(q)):
    data.qpos[:3] = motion["root_pos_w"][t]
    data.qpos[3:7] = motion["root_quat_w"][t]
    data.qpos[qadr] = q[t]
    mujoco.mj_kinematics(model, data)
    # The sole capsules' lowest points; a capsule's size[0] is its radius.
    lowest[t] = min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in soles)
  report: dict[str, float | int | str] = {
    "joint_limit_frames": int(np.sum(excess.max(axis=1) > 0.0)),
    "joint_limit_excess_rad": float(excess.max()),
    "sole_penetration_frames": int(np.sum(lowest < -SOLE_PENETRATION)),
    "min_sole_m": float(lowest.min()),
  }
  problem = convention_problem(motion["root_quat_w"])
  if problem is not None:
    report["convention"] = problem
  return report


def report_problems(report: dict[str, float | int | str]) -> list[str]:
  """Return the readable problems of a ``conversion_report`` (empty when it is clean)."""
  out = []
  if report["joint_limit_frames"]:
    out.append(
      f"{report['joint_limit_frames']} frames past joint limits (max {report['joint_limit_excess_rad']:.3f} rad)"
    )
  if report["sole_penetration_frames"]:
    out.append(
      f"{report['sole_penetration_frames']} frames with a sole below the floor (min {report['min_sole_m']:.3f} m)"
    )
  if "convention" in report:
    out.append(str(report["convention"]))
  return out


@cache
def _h12_model() -> mujoco.MjModel:
  """Return the compiled H1-2 MJCF (no floor), shared by the checks of one process."""
  return mujoco.MjModel.from_xml_path(str(H12_XML))
