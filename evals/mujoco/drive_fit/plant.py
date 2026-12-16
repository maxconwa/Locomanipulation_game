"""The measured MuJoCo plant for the hip-roll drive fits: GolemSysID's joint-dynamics table on h1_2_magpie.xml.

The rule is CL_Assets c47975e's (robots/h1_2/apply_joint_dynamics.py, mujoco_joint_dynamics.yaml):
- armature as the table gives it (0.01, the ankles 0.02);
- damping max(0, B) * I and frictionloss A * I where the table's friction is measured (else its value, 0.2), with I the
  joint's diagonal of the plant's mass matrix at the default pose, armature included;
- the overrides: shoulder pitch damping 0.3 both sides, hip yaw friction 0.3 both sides;
- the hip rolls: armature 0.01, damping 0 and friction 0.2. c47975e itself keeps their damping at 10 until this refit lands.

An MJCF that already carries the table (CL_Assets c47975e or later) needs only the hip-roll line: hip_roll_only=True.
"""

from __future__ import annotations

import mujoco
import numpy as np
import yaml

SHOULDER_PITCH_DAMPING = 0.3
HIP_YAW_FRICTION = 0.30
HIP_ROLL = {"armature": 0.01, "damping": 0.0, "frictionloss": 0.2}


def apply_table(m: mujoco.MjModel, path: str | None, hip_roll_only: bool = False) -> list[tuple]:
    """Write the table's joint dynamics into m (in place); returns (joint, armature, damping, friction, I) per joint."""
    rows = []
    if not hip_roll_only:
        t = yaml.safe_load(open(path))["joints"]
        for n, v in t.items():
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            if j >= 0:
                m.dof_armature[m.jnt_dofadr[j]] = v["armature"]["value"]
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, M, d.qM)
        for n, v in t.items():
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            if j < 0:
                continue
            a = m.jnt_dofadr[j]
            inertia, cf = M[a, a], v["coast_fit"]
            damping = max(cf["B"], 0.0) * inertia
            friction = cf["A"] * inertia if v["frictionloss"]["source"].startswith("measured") else v["frictionloss"]["value"]
            if "shoulder_pitch" in n:
                damping = SHOULDER_PITCH_DAMPING
            if "hip_yaw" in n:
                friction = HIP_YAW_FRICTION
            m.dof_damping[a], m.dof_frictionloss[a] = damping, friction
            rows.append((n, float(m.dof_armature[a]), float(damping), float(friction), float(inertia)))
    for side in ("left", "right"):
        a = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_hip_roll_joint")]
        m.dof_armature[a], m.dof_damping[a], m.dof_frictionloss[a] = (HIP_ROLL["armature"], HIP_ROLL["damping"],
                                                                      HIP_ROLL["frictionloss"])
    return rows
