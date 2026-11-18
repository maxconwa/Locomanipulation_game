"""golem_safety's H1-2 joint table and the limits it derives under relax_safety_split.

The numbers are GOLEM's `core_ws/src/golem_safety/robots/h12.yaml` (position range rad,
velocity rad/s) and `config/h12/relax_safety_split.yaml` (the safety config h12_train's
gains pair with): every position target is clipped to the table range shrunk by
`limits.clip.position_offset` (1 mm), and a measured |dq| above the table velocity times
`limits.estop.velocity_ratio` latches the estop (safety_core.cpp). tests/test_golem_h12.py
compares this table with GOLEM's files when GOLEM is checked out beside this repository.
"""

import numpy as np

# name: (position low rad, position high rad, velocity rad/s), robots/h12.yaml.
JOINTS = {
    "left_hip_yaw_joint": (-0.43, 0.43, 23.0),
    "left_hip_pitch_joint": (-3.14, 2.5, 23.0),
    "left_hip_roll_joint": (-0.43, 3.14, 23.0),
    "left_knee_joint": (-0.12, 2.19, 14.0),
    "left_ankle_pitch_joint": (-0.897334, 0.523598, 9.0),
    "left_ankle_roll_joint": (-0.261799, 0.261799, 9.0),
    "right_hip_yaw_joint": (-0.43, 0.43, 23.0),
    "right_hip_pitch_joint": (-3.14, 2.5, 23.0),
    "right_hip_roll_joint": (-3.14, 0.43, 23.0),
    "right_knee_joint": (-0.12, 2.19, 14.0),
    "right_ankle_pitch_joint": (-0.897334, 0.523598, 9.0),
    "right_ankle_roll_joint": (-0.261799, 0.261799, 9.0),
    "torso_joint": (-2.35, 2.35, 23.0),
    "left_shoulder_pitch_joint": (-3.14, 1.57, 9.0),
    "left_shoulder_roll_joint": (-0.38, 3.4, 9.0),
    "left_shoulder_yaw_joint": (-2.66, 3.01, 20.0),
    "left_elbow_joint": (-0.95, 3.18, 20.0),
    "left_wrist_roll_joint": (-3.01, 2.75, 31.4),
    "left_wrist_pitch_joint": (-0.4625, 0.4625, 31.4),
    "left_wrist_yaw_joint": (-1.27, 1.27, 31.4),
    "right_shoulder_pitch_joint": (-3.14, 1.57, 9.0),
    "right_shoulder_roll_joint": (-3.4, 0.38, 9.0),
    "right_shoulder_yaw_joint": (-3.01, 2.66, 20.0),
    "right_elbow_joint": (-0.95, 3.18, 20.0),
    "right_wrist_roll_joint": (-2.75, 3.01, 31.4),
    "right_wrist_pitch_joint": (-0.4625, 0.4625, 31.4),
    "right_wrist_yaw_joint": (-1.27, 1.27, 31.4),
}
# relax_safety_split limits.estop.velocity_ratio: 3.0 on the ankles, 1.0 elsewhere.
ESTOP_VELOCITY_RATIO = {name: (3.0 if "_ankle_" in name else 1.0) for name in JOINTS}
CLIP_POSITION_OFFSET = 0.001  # rad, relax_safety_split limits.clip.position_offset


def target_range(names):
    """Return (low (N,), high (N,)) rad: golem_safety's clip range of each joint's position target."""
    lo = np.array([JOINTS[n][0] for n in names]) + CLIP_POSITION_OFFSET
    hi = np.array([JOINTS[n][1] for n in names]) - CLIP_POSITION_OFFSET
    return lo, hi


def estop_velocity(names):
    """Return |dq| (N,) rad/s above which golem_safety latches its estop, per joint."""
    return np.array([JOINTS[n][2] * ESTOP_VELOCITY_RATIO[n] for n in names])
