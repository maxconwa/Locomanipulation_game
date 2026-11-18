"""Fabricate GMR-format H1-2 pkls (stand-ins for retargeted AMASS) procedurally, with no mocap data.

GMR's batch retarget (`scripts/smplx_to_robot_dataset.py`) writes, per motion, a
pickle of `fps` (about 30), `root_pos` (T, 3) m, `root_rot` (T, 4) xyzw,
`dof_pos` (T, 27) rad in the model's joint order, `local_body_pos` (T, nbody, 3)
from FK at an identity root, and `link_body_list`; it grounds the clip by putting
the lowest body origin over the whole clip at z = 0 and starts the root at x = y = 0.
`gmr_motion` reproduces that from a root path and joint angles; `gait` makes those
from a parametric walking cycle with the lowest foot point on the floor every frame.

Usage (writes the stand-in tree for a manual run with AMASS_STAGES=convert,filter,select):
  python tools/amass/tests/standins.py <dir>
"""

import pathlib
import pickle
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import h12kin

FPS = 30.0  # Hz, GMR's retarget rate


def set_joints(h12, q, **joints):
    """Set the named joints of q (T, 27) in place to a value or a per-frame array, rad."""
    for name, value in joints.items():
        q[:, h12.joint_names.index(name)] = value


def yaw_quats(yaw):
    """Return wxyz quaternions (T, 4) of rotations by yaw (T,) rad about world z."""
    return Rotation.from_euler("z", np.asarray(yaw)[:, None]).as_quat(scalar_first=True)


def stand_on_floor(h12, root_pos, root_quat, q):
    """Return root_pos with z set per frame so the lowest foot point is at 0 m."""
    root_pos = root_pos.copy()
    clip = {"root_pos": root_pos, "root_quat": root_quat, "joint_names": h12.joint_names, "joint_pos": q}
    foot, _, _ = h12.clip_lowest(clip)
    root_pos[:, 2] -= foot
    return root_pos


def gait(h12, seconds=10.0, fps=FPS, speed=(1.0, 0.0), yaw_rate=0.0, step_hz=1.0):
    """Return (fps, root_pos, root_quat wxyz, q (T, 27)) of a walking-like cycle on a moving root.

    Legs swing in anti-phase at step_hz (hip pitch +-0.3 rad, knee 0.2-0.7 rad, ankle
    pitch keeping the sole near level); the arms swing against the legs. speed is the
    body-frame (vx, vy) m/s and yaw_rate rad/s; the root is integrated in the world and
    lowered or raised each frame so the lowest foot point is on the floor.
    """
    n = int(round(seconds * fps))
    t = np.arange(n) / fps
    phase = 2.0 * np.pi * step_hz * t
    q = np.zeros((n, len(h12.joint_names)))
    for side, sign in (("left", 1.0), ("right", -1.0)):
        hip = -0.3 * sign * np.sin(phase)
        knee = 0.2 + 0.5 * np.clip(sign * np.sin(phase + 0.6), 0.0, None)
        set_joints(
            h12,
            q,
            **{
                f"{side}_hip_pitch_joint": hip,
                f"{side}_knee_joint": knee,
                f"{side}_ankle_pitch_joint": np.clip(-0.6 * (hip + knee), -0.85, 0.5),
                f"{side}_shoulder_pitch_joint": 0.25 * sign * np.sin(phase),
                f"{side}_shoulder_roll_joint": 0.15 * sign,
                f"{side}_elbow_joint": 0.4,
            },
        )
    yaw = yaw_rate * t
    v_world = Rotation.from_euler("z", yaw[:, None]).apply(
        np.c_[np.full(n, speed[0]), np.full(n, speed[1]), np.zeros(n)]
    )
    root_pos = np.cumsum(v_world, axis=0) / fps + [0.0, 0.0, 1.0]
    quat = yaw_quats(yaw)
    return fps, stand_on_floor(h12, root_pos, quat, q), quat, q


def stand(h12, seconds=6.0, fps=FPS):
    """Return (fps, root_pos, root_quat, q) of a still stand, knees slightly bent, arms down."""
    n = int(round(seconds * fps))
    q = np.zeros((n, len(h12.joint_names)))
    for side, sign in (("left", 1.0), ("right", -1.0)):
        set_joints(
            h12,
            q,
            **{
                f"{side}_hip_pitch_joint": -0.2,
                f"{side}_knee_joint": 0.4,
                f"{side}_ankle_pitch_joint": -0.2,
                f"{side}_shoulder_roll_joint": 0.15 * sign,
                f"{side}_elbow_joint": 0.3,
            },
        )
    quat = yaw_quats(np.zeros(n))
    return fps, stand_on_floor(h12, np.tile([0.0, 0.0, 1.0], (n, 1)), quat, q), quat, q


def reach(h12, seconds=8.0, fps=FPS):
    """Return a still stand whose right arm reaches forward and up and back, at 0.25 Hz."""
    fps, pos, quat, q = stand(h12, seconds, fps)
    t = np.arange(len(q)) / fps
    s = 0.5 * (1.0 - np.cos(2.0 * np.pi * 0.25 * t))
    set_joints(h12, q, right_shoulder_pitch_joint=-1.4 * s, right_elbow_joint=0.3 + 0.9 * (1.0 - s))
    set_joints(h12, q, right_shoulder_roll_joint=-0.15 - 0.4 * s, right_shoulder_yaw_joint=0.3 * s)
    return fps, pos, quat, q


def fast_arms(h12, rad_s=8.5):
    """Return a stand whose shoulders pitch at up to rad_s: under the URDF's 9 rad/s, over 0.9 x golem's estop 9."""
    fps, pos, quat, q = stand(h12)
    t = np.arange(len(q)) / fps
    amp = 0.6  # rad
    for side in ("left", "right"):
        set_joints(h12, q, **{f"{side}_shoulder_pitch_joint": -0.6 + amp * np.sin(rad_s / amp * t)})
    return fps, pos, quat, q


def gmr_motion(fps, root_pos, quat, q, h12):
    """Return the GMR pkl dict for a motion, grounded and offset as GMR's batch script does."""
    root_pos = root_pos.copy()
    xpos, _ = h12.fk(root_pos, quat, q)
    root_pos[:, 2] -= xpos[:, 1:, 2].min()
    root_pos[:, :2] -= root_pos[0, :2]
    ident = np.tile([1.0, 0, 0, 0], (len(q), 1))
    local, _ = h12.fk(np.zeros_like(root_pos), ident, q)
    return {
        "fps": fps,
        "root_pos": root_pos,
        "root_rot": h12kin.wxyz_to_xyzw(quat),
        "dof_pos": q,
        "local_body_pos": local[:, 1:].astype(np.float32),
        "link_body_list": h12.body_names[1:],
    }


def write_pkl(path, motion):
    """Pickle a GMR motion dict to path, creating its directory."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(motion, f)


def synthetic_motions(h12):
    """Return {relative pkl path: GMR motion dict} of good and deliberately bad stand-ins.

    Each is named for what the pipeline should find: good walks (forward, backward,
    sideways, turning), a stand, an arm reach (selected for the arms), a walk named
    treadmill (excluded by name), and bad ones: a sitting pose (pelvis too low), a
    tilted body, feet sunk through the floor for the last 40 %, knees bent past their
    limit, a clip too short, a stair climb (support rising 0.2 m/s), a 10-cm platform
    step, a hop with 0.5 s of flight, and a fast arm swing (golem_safety's estop speed).
    """
    fps, pos, quat, q = gait(h12)
    n = len(pos)
    out = {
        "KIT/3/walking_medium01_stageii.pkl": gmr_motion(fps, pos, quat, q, h12),
        "KIT/3/walking_backwards01_stageii.pkl": gmr_motion(*gait(h12, speed=(-0.6, 0.0)), h12),
        "KIT/4/walking_sideways01_stageii.pkl": gmr_motion(*gait(h12, speed=(0.0, 0.35)), h12),
        "KIT/4/turn_left01_stageii.pkl": gmr_motion(*gait(h12, speed=(0.5, 0.0), yaw_rate=0.8), h12),
        "ACCAD/Female1General_c3d/A1_-_Stand_stageii.pkl": gmr_motion(*stand(h12), h12),
        "ACCAD/Female1General_c3d/reach_shelf_stageii.pkl": gmr_motion(*reach(h12), h12),
        "BMLrub/rub001/0001_treadmill_norm_stageii.pkl": gmr_motion(fps, pos, quat, q, h12),
    }
    sit = q.copy()
    set_joints(
        h12, sit, left_hip_pitch_joint=-1.57, right_hip_pitch_joint=-1.57, left_knee_joint=2.0, right_knee_joint=2.0
    )
    out["ACCAD/Male2General_c3d/sit_on_floor_stageii.pkl"] = gmr_motion(fps, pos, quat, sit, h12)
    tilt = Rotation.from_euler("x", 40, degrees=True)
    tq = h12kin.xyzw_to_wxyz((tilt * Rotation.from_quat(h12kin.wxyz_to_xyzw(quat))).as_quat())
    out["ACCAD/Male2General_c3d/lean_over_stageii.pkl"] = gmr_motion(fps, pos, tq, q, h12)
    sunk = gmr_motion(fps, pos, quat, q, h12)
    sunk["root_pos"][int(0.6 * n) :, 2] -= 0.12
    out["CMU/01/01_09_stageii.pkl"] = sunk
    knees = q.copy()
    set_joints(h12, knees, left_knee_joint=-0.4)
    out["CMU/01/01_10_stageii.pkl"] = gmr_motion(fps, pos, quat, knees, h12)
    out["KIT/3/walking_short01_stageii.pkl"] = gmr_motion(fps, pos[:36], quat[:36], q[:36], h12)
    stairs = gmr_motion(fps, pos, quat, q, h12)
    stairs["root_pos"][:, 2] += 0.2 * np.arange(n) / fps
    out["CMU/02/02_04_stageii.pkl"] = stairs
    step = gmr_motion(fps, pos, quat, q, h12)
    step["root_pos"][n // 2 :, 2] += 0.10
    out["CMU/02/02_06_stageii.pkl"] = step
    hop = gmr_motion(fps, pos, quat, q, h12)
    t = np.arange(n) / fps
    bump = (t > 3.0) & (t < 3.6)
    hop["root_pos"][bump, 2] += 0.25 * np.sin(np.pi * (t[bump] - 3.0) / 0.6) ** 2
    out["CMU/02/02_05_stageii.pkl"] = hop
    out["CMU/03/03_01_stageii.pkl"] = gmr_motion(*fast_arms(h12), h12)
    return out


def write_standin_tree(root, h12):
    """Write the synthetic stand-ins as GMR pkls under root."""
    root = pathlib.Path(root)
    for rel, motion in synthetic_motions(h12).items():
        write_pkl(root / rel, motion)


if __name__ == "__main__":
    write_standin_tree(sys.argv[1], h12kin.H12())
    print(f"stand-in pkls written under {sys.argv[1]}")
