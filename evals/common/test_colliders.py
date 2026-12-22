"""CPU checks of the evals' collider sets (evals/mujoco/colliders.py) and of the self-contact score's counting. Needs
mujoco and the CL_Assets submodule.

    python evals/common/test_colliders.py        (or: python -m pytest evals/common/test_colliders.py -q)
"""

import collections
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from evals.mujoco import colliders as K  # noqa: E402
from evals.mujoco import self_contact as S  # noqa: E402

STANCE = {"hip_pitch": -0.375, "knee": 0.697, "ankle_pitch": -0.322}  # assets/h1_2.py _INIT_STATE
ARM_ACROSS = dict(left_shoulder_pitch_joint=-2.88, left_shoulder_yaw_joint=-1.48, left_elbow_joint=-0.58)


def posed(colliders, keep_feet=False, **joints):
    m = K.model(colliders, keep_feet)
    d = mujoco.MjData(m)
    d.qpos[:7] = [0, 0, 1.5, 1, 0, 0, 0]  # clear of the floor
    for j in range(1, m.njnt):
        n = m.joint(j).name
        d.qpos[m.jnt_qposadr[j]] = joints.get(n, next((v for k, v in STANCE.items() if k in n), 0.0))
    mujoco.mj_forward(m, d)
    return m, d


def solid(m) -> set:
    return {m.body(m.geom_bodyid[g]).name for g in range(m.ngeom) if m.geom_contype[g]} - {"world"}


def test_isaac_set_is_the_tasks_links():
    text = (REPO / "source/locomanipulation_game/locomanipulation_game/assets/h1_2.py").read_text()
    none = re.findall(r'"(\w+)"', text.split("NO_COLLIDER_LINK_NAMES = [")[1].split("]")[0])
    got = set(K.isaac_colliders()["colliders"])
    assert len(got) == 26 and not got & set(none)
    m = K.model("isaac")
    assert solid(m) == {K.mjcf_name(n) for n in got} and m.nexclude == 0


def test_link_frames_match_the_usd():
    m = K.model("mjcf")
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    d.qpos[3] = 1
    mujoco.mj_kinematics(m, d)
    bodies = K.isaac_colliders()["bodies_zero_pose"]
    p0, r0 = np.array(bodies["pelvis"]["pos"]), np.array(bodies["pelvis"]["rot"])
    for link in K.isaac_colliders()["colliders"]:
        b = d.body(K.mjcf_name(link))
        assert np.allclose(b.xpos - d.body("pelvis").xpos, r0.T @ (np.array(bodies[link]["pos"]) - p0), atol=1e-4), link
        assert np.allclose(b.xmat.reshape(3, 3), r0.T @ np.array(bodies[link]["rot"]), atol=1e-3), link


def test_masses_unchanged():
    a = K.model("mjcf")
    for c in K.COLLIDERS[1:]:
        for feet in (False, True):
            b = K.model(c, feet)
            assert np.allclose(a.body_mass, b.body_mass) and np.allclose(a.body_inertia, b.body_inertia)


def test_keep_feet_keeps_the_mjcfs_ground_contact():
    a, b = K.model("mjcf"), K.model("isaac", keep_feet=True)
    foot = lambda m: [(int(m.geom_type[g]), tuple(m.geom_size[g])) for g in range(m.ngeom)  # noqa: E731
                      if m.geom_contype[g] and "ankle_roll" in m.body(m.geom_bodyid[g]).name]
    assert foot(a) == foot(b) and len(foot(a)) == 2


def test_stance_and_zero_pose_are_clear():
    for c in K.COLLIDERS[1:]:
        assert K.self_contacts(*posed(c)) == {}
        assert K.self_contacts(*posed(c, **{f"{s}_{j}": 0.0 for s in ("left", "right") for j in (
            "hip_pitch_joint", "knee_joint", "ankle_pitch_joint")})) == {}


def test_sees_the_arm_on_the_torso_the_mjcf_misses():
    seen = lambda c: any("torso_link" in p for p in K.self_contacts(*posed(c, **ARM_ACROSS)))  # noqa: E731
    assert seen("isaac") and seen("isaac+palm") and not seen("mjcf")


def test_the_palm_is_solid_only_with_the_palm_set():
    rng, m0, m1 = np.random.default_rng(0), K.model("isaac"), K.model("isaac+palm")
    hand = {"left_wrist_yaw_link", "right_wrist_yaw_link"}
    assert not hand & solid(m0) and hand <= solid(m1)
    ids = [j for j in range(1, m1.njnt) if any(k in m1.joint(j).name for k in ("shoulder", "elbow", "wrist"))]
    found, d0, d1 = 0, mujoco.MjData(m0), mujoco.MjData(m1)
    for _ in range(300):
        q = m1.key_qpos[0].copy() if m1.nkey else np.zeros(m1.nq)
        q[:7] = [0, 0, 1.5, 1, 0, 0, 0]
        for j in ids:
            q[m1.jnt_qposadr[j]] = rng.uniform(*m1.jnt_range[j])
        for m, d in ((m0, d0), (m1, d1)):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
        with_palm, without = K.self_contacts(m1, d1), K.self_contacts(m0, d0)
        assert set(without) <= set(with_palm)
        assert not any(S.side_of(a) == S.side_of(b) and hand & {a, b} and ("finger" in a + b or "grip" in a + b)
                       for a, b in with_palm)
        found += any(hand & set(p) and S.counted(p) for p in with_palm)
    assert found > 0


def test_counting():
    assert S.counted(("left_wrist_yaw_link", "torso_link")) and S.counted(("left_elbow_link", "right_elbow_link"))
    assert S.counted(("leftg_left_finger_combined", "left_finger_combined"))  # left hand on right hand
    assert not S.counted(("left_elbow_link", "leftg_left_finger_combined"))
    assert not S.counted(("left_knee_link", "right_knee_link"))
    assert S.episodes(np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)).tolist() == [2, 1, 1]
    t = np.zeros(1000, bool)
    t[100:200] = t[700:750] = True
    r = S.summarise([(0, t, collections.Counter(), 0.01, False, 500, 0.01)])
    assert abs(r["contact_share"] - 0.15) < 1e-9 and r["goals_with_contact"] == 1.0 and abs(r["longest_s"] - 1.0) < 1e-9
    assert abs(r["contact_share_on_the_way"] - 50 / 300) < 1e-9 and abs(r["contact_share_after"] - 100 / 700) < 1e-9


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"[PASS] {name}")
