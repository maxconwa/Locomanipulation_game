"""The MuJoCo model's colliders against the ones Isaac trains with."""
import re

import mujoco
import numpy as np
import pytest

from locomanipulation_mjx import model
from locomanipulation_mjx.shared import GAME

STANCE = {"hip_pitch": -0.375, "knee": 0.697, "ankle_pitch": -0.322}  # assets/h1_2.py _INIT_STATE


def posed(colliders, **joints):
    m = model.spec(colliders).compile()
    d = mujoco.MjData(m)
    d.qpos[:7] = [0, 0, 1.5, 1, 0, 0, 0]  # clear of the floor
    for j in range(1, m.njnt):
        n = m.joint(j).name
        d.qpos[m.jnt_qposadr[j]] = joints.get(n, next((v for k, v in STANCE.items() if k in n), 0.0))
    mujoco.mj_forward(m, d)
    return m, d


def test_links_are_the_isaac_tasks():
    text = (GAME / "assets/h1_2.py").read_text()
    none = re.findall(r'"(\w+)"', text.split("NO_COLLIDER_LINK_NAMES = [")[1].split("]")[0])
    got = set(model.isaac_colliders()["colliders"])
    assert len(got) == 26 and not got & set(none)
    m = model.spec("isaac").compile()
    on = {m.body(m.geom_bodyid[g]).name for g in range(m.ngeom) if m.geom_contype[g]} - {"world"}
    assert on == {model.mjcf_name(n) for n in got}


def test_link_frames_match_the_usd():
    m = model.spec("mjcf").compile()
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    d.qpos[3] = 1
    mujoco.mj_kinematics(m, d)
    bodies = model.isaac_colliders()["bodies_zero_pose"]
    p0, r0 = np.array(bodies["pelvis"]["pos"]), np.array(bodies["pelvis"]["rot"])
    for link in model.isaac_colliders()["colliders"]:
        b = d.body(model.mjcf_name(link))
        pos = r0.T @ (np.array(bodies[link]["pos"]) - p0)
        rot = r0.T @ np.array(bodies[link]["rot"])
        assert np.allclose(b.xpos - d.body("pelvis").xpos, pos, atol=1e-4), link
        assert np.allclose(b.xmat.reshape(3, 3), rot, atol=1e-3), link


def test_masses_unchanged():
    a, b = (model.spec(c).compile() for c in model.COLLIDERS)
    assert np.allclose(a.body_mass, b.body_mass) and np.allclose(a.body_inertia, b.body_inertia)


def test_no_pair_is_left_out():
    assert model.spec("isaac").compile().nexclude == 0  # the USD has no filtered pairs


def test_stance_is_free_of_self_contact():
    assert model.self_contacts(*posed("isaac")) == {}


@pytest.mark.parametrize("joints, link", [
    (dict(left_shoulder_pitch_joint=-2.88, left_shoulder_yaw_joint=-1.48, left_elbow_joint=-0.58), "torso_link"),
    (dict(left_hip_roll_joint=-0.35, right_hip_roll_joint=0.35), "left_knee_link"),
])
def test_isaac_set_sees_contacts_the_mjcf_misses(joints, link):
    seen = lambda c: any(link in pair for pair in model.self_contacts(*posed(c, **joints)))  # noqa: E731
    assert seen("isaac") and not seen("mjcf")
