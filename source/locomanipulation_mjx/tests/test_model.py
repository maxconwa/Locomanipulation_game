"""The MuJoCo model's colliders against the ones Isaac trains with."""
from pathlib import Path

import mujoco
import numpy as np
import pytest

from locomanipulation_mjx import config, model
from locomanipulation_mjx.shared import CL_ASSETS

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


def on(m):
    return {m.body(m.geom_bodyid[g]).name for g in range(m.ngeom) if m.geom_contype[g]} - {"world"}


def test_links_are_the_isaac_tasks():
    """"full" (main's default) has a shape on every link main's sensors watch, "isaac" (its "old") on the USD's own 26."""
    links = config.load(100)["rewards"]["legs"]["self_collision"]["params"]["filter_link_names"]
    assert config.load(100)["colliders"] == "full"
    assert on(model.spec("full").compile()) == {model.mjcf_name(n) for n in links} and len(links) == 32
    own = set(model.isaac_colliders()["colliders"])
    assert len(own) == 26 and own < set(links) and on(model.spec("isaac").compile()) == {model.mjcf_name(n) for n in own}


def test_full_is_the_evals_full_but_for_the_feet():
    """The same shapes in the same places as evals/mujoco/colliders.py's; the feet are the USD's here, the MJCF's there."""
    from evals.mujoco import colliders as K

    def shapes(m):
        out = []
        for g in range(m.ngeom):
            b = m.body(m.geom_bodyid[g]).name
            if m.geom_contype[g] and "ankle_roll" not in b:
                out.append((b, int(m.geom_type[g]), *m.geom_size[g].round(6), *m.geom_pos[g].round(6), *np.abs(m.geom_quat[g]).round(5)))
        return sorted(out)
    a, b = model.spec("full").compile(), K.robot_spec(Path(CL_ASSETS), "full").compile()
    assert shapes(a) == shapes(b) and len(shapes(a)) == 39
    names = lambda m: {frozenset(m.body(int(x)).name for x in (s >> 16, s & 0xFFFF)) for s in m.exclude_signature}  # noqa: E731
    assert names(a) == names(b) and len(names(a)) == 9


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
    a, *others = (model.spec(c).compile() for c in model.COLLIDERS)
    for b in others:
        assert np.allclose(a.body_mass, b.body_mass) and np.allclose(a.body_inertia, b.body_inertia)


def test_no_pair_is_left_out():
    assert model.spec("isaac").compile().nexclude == 0  # the USD has no filtered pairs


@pytest.mark.parametrize("colliders", ["full", "isaac"])
def test_stance_is_free_of_self_contact(colliders):
    assert model.self_contacts(*posed(colliders)) == {}


def test_only_the_full_set_sees_the_hand_on_the_thigh():
    """The wrist yaw link and the hip yaw link have no shape in the USD."""
    pose = dict(left_shoulder_pitch_joint=0.0, left_elbow_joint=1.2, left_shoulder_roll_joint=0.1)
    rng, seen = np.random.default_rng(0), dict(full=0, isaac=0)
    for _ in range(60):
        pose = {f"left_{k}_joint": v for k, v in zip(("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"), rng.uniform(-1.1, 1.1, 7))}
        for c in seen:
            seen[c] += any("left_wrist_yaw_link" in p for p in model.self_contacts(*posed(c, **pose)))
    assert seen["full"] > 0 and seen["isaac"] == 0


@pytest.mark.parametrize("joints, link", [
    (dict(left_shoulder_pitch_joint=-2.88, left_shoulder_yaw_joint=-1.48, left_elbow_joint=-0.58), "torso_link"),
    (dict(left_hip_roll_joint=-0.35, right_hip_roll_joint=0.35), "left_knee_link"),
])
def test_isaac_set_sees_contacts_the_mjcf_misses(joints, link):
    seen = lambda c: any(link in pair for pair in model.self_contacts(*posed(c, **joints)))  # noqa: E731
    assert seen("full") and seen("isaac") and not seen("mjcf")


def test_points_under_the_soles():
    """Of the feet only they meet the floor, at the height the mesh would; the mesh still meets every other link."""
    cfg = config.load(100)
    m = model.training_spec(cfg, soles="points").compile()
    d = mujoco.MjData(m)
    foot = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.endswith("ankle_roll_link")]
    floor = next(g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE)
    meets = lambda a, b: bool((m.geom_contype[a] & m.geom_conaffinity[b]) | (m.geom_contype[b] & m.geom_conaffinity[a]))  # noqa: E731
    robot = [g for g in range(m.ngeom) if m.geom_contype[g] and g != floor]
    for g in robot:
        sole, mesh = m.geom(g).name.startswith("sole_"), g in foot and not m.geom(g).name.startswith("sole_")
        assert meets(g, floor) == (not mesh)
        assert all(meets(g, h) == (not sole and not m.geom(h).name.startswith("sole_")) for h in robot if h != g)
    mujoco.mj_forward(m, d)
    for side in ("left", "right"):
        mesh = next(g for g in foot if m.geom(g).name == f"col_{side}_ankle_roll_link")
        k = m.geom_dataid[mesh]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[mesh].reshape(3, 3).T + d.geom_xpos[mesh]
        low = [d.geom_xpos[g][2] - m.geom_size[g][0] for g in foot if m.geom(g).name.startswith(f"sole_{side}")]
        assert abs(min(low) - v[:, 2].min()) < 2e-4


def test_only_the_motors_have_armature():
    from locomanipulation_mjx import actuation
    cfg = config.load(100)
    m = model.training_spec(cfg).compile()
    joints = [m.joint(j).name for j in range(1, m.njnt)]
    assert (m.dof_armature[:6] == 0).all()  # the free pelvis: PhysX adds none
    assert np.allclose(m.dof_armature[6:], actuation.nominal(cfg, joints)["armature"])
