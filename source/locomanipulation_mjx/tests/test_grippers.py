"""The hands' masses against the asset Isaac trains with."""
import mujoco
import numpy as np
import pytest

from locomanipulation_mjx import config, kinematics, model, randomize, rewards

CFG = config.load(100)
# From CL_Assets' isaac_assets/robots/h1_2_magpie/h1_2_magpie.usd (UsdPhysics.MassAPI of each rigid body, read with pxr on
# 2026-12-22), a hand's 9 gripper links and the wrist_yaw_link lumped, every hinge at 0, in the wrist_yaw_link's frame:
# mass (kg), centre of mass (m), inertia about it, xx yy zz (kg m^2). The left; the right is its mirror image in y.
USD_GRIPPER = 0.45, (0.133424, 0.0, -0.000514), (0.0018429, 0.0007875, 0.0025277)
USD_HAND = 0.574, (0.110642, 0.000021, -0.000243), (0.0019803, 0.0020388, 0.0036937)
USD_WRIST = 0.124, (0.027967, 0.000096, 0.000739)
USD_TOTAL = 67.884  # the pelvis, legs, torso, arms and grippers; the head camera, IMU, lidar and logo have no mass there


@pytest.fixture(scope="module")
def plants():
    return {g: model.training_spec(CFG, grippers=g).compile() for g in model.GRIPPERS}


def lump(m, side, wrist):
    """-> mass, centre of mass and inertia of a hand, in the wrist_yaw_link's frame."""
    d = mujoco.MjData(m)
    d.qpos[3] = 1.0
    mujoco.mj_kinematics(m, d)
    w = m.body(f"{side}_wrist_yaw_link").id
    ids = [b for b in range(w + 1, m.nbody) if m.body_weldid[b] == w] + [w] * wrist
    assert len(ids) == 9 + wrist
    R = d.xmat[w].reshape(3, 3)
    c, mass = (d.xipos[ids] - d.xpos[w]) @ R, m.body_mass[ids]
    com, total = mass @ c / mass.sum(), np.zeros((3, 3))
    for b, x in zip(ids, c - com):
        A = R.T @ d.ximat[b].reshape(3, 3)
        total += A @ np.diag(m.body_inertia[b]) @ A.T + m.body_mass[b] * (x @ x * np.eye(3) - np.outer(x, x))
    return mass.sum(), com, np.diag(total)


@pytest.mark.parametrize("side", ["left", "right"])
def test_hand_is_isaacs(plants, side):
    mirror = np.array([1, 1 if side == "left" else -1, 1])
    for wrist, (mass, com, inertia) in ((False, USD_GRIPPER), (True, USD_HAND)):
        got = lump(plants["isaac"], side, wrist)
        assert abs(got[0] - mass) < 1e-6 and np.allclose(got[1], com * mirror, atol=2e-6) and np.allclose(got[2], inertia, atol=2e-7)
    assert lump(plants["mjcf"], side, False)[0] == pytest.approx(0.5056, abs=1e-4)  # what it replaces
    m = plants["isaac"]
    w = m.body(f"{side}_wrist_yaw_link").id
    assert m.body_mass[w] == pytest.approx(USD_WRIST[0]) and np.allclose(m.body_ipos[w], USD_WRIST[1] * mirror, atol=1e-6)
    assert m.body_mass.sum() == pytest.approx(USD_TOTAL, abs=1e-3)


def test_only_the_grippers_change(plants):
    a, b = plants["mjcf"], plants["isaac"]
    wrists = [a.body(w).id for w in rewards.WRISTS]
    ours = np.isin(a.body_weldid, wrists)  # the links fixed to a wrist_yaw_link
    ours[wrists] = False
    assert ours.sum() == 18
    for f in ("body_mass", "body_ipos", "body_inertia", "body_iquat"):
        assert (getattr(a, f)[~ours] == getattr(b, f)[~ours]).all(), f
    for f in ("body_pos", "body_quat", "body_parentid", "jnt_pos", "jnt_axis", "jnt_range", "dof_armature", "geom_pos", "geom_quat", "geom_size", "geom_friction"):
        assert (getattr(a, f) == getattr(b, f)).all(), f  # the wrists' frames, the kinematics, the colliders


def test_feed_forward_matches_isaacs_hand(plants):
    """The arms' gravity feed-forward and the plant agree on the last link once the grippers are the URDF's."""
    arms = kinematics.Arms()
    for k, side in enumerate(("left", "right")):
        mass, com, _ = lump(plants["isaac"], side, True)
        assert abs(mass - arms.masses[k, 6]) < 1e-5 and np.allclose(com, arms.coms[k, 6], atol=1e-5)


def test_wrist_loads_are_drawn_alike(plants):
    """The payload and the arms' mass scale act on the wrist_yaw_link alone, as in Isaac: the same draws with either gripper."""
    (a, da), (b, db) = (randomize.startup(CFG, plants[g], 20, seed=0) for g in ("mjcf", "isaac"))
    ids = [plants["mjcf"].body(w).id for w in rewards.WRISTS]
    assert (da["payload"] == db["payload"]).all() and (da["com_shift"] == db["com_shift"]).all() and da["payload"].max() > 0
    for f in ("body_mass", "body_ipos", "body_inertia"):
        assert (a[f][:, ids] == b[f][:, ids]).all()
    assert np.allclose(a["body_mass"].sum(1) - b["body_mass"].sum(1), 2 * 0.0556, atol=1e-3)
